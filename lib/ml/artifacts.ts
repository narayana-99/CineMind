import "server-only";

import crypto from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { z } from "zod";
import { parseOptionalNonEmptyString } from "@/lib/env";
import type { CollaborativeItemFactorStore } from "@/lib/ml/collaborative";
import { TOKENIZER_VERSION } from "@/lib/ml/tokenizer";
import {
  type FrozenTfIdfVocabulary,
  validateFrozenVocabulary,
} from "@/lib/ml/vectorizer";
import { getActivePublicModelMetadata } from "@/lib/supabase/server";
import type { MediaType, PublicModelMetadata } from "@/types/media";

export const ARTIFACT_MANIFEST_SCHEMA_VERSION = 1 as const;
export const ARTIFACT_BUNDLE_FORMAT = "cinemind_ml_bundle_v1" as const;
export const EXPECTED_GENRE_MAPPING_VERSION = "cinemind-genre-map-v1" as const;
export const MANIFEST_FILE_NAME = "manifest.json";

const VERSION_TAG_PATTERN = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;
const SAFE_ARTIFACT_FILENAME_PATTERN = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;
const SHA256_HEX_PATTERN = /^[a-f0-9]{64}$/;

export const DEFAULT_MAX_ARTIFACT_SIZES = {
  manifestBytes: 1 * 1024 * 1024, // 1 MiB
  itemIndexBytes: 32 * 1024 * 1024, // 32 MiB
  itemFactorsBytes: 128 * 1024 * 1024, // 128 MiB
  tfidfVocabBytes: 64 * 1024 * 1024, // 64 MiB
} as const;

export interface ArtifactMaxSizesConfig {
  readonly manifestBytes?: number;
  readonly itemIndexBytes?: number;
  readonly itemFactorsBytes?: number;
  readonly tfidfVocabBytes?: number;
}

export interface LoadArtifactOptions {
  readonly artifactsRoot?: string;
  readonly maxSizes?: ArtifactMaxSizesConfig;
  readonly bypassCache?: boolean;
}

// ------------------------------------------------------------------------------
// Zod Schemas for Versioned Manifest, Item Index & Frozen TF-IDF Vocabulary
// ------------------------------------------------------------------------------

const safeFileNameSchema = z
  .string()
  .regex(SAFE_ARTIFACT_FILENAME_PATTERN, "Invalid artifact filename.")
  .refine((name) => !name.includes(".."), "Path traversal is forbidden.");

const sha256Schema = z
  .string()
  .regex(SHA256_HEX_PATTERN, "Invalid SHA-256 hex digest.");

const tokenizerConfigSchema = z
  .object({
    version: z.literal(TOKENIZER_VERSION),
    lowercase: z.boolean(),
    minTokenLength: z.number().int().min(1).max(16),
    maxTokenLength: z.number().int().min(2).max(128),
    removeStopWords: z.boolean(),
    stopWordsVersion: z.string().trim().min(1).max(32),
    extraStopWords: z.array(z.string()).optional(),
    ngramRange: z.union([
      z.tuple([z.literal(1), z.literal(1)]),
      z.tuple([z.literal(1), z.literal(2)]),
    ]),
    stripApostrophes: z.boolean(),
  })
  .strict();

const evaluationMetricsSchema = z
  .object({
    ndcgAt10: z.number().finite().min(0).max(1).optional(),
    recallAt20: z.number().finite().min(0).max(1).optional(),
    hitRateAt10: z.number().finite().min(0).max(1).optional(),
    auc: z.number().finite().min(0).max(1).optional(),
    catalogCoverage: z.number().finite().min(0).max(1).optional(),
  })
  .strict();

export const artifactManifestSchema = z
  .object({
    schemaVersion: z.literal(ARTIFACT_MANIFEST_SCHEMA_VERSION),
    format: z.literal(ARTIFACT_BUNDLE_FORMAT),
    versionTag: z
      .string()
      .regex(VERSION_TAG_PATTERN, "Invalid versionTag format."),
    algorithm: z.string().trim().min(1).max(64),
    framework: z.enum(["pytorch_bpr_mf", "hybrid_ts_content"]),
    createdAt: z.string().datetime({ offset: true }),
    trained: z.boolean(),
    genreMappingVersion: z.literal(EXPECTED_GENRE_MAPPING_VERSION),
    tokenizerConfig: tokenizerConfigSchema,
    trainingDataset: z
      .object({
        sources: z
          .array(
            z.enum(["movielens_25m", "tmdb_metadata", "cinemind_interactions"]),
          )
          .min(1),
        rawMovieCount: z.number().int().min(0),
        mappedItemCount: z.number().int().min(0),
        unmappedItemsExcluded: z.number().int().min(0),
      })
      .strict(),
    modelConfig: z
      .object({
        embeddingDim: z.number().int().min(1).max(256),
        regularizationL2: z.number().finite().min(0).optional(),
        learningRate: z.number().finite().positive().optional(),
        epochsTrained: z.number().int().min(0).optional(),
      })
      .strict(),
    artifacts: z
      .object({
        itemIndex: z
          .object({
            fileName: safeFileNameSchema,
            sha256: sha256Schema,
            sizeBytes: z.number().int().positive(),
          })
          .strict(),
        itemFactors: z
          .object({
            fileName: safeFileNameSchema,
            sha256: sha256Schema,
            sizeBytes: z.number().int().positive(),
            encoding: z.literal("float32_le"),
            strideFloats: z.number().int().min(2),
            itemCount: z.number().int().min(1),
            bprScoreMin: z.number().finite(),
            bprScoreMax: z.number().finite(),
          })
          .strict(),
        tfidfVocab: z
          .object({
            fileName: safeFileNameSchema,
            sha256: sha256Schema,
            sizeBytes: z.number().int().positive(),
            corpusSize: z.number().int().min(1),
            termCount: z.number().int().min(0),
          })
          .strict(),
      })
      .strict(),
    metrics: evaluationMetricsSchema.nullable().optional(),
  })
  .strict()
  .superRefine((manifest, ctx) => {
    const expectedStride = manifest.modelConfig.embeddingDim + 1;
    if (manifest.artifacts.itemFactors.strideFloats !== expectedStride) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message: `itemFactors.strideFloats (${manifest.artifacts.itemFactors.strideFloats}) must equal embeddingDim + 1 (${expectedStride}).`,
      });
    }
    const expectedBytes =
      manifest.artifacts.itemFactors.itemCount * expectedStride * 4;
    if (manifest.artifacts.itemFactors.sizeBytes !== expectedBytes) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message: `itemFactors.sizeBytes (${manifest.artifacts.itemFactors.sizeBytes}) does not match expected binary byte length (${expectedBytes}).`,
      });
    }
    if (
      manifest.artifacts.itemFactors.bprScoreMin >=
      manifest.artifacts.itemFactors.bprScoreMax
    ) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message: "bprScoreMin must be strictly less than bprScoreMax.",
      });
    }
    if (!manifest.trained && manifest.metrics != null) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message: "Untrained manifests must not contain fabricated metrics.",
      });
    }
  });

export type ArtifactManifest = z.infer<typeof artifactManifestSchema>;

const itemIndexEntrySchema = z
  .object({
    tmdbId: z.number().int().positive(),
    mediaType: z.enum(["movie", "tv"]),
  })
  .strict();

const itemIndexFileSchema = z
  .object({
    schemaVersion: z.literal(ARTIFACT_MANIFEST_SCHEMA_VERSION),
    items: z.array(itemIndexEntrySchema).min(1),
  })
  .strict();

const frozenTfIdfTermSchema = z
  .object({
    df: z.number().int().min(0),
    idf: z.number().finite().positive(),
  })
  .strict();

const frozenTfIdfFileSchema = z
  .object({
    versionTag: z.string().regex(VERSION_TAG_PATTERN),
    tokenizerConfig: tokenizerConfigSchema,
    corpusSize: z.number().int().min(1),
    terms: z.record(z.string(), frozenTfIdfTermSchema),
  })
  .strict();

// ------------------------------------------------------------------------------
// Typed Loader Outcomes & Security Diagnostics (No Filesystem Path Leakage)
// ------------------------------------------------------------------------------

export type ArtifactRejectionCode =
  | "INVALID_VERSION_TAG"
  | "PATH_CONTAINMENT_VIOLATION"
  | "INVALID_MANIFEST"
  | "MANIFEST_VERSION_MISMATCH"
  | "OVERSIZED_ARTIFACT"
  | "SIZE_MISMATCH"
  | "CHECKSUM_MISMATCH"
  | "INVALID_ITEM_INDEX"
  | "DUPLICATE_ITEM_ID"
  | "ITEM_COUNT_MISMATCH"
  | "TRUNCATED_OR_INVALID_BINARY"
  | "NON_FINITE_EMBEDDING"
  | "INVALID_VOCABULARY";

export type ArtifactUnavailableCode =
  | "ARTIFACTS_DIR_NOT_CONFIGURED"
  | "ARTIFACT_NOT_FOUND";

export interface LoadedMlArtifactBundle {
  readonly versionTag: string;
  readonly trained: boolean;
  readonly algorithm: string;
  readonly framework: ArtifactManifest["framework"];
  readonly createdAt: string;
  readonly itemFactors: CollaborativeItemFactorStore;
  readonly tfidfVocabulary: FrozenTfIdfVocabulary;
}

export type ArtifactLoadResult =
  | {
      readonly status: "loaded";
      readonly bundle: LoadedMlArtifactBundle;
    }
  | {
      readonly status: "unavailable";
      readonly reasonCode: ArtifactUnavailableCode;
      readonly message: string;
    }
  | {
      readonly status: "rejected";
      readonly reasonCode: ArtifactRejectionCode;
      readonly message: string;
    };

// ------------------------------------------------------------------------------
// Security & Containment Helpers
// ------------------------------------------------------------------------------

const bundleCache = new Map<string, LoadedMlArtifactBundle>();

export function clearArtifactBundleCache(): void {
  bundleCache.clear();
}

export function isValidVersionTag(versionTag: string): boolean {
  return (
    typeof versionTag === "string" &&
    VERSION_TAG_PATTERN.test(versionTag) &&
    !versionTag.includes("..")
  );
}

function isSubPath(parentDir: string, candidatePath: string): boolean {
  const rel = path.relative(parentDir, candidatePath);
  return (
    rel.length > 0 &&
    !rel.startsWith("..") &&
    !path.isAbsolute(rel)
  );
}

function verifySha256TimingSafe(buffer: Buffer, expectedHex: string): boolean {
  const actualDigest = crypto.createHash("sha256").update(buffer).digest();
  const expectedDigest = Buffer.from(expectedHex, "hex");
  if (actualDigest.length !== expectedDigest.length) {
    return false;
  }
  return crypto.timingSafeEqual(actualDigest, expectedDigest);
}

async function resolveContainedFile(
  parentRealDir: string,
  fileName: string,
  expectedSizeBytes: number | null,
  maxBytes: number,
): Promise<
  | { readonly ok: true; readonly buffer: Buffer }
  | {
      readonly ok: false;
      readonly kind: "unavailable" | "rejected";
      readonly code: ArtifactUnavailableCode | ArtifactRejectionCode;
      readonly message: string;
    }
> {
  if (!SAFE_ARTIFACT_FILENAME_PATTERN.test(fileName) || fileName.includes("..")) {
    return {
      ok: false,
      kind: "rejected",
      code: "PATH_CONTAINMENT_VIOLATION",
      message: "Artifact filename failed allowlist validation.",
    };
  }

  const lexicalPath = path.resolve(parentRealDir, fileName);
  if (!isSubPath(parentRealDir, lexicalPath)) {
    return {
      ok: false,
      kind: "rejected",
      code: "PATH_CONTAINMENT_VIOLATION",
      message: "Artifact path escaped allowed version directory.",
    };
  }

  let realFilePath: string;
  try {
    realFilePath = await fs.realpath(lexicalPath);
  } catch {
    return {
      ok: false,
      kind: "unavailable",
      code: "ARTIFACT_NOT_FOUND",
      message: "Required ML artifact file is missing.",
    };
  }

  if (!isSubPath(parentRealDir, realFilePath)) {
    return {
      ok: false,
      kind: "rejected",
      code: "PATH_CONTAINMENT_VIOLATION",
      message: "Artifact symlink escaped allowed version directory.",
    };
  }

  const stats = await fs.lstat(realFilePath);
  if (!stats.isFile()) {
    return {
      ok: false,
      kind: "rejected",
      code: "PATH_CONTAINMENT_VIOLATION",
      message: "Artifact target is not a regular file.",
    };
  }

  if (stats.size > maxBytes) {
    return {
      ok: false,
      kind: "rejected",
      code: "OVERSIZED_ARTIFACT",
      message: "Artifact file exceeds configured maximum byte limit.",
    };
  }

  if (expectedSizeBytes !== null && stats.size !== expectedSizeBytes) {
    return {
      ok: false,
      kind: "rejected",
      code: "SIZE_MISMATCH",
      message: "Artifact file size does not match manifest metadata.",
    };
  }

  const buffer = await fs.readFile(realFilePath);
  if (buffer.byteLength > maxBytes) {
    return {
      ok: false,
      kind: "rejected",
      code: "OVERSIZED_ARTIFACT",
      message: "Artifact buffer exceeded maximum byte limit.",
    };
  }

  if (expectedSizeBytes !== null && buffer.byteLength !== expectedSizeBytes) {
    return {
      ok: false,
      kind: "rejected",
      code: "SIZE_MISMATCH",
      message: "Read artifact byte length does not match manifest metadata.",
    };
  }

  return { ok: true, buffer };
}

function parseBinaryItemFactors(
  buffer: Buffer,
  itemCount: number,
  embeddingDim: number,
):
  | { readonly ok: true; readonly floats: Float32Array }
  | {
      readonly ok: false;
      readonly code: "TRUNCATED_OR_INVALID_BINARY" | "NON_FINITE_EMBEDDING";
      readonly message: string;
    } {
  const strideFloats = embeddingDim + 1;
  const expectedBytes = itemCount * strideFloats * 4;

  if (buffer.byteLength !== expectedBytes) {
    return {
      ok: false,
      code: "TRUNCATED_OR_INVALID_BINARY",
      message: "Collaborative factor binary byte length mismatch.",
    };
  }

  const view = new DataView(
    buffer.buffer,
    buffer.byteOffset,
    buffer.byteLength,
  );
  const floats = new Float32Array(itemCount * strideFloats);

  for (let i = 0; i < floats.length; i++) {
    const val = view.getFloat32(i * 4, true);
    if (!Number.isFinite(val)) {
      return {
        ok: false,
        code: "NON_FINITE_EMBEDDING",
        message: "Collaborative factor binary contains NaN or Infinity values.",
      };
    }
    floats[i] = val;
  }

  return { ok: true, floats };
}

// ------------------------------------------------------------------------------
// Main Hardened Artifact Loader
// ------------------------------------------------------------------------------

/**
 * Securely validates and loads a versioned ML artifact bundle (`manifest.json`,
 * `item_index.json`, `item_factors.bin`, `tfidf_vocab.json`) from `ML_ARTIFACTS_DIR`.
 *
 * Fail-closed guarantee: any path traversal, symlink escape, oversized file,
 * checksum mismatch, non-finite binary weight, or incomplete file rejects the
 * entire bundle atomically and never leaks internal paths to callers.
 */
export async function loadMlArtifactBundle(
  versionTag: string,
  options: LoadArtifactOptions = {},
): Promise<ArtifactLoadResult> {
  if (!isValidVersionTag(versionTag)) {
    return {
      status: "rejected",
      reasonCode: "INVALID_VERSION_TAG",
      message: "Model version tag failed allowlist validation.",
    };
  }

  const configuredRoot =
    parseOptionalNonEmptyString(options.artifactsRoot) ??
    parseOptionalNonEmptyString(process.env.ML_ARTIFACTS_DIR);

  if (!configuredRoot) {
    return {
      status: "unavailable",
      reasonCode: "ARTIFACTS_DIR_NOT_CONFIGURED",
      message: "ML artifact directory is not configured.",
    };
  }

  const maxSizes = {
    manifestBytes:
      options.maxSizes?.manifestBytes ??
      DEFAULT_MAX_ARTIFACT_SIZES.manifestBytes,
    itemIndexBytes:
      options.maxSizes?.itemIndexBytes ??
      DEFAULT_MAX_ARTIFACT_SIZES.itemIndexBytes,
    itemFactorsBytes:
      options.maxSizes?.itemFactorsBytes ??
      DEFAULT_MAX_ARTIFACT_SIZES.itemFactorsBytes,
    tfidfVocabBytes:
      options.maxSizes?.tfidfVocabBytes ??
      DEFAULT_MAX_ARTIFACT_SIZES.tfidfVocabBytes,
  };

  let rootRealPath: string;
  try {
    rootRealPath = await fs.realpath(path.resolve(configuredRoot));
  } catch {
    return {
      status: "unavailable",
      reasonCode: "ARTIFACT_NOT_FOUND",
      message: "Configured ML artifact directory is unavailable.",
    };
  }

  const cacheKey = `${rootRealPath}::${versionTag}`;
  if (!options.bypassCache) {
    const cached = bundleCache.get(cacheKey);
    if (cached) {
      return { status: "loaded", bundle: cached };
    }
  }

  const lexicalVersionDir = path.resolve(rootRealPath, versionTag);
  if (!isSubPath(rootRealPath, lexicalVersionDir)) {
    return {
      status: "rejected",
      reasonCode: "PATH_CONTAINMENT_VIOLATION",
      message: "Requested version directory escaped artifact root.",
    };
  }

  let versionRealDir: string;
  try {
    versionRealDir = await fs.realpath(lexicalVersionDir);
  } catch {
    return {
      status: "unavailable",
      reasonCode: "ARTIFACT_NOT_FOUND",
      message: "Requested ML model version artifact directory was not found.",
    };
  }

  if (!isSubPath(rootRealPath, versionRealDir)) {
    return {
      status: "rejected",
      reasonCode: "PATH_CONTAINMENT_VIOLATION",
      message: "Version directory symlink escaped allowed artifact root.",
    };
  }

  // 1. Load & validate manifest.json
  const manifestRead = await resolveContainedFile(
    versionRealDir,
    MANIFEST_FILE_NAME,
    null,
    maxSizes.manifestBytes,
  );
  if (!manifestRead.ok) {
    return manifestRead.kind === "unavailable"
      ? {
          status: "unavailable",
          reasonCode: manifestRead.code as ArtifactUnavailableCode,
          message: manifestRead.message,
        }
      : {
          status: "rejected",
          reasonCode: manifestRead.code as ArtifactRejectionCode,
          message: manifestRead.message,
        };
  }

  let parsedManifestJson: unknown;
  try {
    parsedManifestJson = JSON.parse(manifestRead.buffer.toString("utf8"));
  } catch {
    return {
      status: "rejected",
      reasonCode: "INVALID_MANIFEST",
      message: "Artifact manifest is not valid JSON.",
    };
  }

  const manifestValidation = artifactManifestSchema.safeParse(parsedManifestJson);
  if (!manifestValidation.success) {
    return {
      status: "rejected",
      reasonCode: "INVALID_MANIFEST",
      message: "Artifact manifest failed schema validation.",
    };
  }

  const manifest = manifestValidation.data;
  if (manifest.versionTag !== versionTag) {
    return {
      status: "rejected",
      reasonCode: "MANIFEST_VERSION_MISMATCH",
      message: "Manifest versionTag does not match requested model version.",
    };
  }

  // 2. Read & verify item_index.json, item_factors.bin, and tfidf_vocab.json
  const [indexRead, factorsRead, vocabRead] = await Promise.all([
    resolveContainedFile(
      versionRealDir,
      manifest.artifacts.itemIndex.fileName,
      manifest.artifacts.itemIndex.sizeBytes,
      maxSizes.itemIndexBytes,
    ),
    resolveContainedFile(
      versionRealDir,
      manifest.artifacts.itemFactors.fileName,
      manifest.artifacts.itemFactors.sizeBytes,
      maxSizes.itemFactorsBytes,
    ),
    resolveContainedFile(
      versionRealDir,
      manifest.artifacts.tfidfVocab.fileName,
      manifest.artifacts.tfidfVocab.sizeBytes,
      maxSizes.tfidfVocabBytes,
    ),
  ]);

  for (const readResult of [indexRead, factorsRead, vocabRead]) {
    if (!readResult.ok) {
      return readResult.kind === "unavailable"
        ? {
            status: "unavailable",
            reasonCode: readResult.code as ArtifactUnavailableCode,
            message: readResult.message,
          }
        : {
            status: "rejected",
            reasonCode: readResult.code as ArtifactRejectionCode,
            message: readResult.message,
          };
    }
  }

  // Type narrowing guaranteed after loop
  const indexBuf = (indexRead as { readonly ok: true; readonly buffer: Buffer }).buffer;
  const factorsBuf = (factorsRead as { readonly ok: true; readonly buffer: Buffer }).buffer;
  const vocabBuf = (vocabRead as { readonly ok: true; readonly buffer: Buffer }).buffer;

  if (
    !verifySha256TimingSafe(indexBuf, manifest.artifacts.itemIndex.sha256) ||
    !verifySha256TimingSafe(factorsBuf, manifest.artifacts.itemFactors.sha256) ||
    !verifySha256TimingSafe(vocabBuf, manifest.artifacts.tfidfVocab.sha256)
  ) {
    return {
      status: "rejected",
      reasonCode: "CHECKSUM_MISMATCH",
      message: "Artifact SHA-256 verification failed.",
    };
  }

  // 3. Parse & validate item_index.json (distinct Movie/TV composite keys, no duplicates)
  let rawIndexJson: unknown;
  try {
    rawIndexJson = JSON.parse(indexBuf.toString("utf8"));
  } catch {
    return {
      status: "rejected",
      reasonCode: "INVALID_ITEM_INDEX",
      message: "Item index file is not valid JSON.",
    };
  }

  const indexValidation = itemIndexFileSchema.safeParse(rawIndexJson);
  if (!indexValidation.success) {
    return {
      status: "rejected",
      reasonCode: "INVALID_ITEM_INDEX",
      message: "Item index failed schema validation.",
    };
  }

  const indexedItems = indexValidation.data.items;
  if (indexedItems.length !== manifest.artifacts.itemFactors.itemCount) {
    return {
      status: "rejected",
      reasonCode: "ITEM_COUNT_MISMATCH",
      message: "Item index length does not match manifest itemCount.",
    };
  }

  const indexByCompositeKey = new Map<string, number>();
  for (let rowIdx = 0; rowIdx < indexedItems.length; rowIdx++) {
    const entry = indexedItems[rowIdx]!;
    const key = `${entry.mediaType}:${entry.tmdbId}` satisfies `${MediaType}:${number}`;
    if (indexByCompositeKey.has(key)) {
      return {
        status: "rejected",
        reasonCode: "DUPLICATE_ITEM_ID",
        message: "Item index contains duplicate TMDB media identifiers.",
      };
    }
    indexByCompositeKey.set(key, rowIdx);
  }

  // 4. Parse & validate item_factors.bin (little-endian float32, finite values only)
  const binaryCheck = parseBinaryItemFactors(
    factorsBuf,
    manifest.artifacts.itemFactors.itemCount,
    manifest.modelConfig.embeddingDim,
  );
  if (!binaryCheck.ok) {
    return {
      status: "rejected",
      reasonCode: binaryCheck.code,
      message: binaryCheck.message,
    };
  }

  // 5. Parse & validate frozen tfidf_vocab.json
  let rawVocabJson: unknown;
  try {
    rawVocabJson = JSON.parse(vocabBuf.toString("utf8"));
  } catch {
    return {
      status: "rejected",
      reasonCode: "INVALID_VOCABULARY",
      message: "TF-IDF vocabulary file is not valid JSON.",
    };
  }

  const vocabValidation = frozenTfIdfFileSchema.safeParse(rawVocabJson);
  if (!vocabValidation.success) {
    return {
      status: "rejected",
      reasonCode: "INVALID_VOCABULARY",
      message: "TF-IDF vocabulary failed schema validation.",
    };
  }

  const vocabData = vocabValidation.data;
  if (
    vocabData.versionTag !== manifest.versionTag ||
    vocabData.corpusSize !== manifest.artifacts.tfidfVocab.corpusSize ||
    Object.keys(vocabData.terms).length !==
      manifest.artifacts.tfidfVocab.termCount ||
    JSON.stringify(vocabData.tokenizerConfig) !==
      JSON.stringify(manifest.tokenizerConfig)
  ) {
    return {
      status: "rejected",
      reasonCode: "INVALID_VOCABULARY",
      message: "TF-IDF vocabulary metadata does not match manifest.",
    };
  }

  try {
    validateFrozenVocabulary(vocabData);
  } catch {
    return {
      status: "rejected",
      reasonCode: "INVALID_VOCABULARY",
      message: "TF-IDF vocabulary failed structural validation.",
    };
  }

  const bundle: LoadedMlArtifactBundle = {
    versionTag: manifest.versionTag,
    trained: manifest.trained,
    algorithm: manifest.algorithm,
    framework: manifest.framework,
    createdAt: manifest.createdAt,
    itemFactors: {
      versionTag: manifest.versionTag,
      embeddingDim: manifest.modelConfig.embeddingDim,
      itemCount: manifest.artifacts.itemFactors.itemCount,
      bprScoreMin: manifest.artifacts.itemFactors.bprScoreMin,
      bprScoreMax: manifest.artifacts.itemFactors.bprScoreMax,
      indexByCompositeKey,
      factors: binaryCheck.floats,
    },
    tfidfVocabulary: vocabData,
  };

  if (!options.bypassCache) {
    bundleCache.set(cacheKey, bundle);
  }

  return {
    status: "loaded",
    bundle,
  };
}

/**
 * Resolves the active model version via the non-privileged `public_model_versions`
 * view (never `service_role`) and loads its validated server-side artifact bundle.
 * Returns a clean `unavailable` outcome if Supabase or artifacts are not configured.
 */
export async function loadActiveMlArtifactBundle(
  options: LoadArtifactOptions & {
    readonly activeMetadata?: PublicModelMetadata | null;
  } = {},
): Promise<ArtifactLoadResult> {
  let activeTag: string | null = options.activeMetadata?.versionTag ?? null;

  if (!activeTag) {
    try {
      const publicMeta = await getActivePublicModelMetadata();
      activeTag = publicMeta?.version_tag ?? null;
    } catch {
      return {
        status: "unavailable",
        reasonCode: "ARTIFACT_NOT_FOUND",
        message: "Active model metadata could not be resolved.",
      };
    }
  }

  if (!activeTag) {
    return {
      status: "unavailable",
      reasonCode: "ARTIFACT_NOT_FOUND",
      message: "No active ML model version is currently registered.",
    };
  }

  return loadMlArtifactBundle(activeTag, options);
}
