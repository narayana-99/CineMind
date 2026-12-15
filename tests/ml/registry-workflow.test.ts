import crypto from "node:crypto";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  clearArtifactBundleCache,
  EXPECTED_GENRE_MAPPING_VERSION,
} from "@/lib/ml/artifacts";
import {
  buildInactiveRegistryPayloadFromManifest,
  executeMlAdminWorkflow,
  parseMlAdminCommandArgs,
  redactOperationalSecrets,
} from "@/lib/ml/registry-workflow";
import { DEFAULT_TOKENIZER_CONFIG } from "@/lib/ml/tokenizer";
import { computeSmoothedIdf } from "@/lib/ml/vectorizer";
import type { CineMindAdminClient } from "@/lib/supabase/admin";
import type { ModelVersionTableRow } from "@/lib/supabase/types";

function sha256Hex(buf: Buffer): string {
  return crypto.createHash("sha256").update(buf).digest("hex");
}

function encodeFloat32(rows: readonly (readonly number[])[]): Buffer {
  const flat = rows.flat();
  const buf = Buffer.alloc(flat.length * 4);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  for (let i = 0; i < flat.length; i++) {
    view.setFloat32(i * 4, flat[i]!, true);
  }
  return buf;
}

async function createTempArtifactRoot(
  versionTag: string,
  options: {
    corruptChecksum?: boolean;
    corruptManifest?: boolean;
    missingFactors?: boolean;
    trained?: boolean;
  } = {},
): Promise<string> {
  const rootDir = await fs.mkdtemp(path.join(os.tmpdir(), "cinemind-admin-ml-"));
  const versionDir = path.join(rootDir, versionTag);
  await fs.mkdir(versionDir, { recursive: true });

  const itemIndexBuf = Buffer.from(
    JSON.stringify({
      schemaVersion: 1,
      items: [{ tmdbId: 862, mediaType: "movie" }],
    }),
    "utf8",
  );
  const itemFactorsBuf = encodeFloat32([[0.4, -0.2, 0.1]]);
  const vocabBuf = Buffer.from(
    JSON.stringify({
      versionTag,
      tokenizerConfig: DEFAULT_TOKENIZER_CONFIG,
      corpusSize: 50,
      terms: {
        space: { df: 4, idf: computeSmoothedIdf(50, 4) },
      },
    }),
    "utf8",
  );

  await fs.writeFile(path.join(versionDir, "item_index.json"), itemIndexBuf);
  if (!options.missingFactors) {
    await fs.writeFile(path.join(versionDir, "item_factors.bin"), itemFactorsBuf);
  }

  let writtenVocab = vocabBuf;
  if (options.corruptChecksum) {
    writtenVocab = Buffer.from(vocabBuf);
    const idx = writtenVocab.indexOf("space");
    writtenVocab[idx] = "z".charCodeAt(0);
  }
  await fs.writeFile(path.join(versionDir, "tfidf_vocab.json"), writtenVocab);

  if (options.corruptManifest) {
    await fs.writeFile(path.join(versionDir, "manifest.json"), "{broken");
    return rootDir;
  }

  const trained = options.trained ?? true;
  const manifest = {
    schemaVersion: 1,
    format: "cinemind_ml_bundle_v1",
    versionTag,
    algorithm: "bpr_mf",
    framework: "pytorch_bpr_mf",
    createdAt: "2026-12-12T16:45:47.128856+00:00",
    trained,
    genreMappingVersion: EXPECTED_GENRE_MAPPING_VERSION,
    tokenizerConfig: DEFAULT_TOKENIZER_CONFIG,
    trainingDataset: {
      sources: ["movielens_25m", "tmdb_metadata"],
      rawMovieCount: 62423,
      mappedItemCount: 1,
      unmappedItemsExcluded: 0,
    },
    modelConfig: {
      embeddingDim: 2,
      regularizationL2: 0.0001,
      learningRate: 0.001,
      epochsTrained: 10,
    },
    artifacts: {
      itemIndex: {
        fileName: "item_index.json",
        sha256: sha256Hex(itemIndexBuf),
        sizeBytes: itemIndexBuf.byteLength,
      },
      itemFactors: {
        fileName: "item_factors.bin",
        sha256: sha256Hex(itemFactorsBuf),
        sizeBytes: itemFactorsBuf.byteLength,
        encoding: "float32_le",
        strideFloats: 3,
        itemCount: 1,
        bprScoreMin: -2.0,
        bprScoreMax: 2.0,
      },
      tfidfVocab: {
        fileName: "tfidf_vocab.json",
        sha256: sha256Hex(vocabBuf),
        sizeBytes: vocabBuf.byteLength,
        corpusSize: 50,
        termCount: 1,
      },
    },
    metrics: trained
      ? {
          ndcgAt10: 0.07521,
          hitRateAt10: 0.3251,
          catalogCoverage: 0.062106,
        }
      : null,
  };

  await fs.writeFile(path.join(versionDir, "manifest.json"), JSON.stringify(manifest));
  return rootDir;
}

function makeRegistryRow(
  overrides: Partial<ModelVersionTableRow> = {},
): ModelVersionTableRow {
  return {
    id: "row-1",
    version_tag: "bpr-ml25m-v1.1.0",
    algorithm: "bpr_mf",
    framework: "pytorch_bpr_mf",
    training_sources: ["movielens_25m", "tmdb_metadata"],
    embedding_dim: 64,
    user_count: null,
    item_count: 51203,
    artifact_path: "ml/data/artifacts/bpr-ml25m-v1.1.0",
    metrics: { ndcgAt10: 0.07521, hitRateAt10: 0.3251, catalogCoverage: 0.062106 },
    is_active: false,
    trained_at: "2026-12-12T16:45:47.128856+00:00",
    created_at: "2026-12-14T00:00:00Z",
    updated_at: "2026-12-14T00:00:00Z",
    ...overrides,
  };
}

function makeMockAdminClient(options: {
  rows?: ModelVersionTableRow[];
  lookupError?: string;
  deactivateError?: string;
} = {}): CineMindAdminClient {
  const rows = options.rows ?? [];
  return {
    from: vi.fn((table: string) => {
      if (table !== "model_versions") {
        throw new Error(`Unexpected table ${table}`);
      }
      return {
        select: vi.fn(() => ({
          order: vi.fn(async () => ({
            data: rows,
            error: options.lookupError ? { message: options.lookupError } : null,
          })),
          eq: vi.fn((col: string, val: unknown) => {
            const matched = rows.filter((r) => r[col as keyof ModelVersionTableRow] === val);
            return {
              maybeSingle: vi.fn(async () => ({
                data: matched[0] ?? null,
                error: options.lookupError ? { message: options.lookupError } : null,
              })),
              then: (onFulfilled: (v: unknown) => unknown) =>
                Promise.resolve({
                  data: matched,
                  error: options.lookupError ? { message: options.lookupError } : null,
                }).then(onFulfilled),
            };
          }),
        })),
        update: vi.fn(() => ({
          eq: vi.fn(() => ({
            select: vi.fn(async () => ({
              data: options.deactivateError ? null : rows.filter((r) => r.is_active),
              error: options.deactivateError ? { message: options.deactivateError } : null,
            })),
          })),
        })),
      };
    }),
  } as unknown as CineMindAdminClient;
}

const REAL_ARTIFACTS_ROOT = path.resolve(process.cwd(), "ml", "data", "artifacts");

describe("Task 11.11.16: Secure BPR Deployment & Registry Administration Workflow", () => {
  const tempDirs: string[] = [];

  afterEach(async () => {
    clearArtifactBundleCache();
    vi.restoreAllMocks();
    while (tempDirs.length > 0) {
      const dir = tempDirs.pop()!;
      await fs.rm(dir, { recursive: true, force: true });
    }
  });

  describe("CLI Argument Validation & Secret Protection", () => {
    it("rejects credential flags, inline secrets, malformed tags, and unknown commands", () => {
      const secretFlag = parseMlAdminCommandArgs([
        "register",
        "--version",
        "bpr-ml25m-v1.1.0",
        "--service-role-key",
        "secret-value",
      ]);
      expect(secretFlag.ok).toBe(false);
      if (!secretFlag.ok) {
        expect(secretFlag.errorCode).toBe("SECRET_IN_CLI_ARGS");
      }

      const inlineJwt = parseMlAdminCommandArgs([
        "validate",
        "--version",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc",
      ]);
      expect(inlineJwt.ok).toBe(false);
      if (!inlineJwt.ok) {
        expect(inlineJwt.errorCode).toBe("SECRET_IN_CLI_ARGS");
      }

      const traversalTag = parseMlAdminCommandArgs([
        "validate",
        "--version",
        "../outside",
      ]);
      expect(traversalTag.ok).toBe(false);
      if (!traversalTag.ok) {
        expect(traversalTag.errorCode).toBe("INVALID_VERSION_TAG");
      }

      const unknownCmd = parseMlAdminCommandArgs(["promote-all"]);
      expect(unknownCmd.ok).toBe(false);
      if (!unknownCmd.ok) {
        expect(unknownCmd.errorCode).toBe("UNKNOWN_COMMAND");
      }

      const missingVer = parseMlAdminCommandArgs(["activate"]);
      expect(missingVer.ok).toBe(false);
      if (!missingVer.ok) {
        expect(missingVer.errorCode).toBe("INVALID_CLI_ARGS");
      }
    });

    it("redacts secrets and JWT patterns cleanly from diagnostic messages", () => {
      const redacted = redactOperationalSecrets(
        "Failed with key sb_secret_supersecretvalue and Bearer eyJhbGciOiJIUzI1NiJ9.payload123.sig",
        ["my-service-secret-123"],
      );
      expect(redacted).not.toContain("sb_secret_supersecretvalue");
      expect(redacted).not.toContain("eyJhbGciOiJIUzI1NiJ9");

      const directRedacted = redactOperationalSecrets(
        "Auth failure with token my-service-secret-123",
        ["my-service-secret-123"],
      );
      expect(directRedacted).not.toContain("my-service-secret-123");
      expect(directRedacted).toContain("[REDACTED]");
    });
  });

  describe("Read-Only Validation & Registry Metadata Preparation (Real Frozen Bundles)", () => {
    it("validates real v1.0.0 and v1.1.0 bundles read-only and builds exact inactive registry payloads", async () => {
      const parsed100 = parseMlAdminCommandArgs([
        "dry-run",
        "--version",
        "bpr-ml25m-v1.0.0",
        "--artifacts-dir",
        REAL_ARTIFACTS_ROOT,
      ]);
      expect(parsed100.ok).toBe(true);
      if (!parsed100.ok) throw new Error("Expected valid args");

      const res100 = await executeMlAdminWorkflow(parsed100.parsed, {
        env: { supabaseUrl: null, supabaseAnonKey: null, hasServiceRoleKey: false },
      });
      expect(res100.ok).toBe(true);
      expect(res100.dryRun).toBe(true);
      expect(res100.writeExecuted).toBe(false);
      expect(res100.registryPayload).toMatchObject({
        version_tag: "bpr-ml25m-v1.0.0",
        algorithm: "bpr_mf",
        framework: "pytorch_bpr_mf",
        embedding_dim: 64,
        item_count: 51203,
        training_sources: ["movielens_25m"],
        is_active: false,
      });

      const parsed110 = parseMlAdminCommandArgs([
        "dry-run",
        "--version",
        "bpr-ml25m-v1.1.0",
        "--artifacts-dir",
        REAL_ARTIFACTS_ROOT,
      ]);
      expect(parsed110.ok).toBe(true);
      if (!parsed110.ok) throw new Error("Expected valid args");

      const res110 = await executeMlAdminWorkflow(parsed110.parsed, {
        env: { supabaseUrl: null, supabaseAnonKey: null, hasServiceRoleKey: false },
      });
      expect(res110.ok).toBe(true);
      expect(res110.dryRun).toBe(true);
      expect(res110.writeExecuted).toBe(false);
      expect(res110.artifactValidation?.vocabTermCount).toBe(25000);
      expect(res110.registryPayload).toMatchObject({
        version_tag: "bpr-ml25m-v1.1.0",
        algorithm: "bpr_mf",
        framework: "pytorch_bpr_mf",
        embedding_dim: 64,
        item_count: 51203,
        training_sources: ["movielens_25m", "tmdb_metadata"],
        is_active: false,
      });
    });

    it("buildInactiveRegistryPayloadFromManifest always enforces is_active=false", () => {
      const payload = buildInactiveRegistryPayloadFromManifest({
        schemaVersion: 1,
        format: "cinemind_ml_bundle_v1",
        versionTag: "bpr-ml25m-v1.1.0",
        algorithm: "bpr_mf",
        framework: "pytorch_bpr_mf",
        createdAt: "2026-12-12T16:45:47.128856+00:00",
        trained: true,
        genreMappingVersion: EXPECTED_GENRE_MAPPING_VERSION,
        tokenizerConfig: {
          ...DEFAULT_TOKENIZER_CONFIG,
          version: "cinemind-tok-v1" as const,
          ngramRange: [1, 1] as [1, 1],
          extraStopWords: DEFAULT_TOKENIZER_CONFIG.extraStopWords
            ? [...DEFAULT_TOKENIZER_CONFIG.extraStopWords]
            : undefined,
        },
        trainingDataset: {
          sources: ["movielens_25m", "tmdb_metadata"],
          rawMovieCount: 62423,
          mappedItemCount: 51203,
          unmappedItemsExcluded: 107,
        },
        modelConfig: { embeddingDim: 64 },
        artifacts: {
          itemIndex: {
            fileName: "item_index.json",
            sha256: "a".repeat(64),
            sizeBytes: 10,
          },
          itemFactors: {
            fileName: "item_factors.bin",
            sha256: "b".repeat(64),
            sizeBytes: 51203 * 65 * 4,
            encoding: "float32_le",
            strideFloats: 65,
            itemCount: 51203,
            bprScoreMin: -18,
            bprScoreMax: 16,
          },
          tfidfVocab: {
            fileName: "tfidf_vocab.json",
            sha256: "c".repeat(64),
            sizeBytes: 10,
            corpusSize: 51203,
            termCount: 25000,
          },
        },
        metrics: { ndcgAt10: 0.07521, hitRateAt10: 0.3251 },
      });
      expect(payload.is_active).toBe(false);
    });
  });

  describe("Failure Handling & Rollback Safety (Isolated Temp Fixtures & Mocked DB)", () => {
    it("fails closed on invalid manifest, checksum mismatch, missing artifact, untrained bundle, and missing env/key", async () => {
      const badManifestRoot = await createTempArtifactRoot("bpr-bad-manifest", {
        corruptManifest: true,
      });
      tempDirs.push(badManifestRoot);
      const r1 = await executeMlAdminWorkflow(
        {
          command: "activate",
          versionTag: "bpr-bad-manifest",
          artifactsDir: badManifestRoot,
          updateExisting: false,
          json: false,
        },
        { env: { supabaseUrl: "https://x.supabase.co", supabaseAnonKey: "anon", hasServiceRoleKey: true } },
      );
      expect(r1.ok).toBe(false);
      expect(r1.errorCode).toBe("ARTIFACTS_INVALID");
      expect(r1.writeExecuted).toBe(false);

      const badChecksumRoot = await createTempArtifactRoot("bpr-bad-sha", {
        corruptChecksum: true,
      });
      tempDirs.push(badChecksumRoot);
      const r2 = await executeMlAdminWorkflow({
        command: "register",
        versionTag: "bpr-bad-sha",
        artifactsDir: badChecksumRoot,
        updateExisting: false,
        json: false,
      });
      expect(r2.ok).toBe(false);
      expect(r2.errorCode).toBe("ARTIFACTS_INVALID");
      expect(r2.writeExecuted).toBe(false);

      const missingFileRoot = await createTempArtifactRoot("bpr-missing-bin", {
        missingFactors: true,
      });
      tempDirs.push(missingFileRoot);
      const r3 = await executeMlAdminWorkflow({
        command: "validate",
        versionTag: "bpr-missing-bin",
        artifactsDir: missingFileRoot,
        updateExisting: false,
        json: false,
      });
      expect(r3.ok).toBe(false);
      expect(r3.errorCode).toBe("ARTIFACTS_UNAVAILABLE");

      const untrainedRoot = await createTempArtifactRoot("bpr-untrained", {
        trained: false,
      });
      tempDirs.push(untrainedRoot);
      const r4 = await executeMlAdminWorkflow({
        command: "activate",
        versionTag: "bpr-untrained",
        artifactsDir: untrainedRoot,
        updateExisting: false,
        json: false,
      });
      expect(r4.ok).toBe(false);
      expect(r4.errorCode).toBe("UNTRAINED_MODEL");

      const validRoot = await createTempArtifactRoot("bpr-valid-nokey");
      tempDirs.push(validRoot);
      const rNoEnv = await executeMlAdminWorkflow(
        {
          command: "register",
          versionTag: "bpr-valid-nokey",
          artifactsDir: validRoot,
          updateExisting: false,
          json: false,
        },
        { env: { mlArtifactsDir: validRoot, supabaseUrl: null, supabaseAnonKey: null, hasServiceRoleKey: false } },
      );
      expect(rNoEnv.ok).toBe(false);
      expect(rNoEnv.errorCode).toBe("MISSING_SUPABASE_CONFIG");

      const rNoKey = await executeMlAdminWorkflow(
        {
          command: "register",
          versionTag: "bpr-valid-nokey",
          artifactsDir: validRoot,
          updateExisting: false,
          json: false,
        },
        {
          createAdminClient: () => null,
          env: {
            mlArtifactsDir: validRoot,
            supabaseUrl: "https://x.supabase.co",
            supabaseAnonKey: "anon",
            hasServiceRoleKey: false,
          },
        },
      );
      expect(rNoKey.ok).toBe(false);
      expect(rNoKey.errorCode).toBe("MISSING_SERVICE_ROLE_KEY");
    });

    it("separates inactive register from activate, blocks duplicate/unregistered writes, and handles failures safely", async () => {
      const root = await createTempArtifactRoot("bpr-ml25m-v1.1.0");
      tempDirs.push(root);
      const publishMock = vi.fn(async (input) =>
        makeRegistryRow({ ...input, is_active: false }),
      );
      const activateMock = vi.fn(async (tag: string) =>
        makeRegistryRow({ version_tag: tag, is_active: true }),
      );

      // 1. Register writes strictly is_active: false and never activates
      const regRes = await executeMlAdminWorkflow(
        {
          command: "register",
          versionTag: "bpr-ml25m-v1.1.0",
          artifactsDir: root,
          updateExisting: false,
          json: false,
        },
        {
          createAdminClient: () => makeMockAdminClient({ rows: [] }),
          publishVersion: publishMock,
          activateVersion: activateMock,
          env: {
            mlArtifactsDir: root,
            supabaseUrl: "https://x.supabase.co",
            supabaseAnonKey: "anon",
            hasServiceRoleKey: true,
          },
        },
      );
      expect(regRes.ok).toBe(true);
      expect(regRes.writeExecuted).toBe(true);
      expect(regRes.mutatedRow?.isActive).toBe(false);
      expect(publishMock).toHaveBeenCalledWith(
        expect.objectContaining({ version_tag: "bpr-ml25m-v1.1.0", is_active: false }),
      );
      expect(activateMock).not.toHaveBeenCalled();

      // 2. Duplicate registration is rejected by default
      const dupRes = await executeMlAdminWorkflow(
        {
          command: "register",
          versionTag: "bpr-ml25m-v1.1.0",
          artifactsDir: root,
          updateExisting: false,
          json: false,
        },
        {
          createAdminClient: () =>
            makeMockAdminClient({ rows: [makeRegistryRow({ is_active: false })] }),
          publishVersion: publishMock,
          env: {
            mlArtifactsDir: root,
            supabaseUrl: "https://x.supabase.co",
            supabaseAnonKey: "anon",
            hasServiceRoleKey: true,
          },
        },
      );
      expect(dupRes.ok).toBe(false);
      expect(dupRes.errorCode).toBe("DUPLICATE_MODEL_VERSION");

      // 3. Failed registration redacts secrets and reports safely
      const failReg = await executeMlAdminWorkflow(
        {
          command: "register",
          versionTag: "bpr-ml25m-v1.1.0",
          artifactsDir: root,
          updateExisting: false,
          json: false,
        },
        {
          createAdminClient: () => makeMockAdminClient({ rows: [] }),
          publishVersion: vi.fn(async () => {
            throw new Error("DB error with secret-token-xyz");
          }),
          env: {
            mlArtifactsDir: root,
            supabaseUrl: "https://x.supabase.co",
            supabaseAnonKey: "anon",
            hasServiceRoleKey: true,
            serviceRoleKeySecret: "secret-token-xyz",
          },
        },
      );
      expect(failReg.ok).toBe(false);
      expect(failReg.errorCode).toBe("REGISTRATION_FAILED");
      expect(failReg.message).not.toContain("secret-token-xyz");

      // 4. Activate refuses unregistered model tag
      const unregAct = await executeMlAdminWorkflow(
        {
          command: "activate",
          versionTag: "bpr-ml25m-v1.1.0",
          artifactsDir: root,
          updateExisting: false,
          json: false,
        },
        {
          createAdminClient: () => makeMockAdminClient({ rows: [] }),
          activateVersion: activateMock,
          env: {
            mlArtifactsDir: root,
            supabaseUrl: "https://x.supabase.co",
            supabaseAnonKey: "anon",
            hasServiceRoleKey: true,
          },
        },
      );
      expect(unregAct.ok).toBe(false);
      expect(unregAct.errorCode).toBe("MODEL_NOT_REGISTERED");
      expect(activateMock).not.toHaveBeenCalled();

      // 5. Failed activation preserves prior active version and reports error cleanly
      const failAct = await executeMlAdminWorkflow(
        {
          command: "activate",
          versionTag: "bpr-ml25m-v1.1.0",
          artifactsDir: root,
          updateExisting: false,
          json: false,
        },
        {
          createAdminClient: () =>
            makeMockAdminClient({
              rows: [
                makeRegistryRow({ version_tag: "bpr-ml25m-v1.0.0", is_active: true }),
                makeRegistryRow({ version_tag: "bpr-ml25m-v1.1.0", is_active: false }),
              ],
            }),
          activateVersion: vi.fn(async () => {
            throw new Error("RPC transaction aborted");
          }),
          env: {
            mlArtifactsDir: root,
            supabaseUrl: "https://x.supabase.co",
            supabaseAnonKey: "anon",
            hasServiceRoleKey: true,
          },
        },
      );
      expect(failAct.ok).toBe(false);
      expect(failAct.errorCode).toBe("ACTIVATION_FAILED");
      expect(failAct.message).toContain("previous active version unchanged");

      // 6. Rollback to v1.0.0 activates v1.0.0 atomically
      const v100Root = await createTempArtifactRoot("bpr-ml25m-v1.0.0");
      tempDirs.push(v100Root);
      const rollbackRes = await executeMlAdminWorkflow(
        {
          command: "rollback",
          versionTag: "bpr-ml25m-v1.0.0",
          artifactsDir: v100Root,
          updateExisting: false,
          json: false,
        },
        {
          createAdminClient: () =>
            makeMockAdminClient({
              rows: [
                makeRegistryRow({ version_tag: "bpr-ml25m-v1.0.0", is_active: false }),
                makeRegistryRow({ version_tag: "bpr-ml25m-v1.1.0", is_active: true }),
              ],
            }),
          activateVersion: activateMock,
          env: {
            mlArtifactsDir: v100Root,
            supabaseUrl: "https://x.supabase.co",
            supabaseAnonKey: "anon",
            hasServiceRoleKey: true,
          },
        },
      );
      expect(rollbackRes.ok).toBe(true);
      expect(rollbackRes.mutatedRow?.versionTag).toBe("bpr-ml25m-v1.0.0");
      expect(rollbackRes.mutatedRow?.isActive).toBe(true);

      // 7. Deactivate disables active model cleanly and returns to content-only fallback
      const deactRes = await executeMlAdminWorkflow(
        { command: "deactivate", updateExisting: false, json: false },
        {
          createAdminClient: () =>
            makeMockAdminClient({
              rows: [makeRegistryRow({ version_tag: "bpr-ml25m-v1.1.0", is_active: true })],
            }),
          env: {
            supabaseUrl: "https://x.supabase.co",
            supabaseAnonKey: "anon",
            hasServiceRoleKey: true,
          },
        },
      );
      expect(deactRes.ok).toBe(true);
      expect(deactRes.writeExecuted).toBe(true);
      expect(deactRes.deactivatedCount).toBe(1);
    });
  });
});
