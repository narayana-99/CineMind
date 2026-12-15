import crypto from "node:crypto";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  clearArtifactBundleCache,
  EXPECTED_GENRE_MAPPING_VERSION,
  loadActiveMlArtifactBundle,
  loadMlArtifactBundle,
} from "@/lib/ml/artifacts";
import { DEFAULT_TOKENIZER_CONFIG } from "@/lib/ml/tokenizer";
import { computeSmoothedIdf } from "@/lib/ml/vectorizer";

const mockGetActivePublicModelMetadata = vi.fn();

vi.mock("@/lib/supabase/server", () => ({
  getActivePublicModelMetadata: () => mockGetActivePublicModelMetadata(),
}));

function sha256Hex(buffer: Buffer): string {
  return crypto.createHash("sha256").update(buffer).digest("hex");
}

function encodeFloat32Buffer(rows: readonly (readonly number[])[]): Buffer {
  const flat = rows.flat();
  const buf = Buffer.alloc(flat.length * 4);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  for (let i = 0; i < flat.length; i++) {
    view.setFloat32(i * 4, flat[i]!, true);
  }
  return buf;
}

interface FixtureFiles {
  readonly rootDir: string;
  readonly versionDir: string;
  readonly versionTag: string;
  readonly manifest: Record<string, unknown>;
}

async function createValidArtifactFixture(
  versionTag = "bpr-mf-v1.0.0",
  options: {
    rootDir?: string;
    terms?: Record<string, { df: number; idf: number }>;
    firstRow?: readonly [number, number, number];
  } = {},
): Promise<FixtureFiles> {
  const rootDir =
    options.rootDir ??
    (await fs.mkdtemp(path.join(os.tmpdir(), "cinemind-ml-")));
  const versionDir = path.join(rootDir, versionTag);
  await fs.mkdir(versionDir, { recursive: true });

  const itemIndexBuf = Buffer.from(
    JSON.stringify({
      schemaVersion: 1,
      items: [
        { tmdbId: 27205, mediaType: "movie" },
        { tmdbId: 27205, mediaType: "tv" },
      ],
    }),
    "utf8",
  );

  // embeddingDim = 2, stride = 3 ([q0, q1, bias])
  const itemFactorsBuf = encodeFloat32Buffer([
    options.firstRow ?? [0.6, 0.8, 0.1],
    [-0.5, 0.4, -0.2],
  ]);

  const terms = options.terms ?? {
    dream: { df: 4, idf: computeSmoothedIdf(50, 4) },
    space: { df: 8, idf: computeSmoothedIdf(50, 8) },
  };

  const tfidfVocabBuf = Buffer.from(
    JSON.stringify({
      versionTag,
      tokenizerConfig: DEFAULT_TOKENIZER_CONFIG,
      corpusSize: 50,
      terms,
    }),
    "utf8",
  );

  await fs.writeFile(path.join(versionDir, "item_index.json"), itemIndexBuf);
  await fs.writeFile(path.join(versionDir, "item_factors.bin"), itemFactorsBuf);
  await fs.writeFile(path.join(versionDir, "tfidf_vocab.json"), tfidfVocabBuf);

  const manifest: Record<string, unknown> = {
    schemaVersion: 1,
    format: "cinemind_ml_bundle_v1",
    versionTag,
    algorithm: "pytorch_bpr_mf",
    framework: "pytorch_bpr_mf",
    createdAt: "2026-12-12T00:00:00Z",
    trained: false,
    genreMappingVersion: EXPECTED_GENRE_MAPPING_VERSION,
    tokenizerConfig: DEFAULT_TOKENIZER_CONFIG,
    trainingDataset: {
      sources: ["movielens_25m", "tmdb_metadata"],
      rawMovieCount: 62000,
      mappedItemCount: 2,
      unmappedItemsExcluded: 1200,
    },
    modelConfig: {
      embeddingDim: 2,
      regularizationL2: 0.01,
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
          itemCount: 2,
          bprScoreMin: -2.0,
          bprScoreMax: 2.0,
        },
        tfidfVocab: {
          fileName: "tfidf_vocab.json",
          sha256: sha256Hex(tfidfVocabBuf),
          sizeBytes: tfidfVocabBuf.byteLength,
          corpusSize: 50,
          termCount: Object.keys(terms).length,
        },
      },
    metrics: null,
  };

  await fs.writeFile(
    path.join(versionDir, "manifest.json"),
    JSON.stringify(manifest),
  );

  return { rootDir, versionDir, versionTag, manifest };
}

describe("Phase 3.3.3 Hardened ML Artifact Loader", () => {
  const tempRoots: string[] = [];
  const originalEnv = { ...process.env };

  beforeEach(() => {
    vi.clearAllMocks();
    clearArtifactBundleCache();
  });

  afterEach(async () => {
    process.env = { ...originalEnv };
    clearArtifactBundleCache();
    while (tempRoots.length > 0) {
      const dir = tempRoots.pop()!;
      await fs.rm(dir, { recursive: true, force: true });
    }
  });

  it("loads and verifies a valid manifest, binary item factors, and frozen TF-IDF vocabulary", async () => {
    const fixture = await createValidArtifactFixture();
    tempRoots.push(fixture.rootDir);

    const res = await loadMlArtifactBundle(fixture.versionTag, {
      artifactsRoot: fixture.rootDir,
    });

    expect(res.status).toBe("loaded");
    if (res.status !== "loaded") return;

    expect(res.bundle.versionTag).toBe("bpr-mf-v1.0.0");
    expect(res.bundle.itemFactors.embeddingDim).toBe(2);
    expect(res.bundle.itemFactors.itemCount).toBe(2);
    expect(res.bundle.itemFactors.indexByCompositeKey.get("movie:27205")).toBe(0);
    expect(res.bundle.itemFactors.indexByCompositeKey.get("tv:27205")).toBe(1);
    expect(res.bundle.itemFactors.factors[0]).toBeCloseTo(0.6, 5);
    expect(res.bundle.itemFactors.factors[2]).toBeCloseTo(0.1, 5);
    expect(Object.keys(res.bundle.tfidfVocabulary.terms)).toEqual([
      "dream",
      "space",
    ]);
  });

  it("returns unavailable safely when directory or artifacts are missing (no fake data)", async () => {
    delete process.env.ML_ARTIFACTS_DIR;
    const noDir = await loadMlArtifactBundle("bpr-mf-v1.0.0");
    expect(noDir).toMatchObject({
      status: "unavailable",
      reasonCode: "ARTIFACTS_DIR_NOT_CONFIGURED",
    });

    const fixture = await createValidArtifactFixture();
    tempRoots.push(fixture.rootDir);

    // Delete item_factors.bin -> entire bundle must fail atomically as unavailable
    await fs.unlink(path.join(fixture.versionDir, "item_factors.bin"));
    const incomplete = await loadMlArtifactBundle(fixture.versionTag, {
      artifactsRoot: fixture.rootDir,
    });
    expect(incomplete.status).toBe("unavailable");
    expect(incomplete.status === "unavailable" && incomplete.message).not.toContain(
      fixture.rootDir,
    );
  });

  it("rejects invalid version tags and path traversal attempts", async () => {
    const fixture = await createValidArtifactFixture();
    tempRoots.push(fixture.rootDir);

    for (const badTag of ["../secret", "a/b", "a\\b", "", "v1 0"]) {
      const res = await loadMlArtifactBundle(badTag, {
        artifactsRoot: fixture.rootDir,
      });
      expect(res).toMatchObject({
        status: "rejected",
        reasonCode: "INVALID_VERSION_TAG",
      });
    }

    // Path traversal inside manifest fileName
    const tampered = structuredClone(fixture.manifest) as Record<string, unknown>;
    ((tampered.artifacts as Record<string, unknown>).itemFactors as Record<
      string,
      unknown
    >).fileName = "../outside.bin";
    await fs.writeFile(
      path.join(fixture.versionDir, "manifest.json"),
      JSON.stringify(tampered),
    );

    const res = await loadMlArtifactBundle(fixture.versionTag, {
      artifactsRoot: fixture.rootDir,
      bypassCache: true,
    });
    expect(res).toMatchObject({
      status: "rejected",
      reasonCode: "INVALID_MANIFEST",
    });
  });

  it("blocks symlink escapes on version directories and artifact files outside ML_ARTIFACTS_DIR", async () => {
    const fixture = await createValidArtifactFixture();
    tempRoots.push(fixture.rootDir);

    const outsideDir = await fs.mkdtemp(
      path.join(os.tmpdir(), "cinemind-outside-"),
    );
    tempRoots.push(outsideDir);

    const originalRealpath = fs.realpath.bind(fs);

    // 1. Simulate version directory symlink resolving outside artifact root
    const dirEscapeSpy = vi
      .spyOn(fs, "realpath")
      .mockImplementation(async (targetPath) => {
        const str = String(targetPath);
        if (str.endsWith("escaped-v1")) {
          return outsideDir;
        }
        return originalRealpath(targetPath);
      });

    const dirRes = await loadMlArtifactBundle("escaped-v1", {
      artifactsRoot: fixture.rootDir,
    });
    expect(dirRes).toMatchObject({
      status: "rejected",
      reasonCode: "PATH_CONTAINMENT_VIOLATION",
    });
    dirEscapeSpy.mockRestore();

    // 2. Simulate manifest.json symlink resolving outside version directory
    const outsideManifest = path.join(outsideDir, "manifest.json");
    const fileEscapeSpy = vi
      .spyOn(fs, "realpath")
      .mockImplementation(async (targetPath) => {
        const str = String(targetPath);
        if (str.endsWith(path.join(fixture.versionTag, "manifest.json"))) {
          return outsideManifest;
        }
        return originalRealpath(targetPath);
      });

    const fileRes = await loadMlArtifactBundle(fixture.versionTag, {
      artifactsRoot: fixture.rootDir,
      bypassCache: true,
    });
    expect(fileRes).toMatchObject({
      status: "rejected",
      reasonCode: "PATH_CONTAINMENT_VIOLATION",
    });
    fileEscapeSpy.mockRestore();
  });

  it("rejects unsupported schema versions, missing fields, and untrained fabricated metrics", async () => {
    const fixture = await createValidArtifactFixture();
    tempRoots.push(fixture.rootDir);

    // Unsupported schemaVersion
    const badVersion = { ...fixture.manifest, schemaVersion: 99 };
    await fs.writeFile(
      path.join(fixture.versionDir, "manifest.json"),
      JSON.stringify(badVersion),
    );
    expect(
      await loadMlArtifactBundle(fixture.versionTag, {
        artifactsRoot: fixture.rootDir,
      }),
    ).toMatchObject({ status: "rejected", reasonCode: "INVALID_MANIFEST" });

    // Untrained manifest with fabricated metrics
    const fakeMetrics = {
      ...fixture.manifest,
      trained: false,
      metrics: { ndcgAt10: 0.99 },
    };
    await fs.writeFile(
      path.join(fixture.versionDir, "manifest.json"),
      JSON.stringify(fakeMetrics),
    );
    expect(
      await loadMlArtifactBundle(fixture.versionTag, {
        artifactsRoot: fixture.rootDir,
      }),
    ).toMatchObject({ status: "rejected", reasonCode: "INVALID_MANIFEST" });

    // Missing required field
    const missingField = { ...fixture.manifest };
    delete missingField.createdAt;
    await fs.writeFile(
      path.join(fixture.versionDir, "manifest.json"),
      JSON.stringify(missingField),
    );
    expect(
      await loadMlArtifactBundle(fixture.versionTag, {
        artifactsRoot: fixture.rootDir,
      }),
    ).toMatchObject({ status: "rejected", reasonCode: "INVALID_MANIFEST" });
  });

  it("rejects checksum mismatches, truncated files, and oversized artifacts", async () => {
    const fixture = await createValidArtifactFixture();
    tempRoots.push(fixture.rootDir);

    // Oversized check via strict maxSizes
    const oversized = await loadMlArtifactBundle(fixture.versionTag, {
      artifactsRoot: fixture.rootDir,
      maxSizes: { itemFactorsBytes: 8 },
    });
    expect(oversized).toMatchObject({
      status: "rejected",
      reasonCode: "OVERSIZED_ARTIFACT",
    });

    // Checksum mismatch (same byte length, altered float byte)
    const alteredBuf = encodeFloat32Buffer([
      [0.9, 0.8, 0.1],
      [-0.5, 0.4, -0.2],
    ]);
    await fs.writeFile(path.join(fixture.versionDir, "item_factors.bin"), alteredBuf);
    const checksumMismatch = await loadMlArtifactBundle(fixture.versionTag, {
      artifactsRoot: fixture.rootDir,
    });
    expect(checksumMismatch).toMatchObject({
      status: "rejected",
      reasonCode: "CHECKSUM_MISMATCH",
    });

    // Truncated binary file
    await fs.writeFile(
      path.join(fixture.versionDir, "item_factors.bin"),
      alteredBuf.subarray(0, 12),
    );
    const truncated = await loadMlArtifactBundle(fixture.versionTag, {
      artifactsRoot: fixture.rootDir,
    });
    expect(truncated).toMatchObject({
      status: "rejected",
      reasonCode: "SIZE_MISMATCH",
    });
  });

  it("rejects NaN, Infinity, invalid binary dimensions, and duplicate item IDs", async () => {
    const fixture = await createValidArtifactFixture();
    tempRoots.push(fixture.rootDir);

    // NaN inside item_factors.bin (with matching checksum so binary validator triggers)
    const nanBuf = encodeFloat32Buffer([
      [Number.NaN, 0.8, 0.1],
      [-0.5, 0.4, -0.2],
    ]);
    await fs.writeFile(path.join(fixture.versionDir, "item_factors.bin"), nanBuf);
    const nanManifest = structuredClone(fixture.manifest) as Record<
      string,
      unknown
    >;
    ((nanManifest.artifacts as Record<string, unknown>).itemFactors as Record<
      string,
      unknown
    >).sha256 = sha256Hex(nanBuf);
    await fs.writeFile(
      path.join(fixture.versionDir, "manifest.json"),
      JSON.stringify(nanManifest),
    );

    expect(
      await loadMlArtifactBundle(fixture.versionTag, {
        artifactsRoot: fixture.rootDir,
      }),
    ).toMatchObject({
      status: "rejected",
      reasonCode: "NON_FINITE_EMBEDDING",
    });

    // Infinity inside item_factors.bin
    const infBuf = encodeFloat32Buffer([
      [0.6, Number.POSITIVE_INFINITY, 0.1],
      [-0.5, 0.4, -0.2],
    ]);
    await fs.writeFile(path.join(fixture.versionDir, "item_factors.bin"), infBuf);
    ((nanManifest.artifacts as Record<string, unknown>).itemFactors as Record<
      string,
      unknown
    >).sha256 = sha256Hex(infBuf);
    await fs.writeFile(
      path.join(fixture.versionDir, "manifest.json"),
      JSON.stringify(nanManifest),
    );

    expect(
      await loadMlArtifactBundle(fixture.versionTag, {
        artifactsRoot: fixture.rootDir,
      }),
    ).toMatchObject({
      status: "rejected",
      reasonCode: "NON_FINITE_EMBEDDING",
    });

    // Duplicate item identifiers in item_index.json
    const fresh = await createValidArtifactFixture("dup-test-v1");
    tempRoots.push(fresh.rootDir);

    const dupIndexBuf = Buffer.from(
      JSON.stringify({
        schemaVersion: 1,
        items: [
          { tmdbId: 27205, mediaType: "movie" },
          { tmdbId: 27205, mediaType: "movie" },
        ],
      }),
      "utf8",
    );
    await fs.writeFile(path.join(fresh.versionDir, "item_index.json"), dupIndexBuf);
    const dupManifest = structuredClone(fresh.manifest) as Record<string, unknown>;
    const dupArtifacts = dupManifest.artifacts as Record<string, Record<string, unknown>>;
    dupArtifacts.itemIndex!.sha256 = sha256Hex(dupIndexBuf);
    dupArtifacts.itemIndex!.sizeBytes = dupIndexBuf.byteLength;
    await fs.writeFile(
      path.join(fresh.versionDir, "manifest.json"),
      JSON.stringify(dupManifest),
    );

    expect(
      await loadMlArtifactBundle("dup-test-v1", {
        artifactsRoot: fresh.rootDir,
      }),
    ).toMatchObject({
      status: "rejected",
      reasonCode: "DUPLICATE_ITEM_ID",
    });

    // Invalid stride / binary dimensions in manifest
    const badStride = structuredClone(fresh.manifest) as Record<string, unknown>;
    ((badStride.artifacts as Record<string, unknown>).itemFactors as Record<
      string,
      unknown
    >).strideFloats = 99;
    await fs.writeFile(
      path.join(fresh.versionDir, "manifest.json"),
      JSON.stringify(badStride),
    );
    expect(
      await loadMlArtifactBundle("dup-test-v1", {
        artifactsRoot: fresh.rootDir,
      }),
    ).toMatchObject({ status: "rejected", reasonCode: "INVALID_MANIFEST" });
  });

  it("resolves active model via non-privileged public_model_versions view", async () => {
    const fixture = await createValidArtifactFixture("bpr-active-v1");
    tempRoots.push(fixture.rootDir);

    mockGetActivePublicModelMetadata.mockResolvedValueOnce({
      id: "m1",
      version_tag: "bpr-active-v1",
      algorithm: "pytorch_bpr_mf",
      framework: "pytorch_bpr_mf",
      is_active: true,
      trained_at: "2026-12-12T00:00:00Z",
    });

    const res = await loadActiveMlArtifactBundle({
      artifactsRoot: fixture.rootDir,
    });
    expect(res.status).toBe("loaded");
    expect(mockGetActivePublicModelMetadata).toHaveBeenCalledTimes(1);
  });

  it("switches cleanly v1.0.0 -> v1.1.0 -> v1.0.0 with isolated caches and clearArtifactBundleCache()", async () => {
    const sharedRoot = await fs.mkdtemp(
      path.join(os.tmpdir(), "cinemind-ml-switch-"),
    );
    tempRoots.push(sharedRoot);

    await createValidArtifactFixture("bpr-ml25m-v1.0.0", {
      rootDir: sharedRoot,
      terms: {
        baseline_term: { df: 5, idf: computeSmoothedIdf(50, 5) },
      },
      firstRow: [0.25, 0.5, 0.05],
    });
    const v110 = await createValidArtifactFixture("bpr-ml25m-v1.1.0", {
      rootDir: sharedRoot,
      terms: {
        baseline_term: { df: 5, idf: computeSmoothedIdf(50, 5) },
        enriched_overview: { df: 2, idf: computeSmoothedIdf(50, 2) },
      },
      firstRow: [0.9, 0.1, 0.3],
    });

    process.env.ML_ARTIFACTS_DIR = sharedRoot;

    const metaFor = (tag: string) => ({
      id: `id-${tag}`,
      version_tag: tag,
      algorithm: "bpr_mf",
      framework: "pytorch_bpr_mf",
      is_active: true,
      trained_at: "2026-12-12T16:45:47Z",
    });

    // 1. Start active on v1.0.0 and confirm cache reuse
    mockGetActivePublicModelMetadata.mockResolvedValue(
      metaFor("bpr-ml25m-v1.0.0"),
    );
    const firstV100 = await loadActiveMlArtifactBundle();
    const cachedV100 = await loadActiveMlArtifactBundle();
    expect(firstV100.status).toBe("loaded");
    expect(cachedV100.status).toBe("loaded");
    if (firstV100.status !== "loaded" || cachedV100.status !== "loaded") {
      throw new Error("Expected loaded v1.0.0 bundle");
    }
    expect(cachedV100.bundle).toBe(firstV100.bundle);
    expect(Object.keys(firstV100.bundle.tfidfVocabulary.terms)).toEqual([
      "baseline_term",
    ]);
    expect(firstV100.bundle.itemFactors.factors[0]).toBeCloseTo(0.25, 5);

    // 2. Switch active metadata to v1.1.0 -> must immediately serve v1.1.0, never v1.0.0
    mockGetActivePublicModelMetadata.mockResolvedValue(
      metaFor("bpr-ml25m-v1.1.0"),
    );
    const loadedV110 = await loadActiveMlArtifactBundle();
    expect(loadedV110.status).toBe("loaded");
    if (loadedV110.status !== "loaded") {
      throw new Error("Expected loaded v1.1.0 bundle");
    }
    expect(loadedV110.bundle).not.toBe(firstV100.bundle);
    expect(loadedV110.bundle.versionTag).toBe("bpr-ml25m-v1.1.0");
    expect(Object.keys(loadedV110.bundle.tfidfVocabulary.terms).sort()).toEqual(
      ["baseline_term", "enriched_overview"],
    );
    expect(loadedV110.bundle.itemFactors.factors[0]).toBeCloseTo(0.9, 5);

    // 3. Rollback active metadata to v1.0.0 -> must serve v1.0.0 again cleanly
    mockGetActivePublicModelMetadata.mockResolvedValue(
      metaFor("bpr-ml25m-v1.0.0"),
    );
    const rolledBackV100 = await loadActiveMlArtifactBundle();
    expect(rolledBackV100.status).toBe("loaded");
    if (rolledBackV100.status !== "loaded") {
      throw new Error("Expected loaded rolled-back v1.0.0 bundle");
    }
    expect(rolledBackV100.bundle).toBe(firstV100.bundle);
    expect(rolledBackV100.bundle.versionTag).toBe("bpr-ml25m-v1.0.0");
    expect(Object.keys(rolledBackV100.bundle.tfidfVocabulary.terms)).toEqual([
      "baseline_term",
    ]);

    // 4. Separate root with same versionTag is isolated by rootRealPath::versionTag cache key
    const secondRoot = await createValidArtifactFixture("bpr-ml25m-v1.1.0", {
      terms: { other_root_term: { df: 1, idf: computeSmoothedIdf(50, 1) } },
    });
    tempRoots.push(secondRoot.rootDir);
    const otherRootRes = await loadMlArtifactBundle("bpr-ml25m-v1.1.0", {
      artifactsRoot: secondRoot.rootDir,
    });
    expect(otherRootRes.status).toBe("loaded");
    if (otherRootRes.status !== "loaded") {
      throw new Error("Expected second-root bundle");
    }
    expect(otherRootRes.bundle).not.toBe(loadedV110.bundle);
    expect(Object.keys(otherRootRes.bundle.tfidfVocabulary.terms)).toEqual([
      "other_root_term",
    ]);

    // 5. Clearing cache forces fresh disk read + checksum verification
    await fs.writeFile(
      path.join(v110.versionDir, "item_factors.bin"),
      Buffer.from([0, 1, 2, 3]),
    );
    mockGetActivePublicModelMetadata.mockResolvedValue(
      metaFor("bpr-ml25m-v1.1.0"),
    );
    const stillCached = await loadActiveMlArtifactBundle();
    expect(stillCached.status).toBe("loaded");

    clearArtifactBundleCache();
    const afterCacheClear = await loadActiveMlArtifactBundle();
    expect(afterCacheClear.status).toBe("rejected");
  });
});
