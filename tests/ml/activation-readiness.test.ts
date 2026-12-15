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
import { recommendForUserServer } from "@/lib/ml/recommend-server";
import { DEFAULT_TOKENIZER_CONFIG } from "@/lib/ml/tokenizer";
import { computeSmoothedIdf } from "@/lib/ml/vectorizer";
import type { DiscoveryFilters, MediaItem, SeenMediaEntry } from "@/types/media";

const mockGetActivePublicModelMetadata = vi.fn();
const mockDiscoverMedia = vi.fn();
const mockGetTrendingMovies = vi.fn();
const mockGetTrendingTv = vi.fn();
const mockGetTopRatedMovies = vi.fn();
const mockGetTopRatedTv = vi.fn();

vi.mock("@/lib/supabase/server", () => ({
  getActivePublicModelMetadata: () => mockGetActivePublicModelMetadata(),
}));

vi.mock("@/lib/tmdb/catalog", () => ({
  discoverMedia: (...args: unknown[]) => mockDiscoverMedia(...args),
  getTrendingMovies: (...args: unknown[]) => mockGetTrendingMovies(...args),
  getTrendingTv: (...args: unknown[]) => mockGetTrendingTv(...args),
  getTopRatedMovies: (...args: unknown[]) => mockGetTopRatedMovies(...args),
  getTopRatedTv: (...args: unknown[]) => mockGetTopRatedTv(...args),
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

async function createChecksumTamperedRoot(versionTag: string): Promise<string> {
  const rootDir = await fs.mkdtemp(path.join(os.tmpdir(), "cinemind-bad-ml-"));
  const versionDir = path.join(rootDir, versionTag);
  await fs.mkdir(versionDir, { recursive: true });

  const itemIndexBuf = Buffer.from(
    JSON.stringify({
      schemaVersion: 1,
      items: [{ tmdbId: 862, mediaType: "movie" }],
    }),
    "utf8",
  );
  const itemFactorsBuf = encodeFloat32Buffer([[0.5, -0.4, 0.2]]);
  const originalVocab = Buffer.from(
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

  // Tamper 1 byte in vocab while keeping exact same byte length -> guaranteed CHECKSUM_MISMATCH
  const tamperedVocab = Buffer.from(originalVocab);
  const spaceOffset = tamperedVocab.indexOf("space");
  tamperedVocab[spaceOffset] = "z".charCodeAt(0);

  await fs.writeFile(path.join(versionDir, "item_index.json"), itemIndexBuf);
  await fs.writeFile(path.join(versionDir, "item_factors.bin"), itemFactorsBuf);
  await fs.writeFile(path.join(versionDir, "tfidf_vocab.json"), tamperedVocab);

  const manifest = {
    schemaVersion: 1,
    format: "cinemind_ml_bundle_v1",
    versionTag,
    algorithm: "bpr_mf",
    framework: "pytorch_bpr_mf",
    createdAt: "2026-12-12T16:45:47Z",
    trained: true,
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
        sha256: sha256Hex(originalVocab),
        sizeBytes: originalVocab.byteLength,
        corpusSize: 50,
        termCount: 1,
      },
    },
    metrics: null,
  };

  await fs.writeFile(
    path.join(versionDir, "manifest.json"),
    JSON.stringify(manifest),
  );
  return rootDir;
}

const DEFAULT_FILTERS: DiscoveryFilters = {
  mediaType: "all",
  genreIds: [35],
  genreMode: "or",
  language: "all",
  yearFrom: null,
  yearTo: null,
  minRating: null,
  providerId: null,
  region: "IN",
};

const REAL_ARTIFACTS_ROOT = path.resolve(
  process.cwd(),
  "ml",
  "data",
  "artifacts",
);

const LIKED_HISTORY: readonly SeenMediaEntry[] = [
  {
    tmdbId: 862,
    mediaType: "movie",
    title: "Toy Story",
    posterPath: null,
    genreIds: [10751, 35, 16, 12],
    overview:
      "Led by Woody, Andy's toys live happily in his room until Andy's birthday brings Buzz Lightyear onto the scene.",
    originalLanguage: "en",
    voteAverage: 7.99,
    feedback: "like",
    watchedAt: "2026-12-10T10:00:00Z",
  },
  {
    tmdbId: 243416,
    mediaType: "movie",
    title: "Acéphale",
    posterPath: null,
    genreIds: [9648, 18],
    overview:
      "An experimental arrangement of austerely executed but intensely hallucinatory episodes.",
    originalLanguage: "fr",
    voteAverage: 7.4,
    feedback: "like",
    watchedAt: "2026-12-11T10:00:00Z",
  },
];

const MIXED_CANDIDATES: readonly MediaItem[] = [
  {
    // Indexed inside 51,203-movie BPR index
    tmdbId: 19268,
    mediaType: "movie",
    title: "So Happy Together",
    originalTitle: "Tellement proches",
    overview: "A comedy about family relationships and festive chaos.",
    posterPath: "/sohappy.jpg",
    backdropPath: null,
    releaseDate: "2009-06-17",
    releaseYear: 2009,
    genreIds: [35],
    originalLanguage: "fr",
    voteAverage: 6.53,
    voteCount: 294,
    popularity: 24.5,
  },
  {
    // Intentionally absent from BPR item index
    tmdbId: 999999001,
    mediaType: "movie",
    title: "Cosmic Toy Horizons",
    originalTitle: "Cosmic Toy Horizons",
    overview:
      "A lighthearted adventure starring Woody and Buzz exploring comedy across galaxies.",
    posterPath: "/unindexed.jpg",
    backdropPath: null,
    releaseDate: "2026-06-01",
    releaseYear: 2026,
    genreIds: [35, 12],
    originalLanguage: "en",
    voteAverage: 8.1,
    voteCount: 410,
    popularity: 80.0,
  },
  {
    // TV web series (never in BPR movie index; must receive content-only scoring)
    tmdbId: 70523,
    mediaType: "tv",
    title: "Starlight Kitchen Series",
    originalTitle: "Starlight Kitchen Series",
    overview: "Warm comedy drama series about friends opening a cafe.",
    posterPath: "/series.jpg",
    backdropPath: null,
    releaseDate: "2025-03-14",
    releaseYear: 2025,
    genreIds: [35, 18],
    originalLanguage: "en",
    voteAverage: 8.3,
    voteCount: 620,
    popularity: 95.0,
  },
];

describe("Task 10.7: Pre-Activation Hardening Integration Tests", () => {
  const tempDirs: string[] = [];
  const originalArtifactsDir = process.env.ML_ARTIFACTS_DIR;

  beforeEach(() => {
    vi.clearAllMocks();
    clearArtifactBundleCache();
    mockDiscoverMedia.mockResolvedValue({
      page: 1,
      totalPages: 1,
      totalResults: MIXED_CANDIDATES.length,
      results: MIXED_CANDIDATES,
    });
    mockGetTrendingMovies.mockResolvedValue({
      page: 1,
      totalPages: 1,
      totalResults: 0,
      results: [],
    });
    mockGetTrendingTv.mockResolvedValue({
      page: 1,
      totalPages: 1,
      totalResults: 0,
      results: [],
    });
    mockGetTopRatedMovies.mockResolvedValue({
      page: 1,
      totalPages: 1,
      totalResults: 0,
      results: [],
    });
    mockGetTopRatedTv.mockResolvedValue({
      page: 1,
      totalPages: 1,
      totalResults: 0,
      results: [],
    });
  });

  afterEach(async () => {
    clearArtifactBundleCache();
    if (originalArtifactsDir === undefined) {
      delete process.env.ML_ARTIFACTS_DIR;
    } else {
      process.env.ML_ARTIFACTS_DIR = originalArtifactsDir;
    }
    while (tempDirs.length > 0) {
      const dir = tempDirs.pop()!;
      await fs.rm(dir, { recursive: true, force: true });
    }
  });

  it("degrades safely in recommendForUserServer when artifact is unavailable or rejected by checksum mismatch", async () => {
    // 1. Artifact unavailable (unconfigured ML_ARTIFACTS_DIR / no active metadata)
    delete process.env.ML_ARTIFACTS_DIR;
    mockGetActivePublicModelMetadata.mockResolvedValue(null);

    const unavailableResult = await recommendForUserServer({
      filters: DEFAULT_FILTERS,
      seenHistory: LIKED_HISTORY,
    });

    expect(unavailableResult.artifactStatus).toBe("unavailable");
    expect(unavailableResult.collaborativeActive).toBe(false);
    expect(unavailableResult.usedTextVocabulary).toBe(false);
    expect(unavailableResult.fallbackReasons).toContain("artifact_unavailable");
    expect(unavailableResult.fallbackReasons).toContain("null_tfidf_vocabulary");
    expect(unavailableResult.recommendations.length).toBe(3);
    expect(
      unavailableResult.recommendations.every(
        (rec) => rec.scores.scoringMode === "content_only_fallback",
      ),
    ).toBe(true);

    // Cold-start user also remains supported without artifacts
    const coldStartUnavailable = await recommendForUserServer({
      filters: DEFAULT_FILTERS,
    });
    expect(coldStartUnavailable.artifactStatus).toBe("unavailable");
    expect(coldStartUnavailable.recommendations.length).toBe(3);

    // 2. Checksum mismatch on active bundle triggers fail-closed rejection + content-only fallback
    const badRoot = await createChecksumTamperedRoot("bpr-ml25m-v1.1.0");
    tempDirs.push(badRoot);
    process.env.ML_ARTIFACTS_DIR = badRoot;
    mockGetActivePublicModelMetadata.mockResolvedValue({
      id: "m-bad",
      version_tag: "bpr-ml25m-v1.1.0",
      algorithm: "bpr_mf",
      framework: "pytorch_bpr_mf",
      is_active: true,
      trained_at: "2026-12-12T16:45:47Z",
    });

    const loadDiag = await loadActiveMlArtifactBundle();
    expect(loadDiag).toMatchObject({
      status: "rejected",
      reasonCode: "CHECKSUM_MISMATCH",
    });

    const rejectedResult = await recommendForUserServer({
      filters: DEFAULT_FILTERS,
      seenHistory: LIKED_HISTORY,
    });

    expect(rejectedResult.artifactStatus).toBe("rejected");
    expect(rejectedResult.collaborativeActive).toBe(false);
    expect(rejectedResult.usedTextVocabulary).toBe(false);
    expect(rejectedResult.modelVersionTag).toBeNull();
    expect(rejectedResult.fallbackReasons).toContain("artifact_rejected");
    expect(rejectedResult.fallbackReasons).toContain("null_tfidf_vocabulary");
    expect(rejectedResult.recommendations.length).toBe(3);
    expect(
      rejectedResult.recommendations.every(
        (rec) => rec.scores.scoringMode === "content_only_fallback",
      ),
    ).toBe(true);
  });

  it("switches active version cleanly from v1.0.0 to v1.1.0 in recommendForUserServer and handles mixed Movie/TV catalog", async () => {
    process.env.ML_ARTIFACTS_DIR = REAL_ARTIFACTS_ROOT;

    const metaFor = (tag: string) => ({
      id: `id-${tag}`,
      version_tag: tag,
      algorithm: "bpr_mf",
      framework: "pytorch_bpr_mf",
      is_active: true,
      trained_at: "2026-12-12T16:45:47Z",
    });

    // Step 1: Start active on real v1.0.0
    mockGetActivePublicModelMetadata.mockResolvedValue(
      metaFor("bpr-ml25m-v1.0.0"),
    );
    const v100Res = await recommendForUserServer({
      filters: DEFAULT_FILTERS,
      seenHistory: LIKED_HISTORY,
    });
    expect(v100Res.artifactStatus).toBe("loaded");
    expect(v100Res.modelVersionTag).toBe("bpr-ml25m-v1.0.0");
    expect(v100Res.collaborativeActive).toBe(true);
    expect(v100Res.usedTextVocabulary).toBe(true);

    // Step 2: Switch active version to real v1.1.0
    mockGetActivePublicModelMetadata.mockResolvedValue(
      metaFor("bpr-ml25m-v1.1.0"),
    );
    const v110BundleCheck = await loadMlArtifactBundle("bpr-ml25m-v1.1.0");
    expect(v110BundleCheck.status).toBe("loaded");
    if (v110BundleCheck.status !== "loaded") {
      throw new Error("Expected real v1.1.0 bundle");
    }
    expect(
      Object.keys(v110BundleCheck.bundle.tfidfVocabulary.terms).length,
    ).toBe(25000);
    expect(
      v110BundleCheck.bundle.itemFactors.indexByCompositeKey.has("movie:19268"),
    ).toBe(true);
    expect(
      v110BundleCheck.bundle.itemFactors.indexByCompositeKey.has(
        "movie:999999001",
      ),
    ).toBe(false);
    expect(
      v110BundleCheck.bundle.itemFactors.indexByCompositeKey.has("tv:70523"),
    ).toBe(false);

    const v110Res = await recommendForUserServer({
      filters: DEFAULT_FILTERS,
      seenHistory: LIKED_HISTORY,
    });

    expect(v110Res.artifactStatus).toBe("loaded");
    expect(v110Res.modelVersionTag).toBe("bpr-ml25m-v1.1.0");
    expect(v110Res.modelTrained).toBe(true);
    expect(v110Res.collaborativeActive).toBe(true);
    expect(v110Res.usedTextVocabulary).toBe(true);
    expect(v110Res.recommendations).toHaveLength(3);

    const byKey = new Map(
      v110Res.recommendations.map((rec) => [
        `${rec.mediaType}:${rec.tmdbId}`,
        rec,
      ]),
    );

    const indexedMovie = byKey.get("movie:19268");
    const unindexedMovie = byKey.get("movie:999999001");
    const tvSeries = byKey.get("tv:70523");

    expect(indexedMovie).toBeDefined();
    expect(unindexedMovie).toBeDefined();
    expect(tvSeries).toBeDefined();
    if (!indexedMovie || !unindexedMovie || !tvSeries) {
      throw new Error("Expected all three mixed Movie/TV candidates to be ranked");
    }

    // Indexed movie receives hybrid CF+CB scoring
    expect(indexedMovie.scores.scoringMode).toBe("hybrid_cf_cb");
    expect(indexedMovie.scores.collaborativeDetails?.isEligible).toBe(true);
    expect(indexedMovie.scores.collaborativeDetails?.source).toBe("bpr_mf");
    expect(indexedMovie.scores.collaborativeScore).not.toBeNull();

    // Unindexed movie & TV series remain eligible for ranking via content-only fallback
    expect(unindexedMovie.scores.scoringMode).toBe("content_only_fallback");
    expect(unindexedMovie.scores.collaborativeDetails?.isEligible).toBe(false);
    expect(unindexedMovie.scores.collaborativeDetails?.source).toBe(
      "unavailable_cold_start",
    );
    expect(unindexedMovie.scores.collaborativeScore).toBeNull();
    expect(
      unindexedMovie.scores.contentBreakdown?.tfidfSimilarity,
    ).toBeGreaterThan(0);

    expect(tvSeries.scores.scoringMode).toBe("content_only_fallback");
    expect(tvSeries.scores.collaborativeDetails?.isEligible).toBe(false);
    expect(tvSeries.scores.collaborativeDetails?.source).toBe(
      "unavailable_cold_start",
    );
    expect(tvSeries.scores.collaborativeScore).toBeNull();
  });
});
