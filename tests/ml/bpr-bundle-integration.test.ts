import fs from "node:fs";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  clearArtifactBundleCache,
  loadMlArtifactBundle,
} from "@/lib/ml/artifacts";
import {
  computeWeightedAverageFoldIn,
  scoreCandidateCollaborative,
} from "@/lib/ml/collaborative";
import {
  vectorizeMediaItem,
  vectorizeTextWithVocabulary,
} from "@/lib/ml/vectorizer";
import { DEFAULT_TOKENIZER_CONFIG } from "@/lib/ml/tokenizer";
import type { SeenMediaEntry } from "@/types/media";

vi.mock("@/lib/supabase/server", () => ({
  getActivePublicModelMetadata: vi.fn().mockResolvedValue(null),
}));

interface ReferenceMovieSample {
  tmdbId: number;
  mediaType: "movie";
  expectedRowIndex: number;
  factors64: number[];
  bias: number;
  expectedRawBprScore: number;
}

interface PyTorchReferenceFixture {
  versionTag: string;
  embeddingDim: number;
  expectedItemCount: number;
  expectedExcludedUntrainedTmdbId: number;
  probeUserVector: number[];
  sampleMovies: ReferenceMovieSample[];
}

function loadPyTorchReference(): PyTorchReferenceFixture {
  const fixturePath = path.resolve(
    process.cwd(),
    "ml",
    "tests",
    "fixtures",
    "bpr_pytorch_reference.json",
  );
  return JSON.parse(
    fs.readFileSync(fixturePath, "utf-8"),
  ) as PyTorchReferenceFixture;
}

describe("Step 9B: Real Python BPR Bundle -> TypeScript Loader Integration", () => {
  const originalArtifactsDir = process.env.ML_ARTIFACTS_DIR;

  beforeEach(() => {
    clearArtifactBundleCache();
    process.env.ML_ARTIFACTS_DIR = path.resolve(
      process.cwd(),
      "ml",
      "data",
      "artifacts",
    );
  });

  afterEach(() => {
    clearArtifactBundleCache();
    if (originalArtifactsDir === undefined) {
      delete process.env.ML_ARTIFACTS_DIR;
    } else {
      process.env.ML_ARTIFACTS_DIR = originalArtifactsDir;
    }
  });

  it("loads bpr-ml25m-v1.0.0 via real loadMlArtifactBundle and matches PyTorch factors & scores", async () => {
    const ref = loadPyTorchReference();

    const result = await loadMlArtifactBundle(ref.versionTag, {
      bypassCache: true,
    });

    expect(result.status).toBe("loaded");
    if (result.status !== "loaded") {
      throw new Error(`Expected loaded bundle, got ${result.reasonCode}: ${result.message}`);
    }

    const { bundle } = result;
    expect(bundle.versionTag).toBe("bpr-ml25m-v1.0.0");
    expect(bundle.trained).toBe(true);
    expect(bundle.algorithm).toBe("bpr_mf");
    expect(bundle.framework).toBe("pytorch_bpr_mf");

    // Item factors & binary length verification
    const store = bundle.itemFactors;
    expect(store.embeddingDim).toBe(ref.embeddingDim);
    expect(store.itemCount).toBe(ref.expectedItemCount);
    expect(store.factors.length).toBe(ref.expectedItemCount * (ref.embeddingDim + 1));
    expect(store.bprScoreMin).toBeLessThan(store.bprScoreMax);

    // Frozen TF-IDF vocabulary loaded & synchronized
    expect(bundle.tfidfVocabulary.versionTag).toBe("bpr-ml25m-v1.0.0");
    expect(bundle.tfidfVocabulary.corpusSize).toBe(51203);
    expect(Object.keys(bundle.tfidfVocabulary.terms).length).toBe(7366);
    const textVec = vectorizeTextWithVocabulary(
      "Toy Story space adventure",
      bundle.tfidfVocabulary,
    );
    expect(textVec.l2Norm).toBeCloseTo(1.0, 10);

    // Exact row-by-row Float32 parity and collaborative BPR score parity against PyTorch
    const stride = store.embeddingDim + 1;
    for (const sample of ref.sampleMovies) {
      const key = `${sample.mediaType}:${sample.tmdbId}`;
      const rowIdx = store.indexByCompositeKey.get(key);
      expect(rowIdx).toBe(sample.expectedRowIndex);

      const base = sample.expectedRowIndex * stride;
      for (let k = 0; k < ref.embeddingDim; k++) {
        expect(store.factors[base + k]).toBeCloseTo(sample.factors64[k]!, 5);
      }
      expect(store.factors[base + ref.embeddingDim]).toBeCloseTo(sample.bias, 5);

      const scored = scoreCandidateCollaborative(
        store,
        ref.probeUserVector,
        sample.mediaType,
        sample.tmdbId,
      );
      expect(scored.isEligible).toBe(true);
      expect(scored.source).toBe("bpr_mf");
      expect(scored.rawBprScore).not.toBeNull();
      expect(scored.rawBprScore!).toBeCloseTo(sample.expectedRawBprScore, 4);
      expect(scored.normalizedScore).not.toBeNull();
      expect(scored.normalizedScore!).toBeGreaterThanOrEqual(0);
      expect(scored.normalizedScore!).toBeLessThanOrEqual(1);
    }

    // TV shows and untrained val/test-only movies remain strictly ineligible
    const tvScore = scoreCandidateCollaborative(
      store,
      ref.probeUserVector,
      "tv",
      ref.sampleMovies[0]!.tmdbId,
    );
    expect(tvScore.isEligible).toBe(false);
    expect(tvScore.rawBprScore).toBeNull();
    expect(tvScore.source).toBe("unavailable_cold_start");

    const untrainedScore = scoreCandidateCollaborative(
      store,
      ref.probeUserVector,
      "movie",
      ref.expectedExcludedUntrainedTmdbId,
    );
    expect(untrainedScore.isEligible).toBe(false);
    expect(untrainedScore.rawBprScore).toBeNull();
    expect(untrainedScore.source).toBe("unavailable_cold_start");

    // Weighted-average fold-in over real exported factors works cleanly
    const seenHistory: SeenMediaEntry[] = [
      {
        tmdbId: 862,
        mediaType: "movie",
        title: "Toy Story",
        posterPath: null,
        genreIds: [16, 35, 10751],
        overview: "Animated toy story adventure",
        originalLanguage: "en",
        voteAverage: 8.0,
        feedback: "like",
        watchedAt: "2026-12-01T10:00:00Z",
      },
      {
        tmdbId: 680,
        mediaType: "movie",
        title: "Pulp Fiction",
        posterPath: null,
        genreIds: [80, 53],
        overview: "Animated toy story adventure",
        originalLanguage: "en",
        voteAverage: 8.5,
        feedback: "like",
        watchedAt: "2026-12-02T10:00:00Z",
      },
      {
        tmdbId: 27205,
        mediaType: "movie",
        title: "Inception",
        posterPath: null,
        genreIds: [28, 878],
        overview: "Animated toy story adventure",
        originalLanguage: "en",
        voteAverage: 8.8,
        feedback: "neutral",
        watchedAt: "2026-12-03T10:00:00Z",
      },
    ];

    const foldIn = computeWeightedAverageFoldIn(store, seenHistory, []);
    expect(foldIn.status).toBe("computed");
    expect(foldIn.method).toBe("weighted_average");
    expect(foldIn.eligiblePositiveCount).toBe(2);
    expect(foldIn.excludedNeutralOrTelemetryCount).toBe(1);
    expect(foldIn.userVector).toHaveLength(64);

    const foldedRecScore = scoreCandidateCollaborative(
      store,
      foldIn.userVector,
      "movie",
      27205,
    );
    expect(foldedRecScore.isEligible).toBe(true);
    expect(Number.isFinite(foldedRecScore.rawBprScore)).toBe(true);
  });

  it("loads inactive bpr-ml25m-v1.1.0 bundle, preserves v1.0.0 BPR parity, and vectorizes real TMDB records", async () => {
    const ref = loadPyTorchReference();

    const artifactsRoot = path.resolve(
      process.cwd(),
      "ml",
      "data",
      "artifacts",
    );
    const v100Dir = path.join(artifactsRoot, "bpr-ml25m-v1.0.0");
    const v110Dir = path.join(artifactsRoot, "bpr-ml25m-v1.1.0");

    // Verify file-level BPR parity and distinct enriched TF-IDF payload
    expect(
      fs
        .readFileSync(path.join(v110Dir, "item_index.json"))
        .equals(fs.readFileSync(path.join(v100Dir, "item_index.json"))),
    ).toBe(true);
    expect(
      fs
        .readFileSync(path.join(v110Dir, "item_factors.bin"))
        .equals(fs.readFileSync(path.join(v100Dir, "item_factors.bin"))),
    ).toBe(true);
    expect(
      fs
        .readFileSync(path.join(v110Dir, "tfidf_vocab.json"))
        .equals(fs.readFileSync(path.join(v100Dir, "tfidf_vocab.json"))),
    ).toBe(false);

    const rawManifest = JSON.parse(
      fs.readFileSync(path.join(v110Dir, "manifest.json"), "utf-8"),
    ) as {
      versionTag: string;
      trained: boolean;
      genreMappingVersion: string;
      modelConfig: { embeddingDim: number; epochsTrained: number };
      trainingDataset: { sources: string[]; mappedItemCount: number };
      artifacts: {
        itemFactors: { itemCount: number; strideFloats: number };
        tfidfVocab: { corpusSize: number; termCount: number };
      };
    };
    expect(rawManifest.versionTag).toBe("bpr-ml25m-v1.1.0");
    expect(rawManifest.trained).toBe(true);
    expect(rawManifest.genreMappingVersion).toBe("cinemind-genre-map-v1");
    expect(rawManifest.modelConfig.embeddingDim).toBe(64);
    expect(rawManifest.modelConfig.epochsTrained).toBe(10);
    expect(rawManifest.trainingDataset.sources).toEqual([
      "movielens_25m",
      "tmdb_metadata",
    ]);
    expect(rawManifest.trainingDataset.mappedItemCount).toBe(51203);
    expect(rawManifest.artifacts.tfidfVocab.corpusSize).toBe(51203);
    expect(rawManifest.artifacts.tfidfVocab.termCount).toBe(25000);

    const result = await loadMlArtifactBundle("bpr-ml25m-v1.1.0", {
      bypassCache: true,
    });
    expect(result.status).toBe("loaded");
    if (result.status !== "loaded") {
      throw new Error(
        `Expected loaded v1.1.0 bundle, got ${result.reasonCode}: ${result.message}`,
      );
    }

    const { bundle } = result;
    expect(bundle.versionTag).toBe("bpr-ml25m-v1.1.0");
    expect(bundle.trained).toBe(true);
    expect(bundle.algorithm).toBe("bpr_mf");
    expect(bundle.framework).toBe("pytorch_bpr_mf");

    const store = bundle.itemFactors;
    expect(store.itemCount).toBe(51203);
    expect(store.embeddingDim).toBe(64);
    expect(store.factors.length).toBe(51203 * 65);
    expect(store.bprScoreMin).toBeLessThan(store.bprScoreMax);

    // Exact PyTorch embedding/bias/score parity against v1.0.0 reference fixture
    const stride = store.embeddingDim + 1;
    for (const sample of ref.sampleMovies) {
      const key = `${sample.mediaType}:${sample.tmdbId}`;
      const rowIdx = store.indexByCompositeKey.get(key);
      expect(rowIdx).toBe(sample.expectedRowIndex);

      const base = sample.expectedRowIndex * stride;
      for (let d = 0; d < ref.embeddingDim; d++) {
        expect(store.factors[base + d]).toBeCloseTo(sample.factors64[d]!, 5);
      }
      expect(store.factors[base + ref.embeddingDim]).toBeCloseTo(
        sample.bias,
        5,
      );

      const scored = scoreCandidateCollaborative(
        store,
        ref.probeUserVector,
        "movie",
        sample.tmdbId,
      );
      expect(scored.isEligible).toBe(true);
      expect(scored.rawBprScore).toBeCloseTo(sample.expectedRawBprScore, 4);
    }

    // Untrained and TV exclusions remain enforced
    expect(
      scoreCandidateCollaborative(
        store,
        ref.probeUserVector,
        "movie",
        ref.expectedExcludedUntrainedTmdbId,
      ).isEligible,
    ).toBe(false);
    expect(
      scoreCandidateCollaborative(
        store,
        ref.probeUserVector,
        "tv",
        ref.sampleMovies[0]!.tmdbId,
      ).isEligible,
    ).toBe(false);

    // Enriched 25k TF-IDF vocabulary & tokenizer parity
    expect(bundle.tfidfVocabulary.versionTag).toBe("bpr-ml25m-v1.1.0");
    expect(bundle.tfidfVocabulary.corpusSize).toBe(51203);
    expect(bundle.tfidfVocabulary.tokenizerConfig).toEqual(
      DEFAULT_TOKENIZER_CONFIG,
    );
    expect(Object.keys(bundle.tfidfVocabulary.terms).length).toBe(25000);

    // Real TMDB metadata samples from tmdb_trained_checkpoint.jsonl
    const enSampleVec = vectorizeMediaItem(
      {
        tmdbId: 862,
        mediaType: "movie",
        title: "Toy Story",
        overview:
          "Led by Woody, Andy's toys live happily in his room until Andy's birthday brings Buzz Lightyear onto the scene. Afraid of losing his place in Andy's heart, Woody plots against Buzz. But when circumstances separate Buzz and Woody from their owner, the duo eventually learns to put aside their differences.",
        genreIds: [10751, 35, 16, 12],
        originalLanguage: "en",
      },
      bundle.tfidfVocabulary,
    );
    expect(enSampleVec.text.l2Norm).toBeCloseTo(1, 5);
    expect(Object.keys(enSampleVec.text.terms).length).toBeGreaterThanOrEqual(5);
    expect(enSampleVec.language.dimensions["lang:en"]).toBe(1);
    expect(Object.keys(enSampleVec.genre.exactDimensions).length).toBe(4);
    expect(
      Object.keys(enSampleVec.genre.canonicalDimensions).length,
    ).toBeGreaterThanOrEqual(3);
    expect(
      Object.keys(enSampleVec.denseOrSparseCombined).some((k) =>
        k.startsWith("text:"),
      ),
    ).toBe(true);
    expect(
      scoreCandidateCollaborative(store, ref.probeUserVector, "movie", 862)
        .isEligible,
    ).toBe(true);

    // Non-English accented title + French language + overview
    const frAccentedVec = vectorizeMediaItem(
      {
        tmdbId: 243416,
        mediaType: "movie",
        title: "Acéphale",
        overview:
          "An experimental arrangement of austerely executed but intensely hallucinatory episodes that build into a nightmarish fever of isolation and hopelessness.",
        genreIds: [9648, 18],
        originalLanguage: "fr",
      },
      bundle.tfidfVocabulary,
    );
    expect(frAccentedVec.text.l2Norm).toBeCloseTo(1, 5);
    expect(Object.keys(frAccentedVec.text.terms).length).toBeGreaterThan(0);
    expect(frAccentedVec.language.dimensions["lang:fr"]).toBe(1);
    expect(
      scoreCandidateCollaborative(store, ref.probeUserVector, "movie", 243416)
        .isEligible,
    ).toBe(true);

    // Empty overview TMDB record (falls back smoothly to title + genre + language)
    const emptyOverviewVec = vectorizeMediaItem(
      {
        tmdbId: 19268,
        mediaType: "movie",
        title: "So Happy Together",
        overview: "",
        genreIds: [35],
        originalLanguage: "fr",
      },
      bundle.tfidfVocabulary,
    );
    expect(emptyOverviewVec.language.dimensions["lang:fr"]).toBe(1);
    expect(emptyOverviewVec.l2Norm).toBeGreaterThan(0);
    expect(
      scoreCandidateCollaborative(store, ref.probeUserVector, "movie", 19268)
        .isEligible,
    ).toBe(true);

    // TMDB not_found record retained in BPR index; metadata sparse fallback handles empty text/genres
    const notFoundVec = vectorizeMediaItem(
      {
        tmdbId: 269797,
        mediaType: "movie",
        title: "",
        overview: "",
        genreIds: [],
        originalLanguage: "",
      },
      bundle.tfidfVocabulary,
    );
    expect(notFoundVec.text.l2Norm).toBe(0);
    expect(
      scoreCandidateCollaborative(store, ref.probeUserVector, "movie", 269797)
        .isEligible,
    ).toBe(true);

    // Collaborative weighted-average fold-in works cleanly with v1.1.0 store
    const foldHistory: SeenMediaEntry[] = [
      {
        tmdbId: 862,
        mediaType: "movie",
        title: "Toy Story",
        posterPath: null,
        genreIds: [10751, 35, 16, 12],
        overview: "Led by Woody, Andy's toys live happily in his room.",
        originalLanguage: "en",
        voteAverage: 7.991,
        feedback: "like",
        watchedAt: "2026-12-12T10:00:00Z",
      },
      {
        tmdbId: 243416,
        mediaType: "movie",
        title: "Acéphale",
        posterPath: null,
        genreIds: [9648, 18],
        overview: "An experimental arrangement of episodes.",
        originalLanguage: "fr",
        voteAverage: 7.4,
        feedback: "like",
        watchedAt: "2026-12-12T11:00:00Z",
      },
    ];
    const foldIn = computeWeightedAverageFoldIn(store, foldHistory, []);
    expect(foldIn.status).toBe("computed");
    expect(foldIn.eligiblePositiveCount).toBe(2);
    expect(foldIn.userVector).toHaveLength(64);
    const foldScore = scoreCandidateCollaborative(
      store,
      foldIn.userVector,
      "movie",
      19268,
    );
    expect(foldScore.isEligible).toBe(true);
    expect(Number.isFinite(foldScore.rawBprScore)).toBe(true);
  });
});
