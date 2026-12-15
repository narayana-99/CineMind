import { describe, expect, it } from "vitest";
import {
  calibrateBprScore,
  type CollaborativeItemFactorStore,
  DEFAULT_COLLABORATIVE_CALIBRATION,
  scoreCandidateCollaborative,
} from "@/lib/ml/collaborative";
import {
  DEFAULT_RANKING_WEIGHTS,
  generateHybridRecommendations,
  rankAllHybridRecommendations,
} from "@/lib/ml/recommender";
import {
  BAYESIAN_QUALITY_PRIOR,
  buildUserContentProfile,
  computeBayesianQualitySignal,
  computeColdStartCandidateSignals,
} from "@/lib/ml/scoring";
import type { MediaItem, SeenMediaEntry } from "@/types/media";

function makeMedia(overrides: Partial<MediaItem> = {}): MediaItem {
  return {
    tmdbId: 500,
    mediaType: "movie",
    title: "Reference Film",
    originalTitle: "Reference Film",
    overview: "A dramatic story about friendship and discovery.",
    posterPath: "/poster.jpg",
    backdropPath: null,
    releaseDate: "2024-01-01",
    releaseYear: 2024,
    genreIds: [18],
    originalLanguage: "en",
    voteAverage: 7.5,
    voteCount: 2500,
    popularity: 40,
    ...overrides,
  };
}

function makeSeenLike(tmdbId: number, genreIds: readonly number[] = [18]): SeenMediaEntry {
  return {
    tmdbId,
    mediaType: "movie",
    title: `Liked ${tmdbId}`,
    posterPath: null,
    genreIds: [...genreIds],
    overview: "A dramatic story about friendship and discovery.",
    originalLanguage: "en",
    voteAverage: 8.0,
    feedback: "like",
    watchedAt: "2026-12-10T10:00:00.000Z",
  };
}

/**
 * Constructs a store with the real MovieLens 25M `bprScoreMin`/`bprScoreMax` bounds
 * (`-18.7689` to `+16.9231`) so tests exercise realistic fold-in score scales.
 */
function makeRealisticScaleStore(items: ReadonlyArray<{
  readonly tmdbId: number;
  readonly vector: readonly [number, number];
  readonly bias: number;
}>): CollaborativeItemFactorStore {
  const factors = new Float32Array(items.length * 3);
  const indexByCompositeKey = new Map<string, number>();

  items.forEach((entry, idx) => {
    factors[idx * 3] = entry.vector[0];
    factors[idx * 3 + 1] = entry.vector[1];
    factors[idx * 3 + 2] = entry.bias;
    indexByCompositeKey.set(`movie:${entry.tmdbId}`, idx);
  });

  return {
    versionTag: "bpr-ml25m-v1.1.0",
    embeddingDim: 2,
    itemCount: items.length,
    bprScoreMin: -18.768878936767578,
    bprScoreMax: 16.923112869262695,
    indexByCompositeKey,
    factors,
  };
}

describe("Task 11.11.27 — P0 Calibration & Bayesian Vote-Count Quality Shrinkage", () => {
  describe("Issue A: Cross-Mode Collaborative Calibration", () => {
    it("aligns realistic fold-in raw scores cleanly onto content scale without suppressing embedded movies below unembedded movies or TV series", () => {
      const store = makeRealisticScaleStore([
        { tmdbId: 100, vector: [1.2, 0.2], bias: 0.0 },
        { tmdbId: 101, vector: [1.1, 0.3], bias: 0.0 },
        // Strong fold-in match (`raw ~ -1.6 + 2.2 = +0.6` -> uNorm ~ 0.542, previously compressed to 0.542 < content ~ 0.85)
        { tmdbId: 200, vector: [1.5, 0.3], bias: -1.1 },
        // Average fold-in item (`raw ~ -1.8` -> uNorm ~ 0.475)
        { tmdbId: 201, vector: [0.1, 0.0], bias: -1.9 },
      ]);

      const seen = [makeSeenLike(100), makeSeenLike(101)];
      const embeddedStrong = makeMedia({
        tmdbId: 200,
        mediaType: "movie",
        title: "Strong CF Embedded Movie",
        genreIds: [18, 53], // partial overlap -> realistic normCB (~0.75-0.85)
        originalLanguage: "fr",
        voteAverage: 7.5,
        voteCount: 2500,
      });
      const unembeddedMovie = makeMedia({
        tmdbId: 9001,
        mediaType: "movie",
        title: "Unembedded Movie Same Content",
        genreIds: [18, 53],
        originalLanguage: "fr",
        voteAverage: 7.5,
        voteCount: 2500,
      });
      const tvSeries = makeMedia({
        tmdbId: 8001,
        mediaType: "tv",
        title: "Unembedded TV Series Same Content",
        genreIds: [18, 80],
        originalLanguage: "fr",
        voteAverage: 7.5,
        voteCount: 2500,
      });

      const res = generateHybridRecommendations({
        candidates: [unembeddedMovie, tvSeries, embeddedStrong],
        seenHistory: seen,
        vocabulary: null,
        itemFactorStore: store,
        artifactStatus: "loaded",
        artifactTrained: true,
        rankingWeights: DEFAULT_RANKING_WEIGHTS,
      });

      const cfItem = res.recommendations.find((r) => r.tmdbId === 200)!;
      const unembItem = res.recommendations.find((r) => r.tmdbId === 9001)!;
      const tvItem = res.recommendations.find((r) => r.tmdbId === 8001)!;

      expect(cfItem.scores.scoringMode).toBe("hybrid_cf_cb");
      expect(unembItem.scores.scoringMode).toBe("content_only_fallback");
      expect(tvItem.scores.scoringMode).toBe("content_only_fallback");
      expect(tvItem.scores.collaborativeScore).toBeNull();

      // Strong CF match on matching content must now genuinely outrank equal/similar unembedded titles
      expect(cfItem.scores.collaborativeScore!).toBeGreaterThan(0.75);
      expect(cfItem.scores.hybridScore).toBeGreaterThan(unembItem.scores.hybridScore);
      expect(cfItem.scores.hybridScore).toBeGreaterThan(tvItem.scores.hybridScore);
    });

    it("preserves within-mode strict collaborative ordering, bounded (0,1) range, and pool-size invariance", () => {
      const bMin = -18.768878936767578;
      const bMax = 16.923112869262695;

      // Typical operating region + extreme positive/negative tails
      const rawSequence = [-100, -25, -18.77, -6, -3.2, -1.8, -0.2, 2.5, 10, 25, 100];
      const calibrated = rawSequence.map((r) => calibrateBprScore(r, bMin, bMax));

      for (let i = 0; i < calibrated.length; i++) {
        expect(Number.isFinite(calibrated[i]!)).toBe(true);
        expect(calibrated[i]!).toBeGreaterThanOrEqual(0);
        expect(calibrated[i]!).toBeLessThanOrEqual(1);
        if (i > 0) {
          expect(calibrated[i]!).toBeGreaterThan(calibrated[i - 1]!);
        }
      }

      // Calibration center matches expected constant at empirical fold-in center
      const rawAtCenter = bMin + DEFAULT_COLLABORATIVE_CALIBRATION.foldInCenterRatio * (bMax - bMin);
      expect(calibrateBprScore(rawAtCenter, bMin, bMax)).toBeCloseTo(
        DEFAULT_COLLABORATIVE_CALIBRATION.targetCenter,
        6,
      );

      // Invalid / NaN / zero-span stores safe fallback
      expect(calibrateBprScore(Number.NaN, bMin, bMax)).toBe(0);
      expect(calibrateBprScore(1.0, 5.0, 5.0)).toBe(0);

      // Different store ranges (narrow [-2, 2], skewed [0, 100]) stay strictly ordered & bounded
      expect(calibrateBprScore(1.2, -2, 2)).toBeGreaterThan(calibrateBprScore(-0.5, -2, 2));
      expect(calibrateBprScore(70, 0, 100)).toBeGreaterThan(calibrateBprScore(30, 0, 100));

      // Pool-size invariance: M=1 vs M=250 yields identical item collaborativeScore & hybridScore
      const store = makeRealisticScaleStore([
        { tmdbId: 100, vector: [1, 0], bias: 0 },
        { tmdbId: 101, vector: [1, 0], bias: 0 },
        { tmdbId: 200, vector: [0.8, 0], bias: -1.5 },
      ]);
      const seen = [makeSeenLike(100), makeSeenLike(101)];
      const targetCand = makeMedia({ tmdbId: 200, voteAverage: 7.5, voteCount: 2500 });
      const paddingCands = Array.from({ length: 249 }, (_, idx) =>
        makeMedia({ tmdbId: 10_000 + idx, popularity: 1 + idx, voteCount: 2500 }),
      );

      const smallPool = rankAllHybridRecommendations({
        candidates: [targetCand],
        seenHistory: seen,
        vocabulary: null,
        itemFactorStore: store,
        artifactStatus: "loaded",
      });
      const largePool = rankAllHybridRecommendations({
        candidates: [targetCand, ...paddingCands],
        seenHistory: seen,
        vocabulary: null,
        itemFactorStore: store,
        artifactStatus: "loaded",
        retrievalOptions: { maxCandidates: 250 },
      });

      const smallItem = smallPool.rankedItems.find((r) => r.tmdbId === 200)!;
      const largeItem = largePool.rankedItems.find((r) => r.tmdbId === 200)!;
      expect(largePool.totalCandidatesEvaluated).toBe(250);
      expect(smallItem.scores.collaborativeScore).toBe(largeItem.scores.collaborativeScore);
      expect(smallItem.scores.hybridScore).toBe(largeItem.scores.hybridScore);
    });

    it("handles cold-start users, insufficient (<2) likes, and missing embeddings cleanly without bypassing guest CF guards", () => {
      const store = makeRealisticScaleStore([
        { tmdbId: 100, vector: [1, 0], bias: 0 },
        { tmdbId: 200, vector: [1, 0], bias: 0 },
      ]);
      const cand = makeMedia({ tmdbId: 200 });

      // Cold-start user
      const coldRes = generateHybridRecommendations({
        candidates: [cand],
        vocabulary: null,
        itemFactorStore: store,
        artifactStatus: "loaded",
      });
      expect(coldRes.collaborativeActive).toBe(false);
      expect(coldRes.recommendations[0]?.scores.scoringMode).toBe("cold_start_bayesian");
      expect(coldRes.recommendations[0]?.scores.collaborativeScore).toBeNull();

      // 1 eligible like (< 2 minimum) -> content_only_fallback
      const oneLikeRes = generateHybridRecommendations({
        candidates: [cand],
        seenHistory: [makeSeenLike(100)],
        vocabulary: null,
        itemFactorStore: store,
        artifactStatus: "loaded",
      });
      expect(oneLikeRes.collaborativeActive).toBe(false);
      expect(oneLikeRes.fallbackReasons).toContain("insufficient_collaborative_history");
      expect(oneLikeRes.recommendations[0]?.scores.scoringMode).toBe("content_only_fallback");
      expect(oneLikeRes.recommendations[0]?.scores.collaborativeScore).toBeNull();

      // Direct collaborative scorer on missing composite key
      const missingScore = scoreCandidateCollaborative(store, [1, 0], "movie", 999999);
      expect(missingScore.isEligible).toBe(false);
      expect(missingScore.normalizedScore).toBeNull();
    });
  });

  describe("Issue B: Bayesian Vote-Count Quality Shrinkage", () => {
    it("shrinks zero, 1-vote, and 2-vote extreme ratings toward C while rewarding high-confidence quality", () => {
      const expectedPriorNorm =
        BAYESIAN_QUALITY_PRIOR.referenceMeanRating / BAYESIAN_QUALITY_PRIOR.maxRating;

      expect(computeBayesianQualitySignal(10.0, 0)).toBeCloseTo(expectedPriorNorm, 6);
      expect(computeBayesianQualitySignal(0.0, 0)).toBeCloseTo(expectedPriorNorm, 6);

      const oneVoteTen = computeBayesianQualitySignal(10.0, 1);
      const twoVotesTen = computeBayesianQualitySignal(10.0, 2);
      const highConfidenceEightFive = computeBayesianQualitySignal(8.5, 25_000);

      expect(oneVoteTen).toBeGreaterThan(expectedPriorNorm);
      expect(oneVoteTen).toBeLessThan(0.62);
      expect(twoVotesTen).toBeGreaterThan(oneVoteTen);
      expect(highConfidenceEightFive).toBeGreaterThan(0.845);
      expect(highConfidenceEightFive).toBeLessThanOrEqual(0.85);
      expect(highConfidenceEightFive).toBeGreaterThan(oneVoteTen);
    });

    it("handles missing/null/invalid ratings and vote counts safely within [0, 1]", () => {
      const priorNorm =
        BAYESIAN_QUALITY_PRIOR.referenceMeanRating / BAYESIAN_QUALITY_PRIOR.maxRating;

      expect(computeBayesianQualitySignal(10.0, undefined)).toBeCloseTo(priorNorm, 6);
      expect(computeBayesianQualitySignal(10.0, null)).toBeCloseTo(priorNorm, 6);
      expect(computeBayesianQualitySignal(10.0, -50)).toBeCloseTo(priorNorm, 6);
      expect(computeBayesianQualitySignal(10.0, Number.NaN)).toBeCloseTo(priorNorm, 6);
      expect(computeBayesianQualitySignal(Number.NaN, 5000)).toBeCloseTo(priorNorm, 6);
      expect(computeBayesianQualitySignal(undefined, 5000)).toBeCloseTo(priorNorm, 6);
      expect(computeBayesianQualitySignal(Number.POSITIVE_INFINITY, 5000)).toBeCloseTo(priorNorm, 6);

      // Clamping out-of-range ratings at valid [0, 10] boundaries
      const minRatingHighVotes = computeBayesianQualitySignal(-3, 50_000);
      const maxRatingHighVotes = computeBayesianQualitySignal(15, 50_000);
      expect(minRatingHighVotes).toBeGreaterThanOrEqual(0);
      expect(minRatingHighVotes).toBeLessThan(0.05);
      expect(maxRatingHighVotes).toBeLessThanOrEqual(1);
      expect(maxRatingHighVotes).toBeGreaterThan(0.97);
    });

    it("applies identical Bayesian quality shrinkage across cold_start, content_only, and hybrid modes", () => {
      const store = makeRealisticScaleStore([
        { tmdbId: 100, vector: [1, 0], bias: 0 },
        { tmdbId: 101, vector: [1, 0], bias: 0 },
        { tmdbId: 300, vector: [0.5, 0.5], bias: -1.5 },
      ]);
      const lowVoteTen = makeMedia({
        tmdbId: 300,
        title: "One Vote 10.0",
        voteAverage: 10.0,
        voteCount: 1,
        popularity: 50,
      });
      const highVoteMasterpiece = makeMedia({
        tmdbId: 301,
        title: "High Confidence Classic",
        voteAverage: 8.6,
        voteCount: 25_000,
        popularity: 50,
      });

      const emptyProfile = buildUserContentProfile({ vocabulary: null });
      const sLow = computeColdStartCandidateSignals(emptyProfile, lowVoteTen, 100);
      const sHigh = computeColdStartCandidateSignals(emptyProfile, highVoteMasterpiece, 100);
      expect(sHigh.qualitySignal).toBeGreaterThan(sLow.qualitySignal);

      // Cold start ranking
      const csRes = generateHybridRecommendations({
        candidates: [lowVoteTen, highVoteMasterpiece],
        vocabulary: null,
        itemFactorStore: null,
        artifactStatus: "unavailable",
      });
      expect(csRes.recommendations[0]?.tmdbId).toBe(301);

      // Content-only fallback ranking (same content & popularity, quality decides)
      const cbRes = generateHybridRecommendations({
        candidates: [lowVoteTen, highVoteMasterpiece],
        preferences: { preferredGenres: [18], preferredLanguages: ["en"], region: "IN", onboardingCompleted: true },
        vocabulary: null,
        itemFactorStore: null,
        artifactStatus: "unavailable",
      });
      expect(cbRes.recommendations[0]?.tmdbId).toBe(301);
      expect(cbRes.recommendations[0]?.scores.qualityScore).toBeCloseTo(sHigh.qualitySignal, 6);
      expect(cbRes.recommendations[1]?.scores.qualityScore).toBeCloseTo(sLow.qualitySignal, 6);

      // Hybrid mode also records shrunk qualityScore on candidate 300
      const hybRes = generateHybridRecommendations({
        candidates: [lowVoteTen],
        seenHistory: [makeSeenLike(100), makeSeenLike(101)],
        vocabulary: null,
        itemFactorStore: store,
        artifactStatus: "loaded",
      });
      expect(hybRes.recommendations[0]?.scores.scoringMode).toBe("hybrid_cf_cb");
      expect(hybRes.recommendations[0]?.scores.qualityScore).toBeCloseTo(sLow.qualitySignal, 6);
    });
  });
});
