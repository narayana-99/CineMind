import { describe, expect, it } from "vitest";
import {
  type CollaborativeItemFactorStore,
  computeRegularizedOptimizedFoldIn,
  computeWeightedAverageFoldIn,
  scoreCandidateCollaborative,
} from "@/lib/ml/collaborative";
import type { UserInteractionSignal } from "@/lib/ml/interactions";
import type { SeenMediaEntry } from "@/types/media";

function makeStore(): CollaborativeItemFactorStore {
  // 4 items: 3 movies, 1 TV show; embeddingDim = 2, stride = 3 ([q0, q1, bias])
  const indexByCompositeKey = new Map<string, number>([
    ["movie:100", 0], // Sci-Fi positive direction [1.0, 0.0], bias 0.1
    ["movie:200", 1], // Sci-Fi positive direction [0.8, 0.2], bias 0.2
    ["movie:300", 2], // Opposite direction [-1.0, 0.0], bias -0.1
    ["movie:400", 3], // Candidate aligned with movie:100/200 [0.9, 0.1], bias 0.05
    ["movie:500", 4], // Candidate aligned with movie:300 [-0.9, -0.1], bias 0.05
    ["movie:600", 5], // Extra positive [0.7, 0.3], bias 0.1
    ["movie:700", 6], // Extra positive [0.85, 0.15], bias 0.1
    ["movie:800", 7], // Extra positive [0.95, 0.05], bias 0.1
  ]);

  const factors = new Float32Array([
    1.0, 0.0, 0.1,
    0.8, 0.2, 0.2,
    -1.0, 0.0, -0.1,
    0.9, 0.1, 0.05,
    -0.9, -0.1, 0.05,
    0.7, 0.3, 0.1,
    0.85, 0.15, 0.1,
    0.95, 0.05, 0.1,
  ]);

  return {
    versionTag: "bpr-test-v1",
    embeddingDim: 2,
    itemCount: 8,
    bprScoreMin: -2.0,
    bprScoreMax: 2.0,
    indexByCompositeKey,
    factors,
  };
}

function makeSeen(
  tmdbId: number,
  feedback: "like" | "neutral" | "dislike",
  mediaType: "movie" | "tv" = "movie",
  watchedAt = "2026-12-01T10:00:00Z",
): SeenMediaEntry {
  return {
    tmdbId,
    mediaType,
    title: `Title ${tmdbId}`,
    posterPath: null,
    genreIds: [878],
    overview: "Overview",
    originalLanguage: "en",
    voteAverage: 8.0,
    feedback,
    watchedAt,
  };
}

describe("Phase 3.3.3 Collaborative User Fold-In", () => {
  describe("Weighted-Average Item-Factor Fold-In", () => {
    it("computes exact deterministic weighted-average user vector and excludes neutral/watchlist signals", () => {
      const store = makeStore();
      const factorsSnapshot = new Float32Array(store.factors);

      const seen: SeenMediaEntry[] = [
        makeSeen(100, "like", "movie", "2026-12-01T10:00:00Z"),
        makeSeen(200, "like", "movie", "2026-12-02T10:00:00Z"),
        // Neutral mark_seen must NOT contribute to BPR positive fold-in
        makeSeen(300, "neutral", "movie", "2026-12-03T10:00:00Z"),
      ];

      const signals: UserInteractionSignal[] = [
        // watchlist_add must NOT be treated as BPR positive
        {
          tmdbId: 500,
          mediaType: "movie",
          eventType: "watchlist_add",
          timestamp: "2026-12-04T10:00:00Z",
        },
        {
          tmdbId: 500,
          mediaType: "movie",
          eventType: "click",
          timestamp: "2026-12-04T10:01:00Z",
        },
      ];

      const res1 = computeWeightedAverageFoldIn(store, seen, signals, {
        dampingLambda: 0.1,
      });
      const res2 = computeWeightedAverageFoldIn(
        store,
        [...seen].reverse(),
        [...signals].reverse(),
        { dampingLambda: 0.1 },
      );

      expect(res1.status).toBe("computed");
      expect(res1.fallbackToContentOnly).toBe(false);
      expect(res1.eligiblePositiveCount).toBe(2);
      expect(res1.excludedNeutralOrTelemetryCount).toBe(2);
      expect(res1.userVector).toEqual(res2.userVector);

      // Exact math: weight = 1.5 each -> denom = 3.0 + 0.1 = 3.1
      const expected0 = (1.5 * 1.0 + 1.5 * 0.8) / 3.1;
      const expected1 = (1.5 * 0.0 + 1.5 * 0.2) / 3.1;
      expect(res1.userVector?.[0]).toBeCloseTo(expected0, 6);
      expect(res1.userVector?.[1]).toBeCloseTo(expected1, 6);

      // Store factors remain completely immutable
      expect(store.factors).toEqual(factorsSnapshot);
    });

    it("falls back to content-only on empty history, neutral-only history, or unmapped items", () => {
      const store = makeStore();

      expect(computeWeightedAverageFoldIn(null, [])).toMatchObject({
        status: "artifact_unavailable",
        fallbackToContentOnly: true,
        userVector: null,
      });

      expect(computeWeightedAverageFoldIn(store, [])).toMatchObject({
        status: "insufficient_history",
        fallbackToContentOnly: true,
        userVector: null,
      });

      // Neutral mark_seen + watchlist_add do not count as BPR positives
      expect(
        computeWeightedAverageFoldIn(
          store,
          [makeSeen(100, "neutral"), makeSeen(200, "neutral")],
          [
            {
              tmdbId: 400,
              mediaType: "movie",
              eventType: "watchlist_add",
              timestamp: "2026-12-01T10:00:00Z",
            },
          ],
        ),
      ).toMatchObject({
        status: "insufficient_history",
        eligiblePositiveCount: 0,
        fallbackToContentOnly: true,
      });

      // TV show with same TMDB ID 100 is unmapped in movie-only store
      expect(
        computeWeightedAverageFoldIn(store, [
          makeSeen(100, "like", "tv"),
          makeSeen(200, "like", "tv"),
        ]),
      ).toMatchObject({
        status: "insufficient_history",
        eligiblePositiveCount: 0,
        fallbackToContentOnly: true,
      });
    });

    it("deduplicates repeated interactions chronologically", () => {
      const store = makeStore();
      const seen = [
        makeSeen(100, "like", "movie", "2026-12-01T10:00:00Z"),
        // Later dislike overrides earlier like on movie:100
        makeSeen(100, "dislike", "movie", "2026-12-02T10:00:00Z"),
        makeSeen(200, "like", "movie", "2026-12-03T10:00:00Z"),
      ];

      const res = computeWeightedAverageFoldIn(store, seen);
      expect(res.status).toBe("insufficient_history");
      expect(res.eligiblePositiveCount).toBe(1);
      expect(res.eligibleNegativeCount).toBe(1);
    });
  });

  describe("Regularized User-Vector Optimization Fold-In", () => {
    it("optimizes user vector deterministically from positive and negative signals", () => {
      const store = makeStore();
      const factorsSnapshot = new Float32Array(store.factors);

      const history: SeenMediaEntry[] = [
        makeSeen(100, "like", "movie", "2026-12-01T10:00:00Z"),
        makeSeen(200, "like", "movie", "2026-12-02T10:00:00Z"),
        makeSeen(600, "like", "movie", "2026-12-03T10:00:00Z"),
        makeSeen(700, "like", "movie", "2026-12-04T10:00:00Z"),
        makeSeen(800, "like", "movie", "2026-12-05T10:00:00Z"),
        makeSeen(300, "dislike", "movie", "2026-12-06T10:00:00Z"),
      ];

      const opt1 = computeRegularizedOptimizedFoldIn(store, history, [], {
        iterations: 20,
        learningRate: 0.1,
        regularizationL2: 0.05,
      });
      const opt2 = computeRegularizedOptimizedFoldIn(
        store,
        [...history].reverse(),
        [],
        {
          iterations: 20,
          learningRate: 0.1,
          regularizationL2: 0.05,
        },
      );

      expect(opt1.status).toBe("computed");
      expect(opt1.method).toBe("regularized_optimization");
      expect(opt1.eligiblePositiveCount).toBe(5);
      expect(opt1.eligibleNegativeCount).toBe(1);
      expect(opt1.userVector).toEqual(opt2.userVector);
      expect(store.factors).toEqual(factorsSnapshot);

      // Candidate 400 (positive cluster) must score clearly higher than Candidate 500 (negative cluster)
      const posScore = scoreCandidateCollaborative(
        store,
        opt1.userVector,
        "movie",
        400,
      );
      const negScore = scoreCandidateCollaborative(
        store,
        opt1.userVector,
        "movie",
        500,
      );
      expect(posScore.isEligible).toBe(true);
      expect(posScore.source).toBe("bpr_mf");
      expect(posScore.rawBprScore!).toBeGreaterThan(negScore.rawBprScore!);
      expect(posScore.normalizedScore!).toBeGreaterThan(
        negScore.normalizedScore!,
      );
    });

    it("never fabricates negative feedback when explicit dislikes are absent", () => {
      const store = makeStore();
      const onlyLikes: SeenMediaEntry[] = [
        makeSeen(100, "like"),
        makeSeen(200, "like"),
        makeSeen(600, "like"),
        makeSeen(700, "like"),
        makeSeen(800, "like"),
      ];

      const res = computeRegularizedOptimizedFoldIn(store, onlyLikes);
      expect(res.status).toBe("insufficient_history");
      expect(res.eligibleNegativeCount).toBe(0);
      expect(res.fallbackToContentOnly).toBe(true);
    });

    it("rejects non-finite store values and invalid optimizer hyperparameters", () => {
      const badStore = makeStore();
      badStore.factors[0] = Number.NaN;

      expect(
        computeWeightedAverageFoldIn(badStore, [
          makeSeen(100, "like"),
          makeSeen(200, "like"),
        ]),
      ).toMatchObject({
        status: "invalid_input",
        fallbackToContentOnly: true,
        userVector: null,
      });

      const goodStore = makeStore();
      expect(
        computeRegularizedOptimizedFoldIn(
          goodStore,
          [makeSeen(100, "like")],
          [],
          { learningRate: Number.NaN },
        ),
      ).toMatchObject({
        status: "invalid_input",
        userVector: null,
      });

      // Unmapped TV candidate returns unavailable_cold_start without fabricating score
      const tvScore = scoreCandidateCollaborative(goodStore, [0.5, 0.1], "tv", 100);
      expect(tvScore).toEqual({
        rawBprScore: null,
        normalizedScore: null,
        isEligible: false,
        source: "unavailable_cold_start",
      });
    });
  });
});
