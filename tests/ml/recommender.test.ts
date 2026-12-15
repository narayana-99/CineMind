import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { CollaborativeItemFactorStore } from "@/lib/ml/collaborative";
import {
  DEFAULT_RANKING_WEIGHTS,
  generateHybridRecommendations,
  RecommenderValidationError,
  retrieveStageACandidates,
} from "@/lib/ml/recommender";
import { recommendForUserServer } from "@/lib/ml/recommend-server";
import { buildUserContentProfile } from "@/lib/ml/scoring";
import { DEFAULT_TOKENIZER_CONFIG } from "@/lib/ml/tokenizer";
import {
  computeSmoothedIdf,
  type FrozenTfIdfVocabulary,
} from "@/lib/ml/vectorizer";
import type { DiscoveryFilters, MediaItem, SeenMediaEntry } from "@/types/media";

const mockDiscoverMedia = vi.fn();
const mockGetTrendingMovies = vi.fn();
const mockGetTrendingTv = vi.fn();
const mockGetTopRatedMovies = vi.fn();
const mockGetTopRatedTv = vi.fn();
const mockLoadActiveMlArtifactBundle = vi.fn();

vi.mock("@/lib/tmdb/catalog", () => ({
  discoverMedia: (...args: unknown[]) => mockDiscoverMedia(...args),
  getTrendingMovies: (...args: unknown[]) => mockGetTrendingMovies(...args),
  getTrendingTv: (...args: unknown[]) => mockGetTrendingTv(...args),
  getTopRatedMovies: (...args: unknown[]) => mockGetTopRatedMovies(...args),
  getTopRatedTv: (...args: unknown[]) => mockGetTopRatedTv(...args),
}));

vi.mock("@/lib/ml/artifacts", () => ({
  loadActiveMlArtifactBundle: (...args: unknown[]) =>
    mockLoadActiveMlArtifactBundle(...args),
}));

function makeVocab(): FrozenTfIdfVocabulary {
  const N = 100;
  return {
    versionTag: "vocab-v1",
    tokenizerConfig: DEFAULT_TOKENIZER_CONFIG,
    corpusSize: N,
    terms: {
      dream: { df: 4, idf: computeSmoothedIdf(N, 4) },
      heist: { df: 8, idf: computeSmoothedIdf(N, 8) },
      space: { df: 10, idf: computeSmoothedIdf(N, 10) },
      time: { df: 12, idf: computeSmoothedIdf(N, 12) },
      comedy: { df: 15, idf: computeSmoothedIdf(N, 15) },
    },
  };
}

function makeFactorStore(): CollaborativeItemFactorStore {
  return {
    versionTag: "bpr-v1",
    embeddingDim: 2,
    itemCount: 4,
    bprScoreMin: -2.0,
    bprScoreMax: 2.0,
    indexByCompositeKey: new Map<string, number>([
      ["movie:100", 0], // Liked Sci-Fi movie
      ["movie:101", 1], // Liked Sci-Fi movie
      ["movie:200", 2], // Candidate strong CF match
      ["movie:201", 3], // Candidate weak CF match
    ]),
    factors: new Float32Array([
      1.0, 0.0, 0.1,
      0.9, 0.1, 0.1,
      0.95, 0.05, 0.2,
      -0.9, -0.1, -0.1,
    ]),
  };
}

function makeMedia(overrides: Partial<MediaItem> = {}): MediaItem {
  return {
    tmdbId: 200,
    mediaType: "movie",
    title: "Candidate Movie",
    originalTitle: "Candidate Movie",
    overview: "Dream heist in space.",
    posterPath: "/p.jpg",
    backdropPath: null,
    releaseDate: "2024-01-01",
    releaseYear: 2024,
    genreIds: [878],
    originalLanguage: "en",
    voteAverage: 8.0,
    voteCount: 1500,
    popularity: 100,
    ...overrides,
  };
}

function makeSeen(
  tmdbId: number,
  feedback: "like" | "neutral" | "dislike" = "like",
  mediaType: "movie" | "tv" = "movie",
): SeenMediaEntry {
  return {
    tmdbId,
    mediaType,
    title: `Seen ${tmdbId}`,
    posterPath: null,
    genreIds: [878],
    overview: "Dream heist.",
    originalLanguage: "en",
    voteAverage: 8.2,
    feedback,
    watchedAt: "2026-12-01T10:00:00Z",
  };
}

describe("Phase 3.3.4 Two-Stage Hybrid Recommender Orchestrator", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  describe("Stage A — Candidate Retrieval", () => {
    it("deduplicates composite identities, excludes seen titles, keeps dismiss separate, and rejects invalid items", () => {
      const builtProfile = buildUserContentProfile({
        seenHistory: [
          makeSeen(100, "like", "movie"),
          makeSeen(101, "neutral", "movie"), // neutral mark_seen still excluded
        ],
        interactionSignals: [
          {
            tmdbId: 300,
            mediaType: "tv",
            eventType: "dismiss",
            timestamp: "2026-12-02T10:00:00Z",
          },
        ],
        vocabulary: null,
      });

      const rawCandidates: MediaItem[] = [
        makeMedia({ tmdbId: 100, mediaType: "movie", title: "Seen Liked" }),
        makeMedia({ tmdbId: 101, mediaType: "movie", title: "Seen Neutral" }),
        makeMedia({ tmdbId: 200, mediaType: "movie", title: "Valid Movie" }),
        makeMedia({ tmdbId: 200, mediaType: "movie", title: "Duplicate Movie" }),
        makeMedia({ tmdbId: 200, mediaType: "tv", title: "Same ID Different Type TV" }),
        makeMedia({ tmdbId: 300, mediaType: "tv", title: "Dismissed TV" }),
        makeMedia({ tmdbId: -1, title: "Invalid Negative ID" }),
        makeMedia({ tmdbId: 500, title: "   " }), // Invalid blank title
      ];

      const stageA = retrieveStageACandidates(rawCandidates, builtProfile);
      expect(stageA.excludedSeenCount).toBe(2);
      expect(stageA.duplicateCount).toBe(1);
      expect(stageA.invalidCandidateCount).toBe(2);
      expect(stageA.candidates.map((c) => `${c.mediaType}:${c.tmdbId}`)).toEqual(
        ["movie:200", "tv:200", "tv:300"],
      );

      // Optional excludeDismissed removes dismissed independently of seen exclusion
      const withoutDismissed = retrieveStageACandidates(
        rawCandidates,
        builtProfile,
        undefined,
        { excludeDismissed: true },
      );
      expect(withoutDismissed.excludedDismissedCount).toBe(1);
      expect(
        withoutDismissed.candidates.map((c) => `${c.mediaType}:${c.tmdbId}`),
      ).toEqual(["movie:200", "tv:200"]);
    });

    it("supports cross-media genre filtering and bounded deterministic retrieval", () => {
      const builtProfile = buildUserContentProfile({ vocabulary: null });
      const candidates = [
        makeMedia({ tmdbId: 1, mediaType: "movie", genreIds: [878] }),
        makeMedia({ tmdbId: 2, mediaType: "tv", genreIds: [10765] }),
        makeMedia({ tmdbId: 3, mediaType: "tv", genreIds: [35] }),
      ];

      const filtered = retrieveStageACandidates(
        candidates,
        builtProfile,
        { mediaType: "all", genreIds: [878], genreMode: "and" },
        { enforceGenreFilter: true, maxCandidates: 2 },
      );

      expect(filtered.candidates.map((c) => `${c.mediaType}:${c.tmdbId}`)).toEqual([
        "movie:1",
        "tv:2",
      ]);
    });
  });

  describe("Stage B — Hybrid Ranking, Fallback & Match Percentage", () => {
    it("ranks CF-eligible movies with hybrid_cf_cb and TV/unmapped movies with content_only_fallback", () => {
      const vocab = makeVocab();
      const store = makeFactorStore();
      const seen = [makeSeen(100, "like"), makeSeen(101, "like")];

      const candidates = [
        makeMedia({ tmdbId: 200, mediaType: "movie", title: "Mapped CF Good" }),
        makeMedia({ tmdbId: 201, mediaType: "movie", title: "Mapped CF Weak" }),
        makeMedia({ tmdbId: 999, mediaType: "movie", title: "Unmapped New Movie" }),
        makeMedia({
          tmdbId: 70523,
          mediaType: "tv",
          title: "Dark",
          genreIds: [10765],
        }),
      ];

      const result = generateHybridRecommendations({
        candidates,
        seenHistory: seen,
        vocabulary: vocab,
        itemFactorStore: store,
        artifactStatus: "loaded",
        artifactVersionTag: "bpr-v1",
        artifactTrained: true,
      });

      expect(result.collaborativeActive).toBe(true);
      expect(result.modelTrained).toBe(true);
      expect(result.modelVersionTag).toBe("bpr-v1");

      const cfGood = result.recommendations.find((r) => r.tmdbId === 200)!;
      const cfWeak = result.recommendations.find((r) => r.tmdbId === 201)!;
      const unmapped = result.recommendations.find((r) => r.tmdbId === 999)!;
      const tvShow = result.recommendations.find((r) => r.tmdbId === 70523)!;

      expect(cfGood.scores.scoringMode).toBe("hybrid_cf_cb");
      expect(cfGood.scores.collaborativeScore).not.toBeNull();
      expect(cfGood.scores.hybridScore).toBeGreaterThan(cfWeak.scores.hybridScore);
      expect(cfGood.explanation.summary).toContain("Trained collaborative taste alignment");

      expect(unmapped.scores.scoringMode).toBe("content_only_fallback");
      expect(unmapped.scores.collaborativeScore).toBeNull();
      expect(unmapped.explanation.breakdown.collaborativeContribution).toBeNull();

      expect(tvShow.scores.scoringMode).toBe("content_only_fallback");
      expect(tvShow.scores.collaborativeScore).toBeNull();
      expect(tvShow.explanation.summary).not.toMatch(/collaborative/i);

      // Match percentage bounded strictly inside 72-99 for personalized results
      for (const item of result.recommendations) {
        expect(item.scores.matchPercentage).toBeGreaterThanOrEqual(72);
        expect(item.scores.matchPercentage).toBeLessThanOrEqual(99);
        expect(item.explanation.summary).not.toMatch(/%/);
      }
    });

    it("falls back cleanly when artifacts are missing/rejected or TF-IDF vocabulary is null", () => {
      const seen = [makeSeen(100, "like"), makeSeen(101, "like")];
      const candidates = [makeMedia({ tmdbId: 200, genreIds: [878] })];

      const rejectedRes = generateHybridRecommendations({
        candidates,
        seenHistory: seen,
        vocabulary: null,
        itemFactorStore: makeFactorStore(), // even if passed, rejected status blocks use
        artifactStatus: "rejected",
        artifactTrained: false,
      });

      expect(rejectedRes.collaborativeActive).toBe(false);
      expect(rejectedRes.modelVersionTag).toBeNull();
      expect(rejectedRes.modelTrained).toBe(false);
      expect(rejectedRes.usedTextVocabulary).toBe(false);
      expect(rejectedRes.fallbackReasons).toContain("artifact_rejected");
      expect(rejectedRes.fallbackReasons).toContain("null_tfidf_vocabulary");
      expect(rejectedRes.recommendations[0]?.scores.collaborativeScore).toBeNull();
      expect(rejectedRes.recommendations[0]?.scores.scoringMode).toBe(
        "content_only_fallback",
      );
      expect(rejectedRes.recommendations[0]?.explanation.summary).toContain(
        "text model unavailable",
      );
    });

    it("never claims a model is trained when artifactTrained is false", () => {
      const result = generateHybridRecommendations({
        candidates: [makeMedia({ tmdbId: 200 })],
        seenHistory: [makeSeen(100, "like"), makeSeen(101, "like")],
        vocabulary: makeVocab(),
        itemFactorStore: makeFactorStore(),
        artifactStatus: "loaded",
        artifactVersionTag: "bpr-untrained-v1",
        artifactTrained: false,
      });

      expect(result.modelTrained).toBe(false);
      expect(result.recommendations[0]?.explanation.summary).not.toContain(
        "Trained collaborative",
      );
    });

    it("supports configurable ranking weights and deterministic tie-breaking", () => {
      const c1 = makeMedia({ tmdbId: 10, voteAverage: 9.0, popularity: 50, genreIds: [878] });
      const c2 = makeMedia({ tmdbId: 20, voteAverage: 6.0, popularity: 200, genreIds: [878] });

      const qualityHeavy = generateHybridRecommendations({
        candidates: [c2, c1],
        preferences: { preferredGenres: [878], preferredLanguages: ["en"], region: "IN", onboardingCompleted: true },
        vocabulary: null,
        itemFactorStore: null,
        artifactStatus: "unavailable",
        rankingWeights: {
          ...DEFAULT_RANKING_WEIGHTS,
          contentOnly: { content: 0.2, quality: 0.8 },
        },
      });
      expect(qualityHeavy.recommendations.map((r) => r.tmdbId)).toEqual([10, 20]);

      // Exact tie -> tmdbId ASC deterministic break
      const tieA = makeMedia({ tmdbId: 50, voteAverage: 8.0, popularity: 100 });
      const tieB = makeMedia({ tmdbId: 30, voteAverage: 8.0, popularity: 100 });
      const tieRes = generateHybridRecommendations({
        candidates: [tieA, tieB],
        vocabulary: null,
        itemFactorStore: null,
        artifactStatus: "unavailable",
      });
      expect(tieRes.recommendations.map((r) => r.tmdbId)).toEqual([30, 50]);
    });
  });

  describe("Cold-Start, Pagination & Server Wrapper", () => {
    it("handles no-history cold-start without fake personalized match percentages", () => {
      const coldRes = generateHybridRecommendations({
        candidates: [
          makeMedia({ tmdbId: 1, voteAverage: 6.5, popularity: 500 }),
          makeMedia({ tmdbId: 2, voteAverage: 9.1, popularity: 100 }),
        ],
        vocabulary: null,
        itemFactorStore: null,
        artifactStatus: "unavailable",
      });

      expect(coldRes.isColdStart).toBe(true);
      expect(coldRes.coldStartScenario).toBe("no_history_no_prefs");
      expect(coldRes.fallbackReasons).toContain("cold_start_no_preferences");
      expect(coldRes.recommendations[0]?.tmdbId).toBe(2); // Higher quality dominates popularity
      expect(coldRes.recommendations[0]?.scores.matchPercentage).toBe(0);
      expect(coldRes.recommendations[0]?.explanation.breakdown.primaryDriver).toBe(
        "cold_start_quality",
      );
    });

    it("paginates deterministically without duplicates and validates page/pageSize", () => {
      const candidates = Array.from({ length: 5 }, (_, idx) =>
        makeMedia({
          tmdbId: idx + 1,
          voteAverage: 9 - idx * 0.5,
        }),
      );

      const p1 = generateHybridRecommendations({
        candidates,
        preferences: { preferredGenres: [878], preferredLanguages: ["en"], region: "IN", onboardingCompleted: true },
        vocabulary: null,
        itemFactorStore: null,
        artifactStatus: "unavailable",
        page: 1,
        pageSize: 2,
      });

      const p2 = generateHybridRecommendations({
        candidates,
        preferences: { preferredGenres: [878], preferredLanguages: ["en"], region: "IN", onboardingCompleted: true },
        vocabulary: null,
        itemFactorStore: null,
        artifactStatus: "unavailable",
        page: 2,
        pageSize: 2,
      });

      expect(p1.pagination).toEqual({
        page: 1,
        pageSize: 2,
        totalItems: 5,
        totalPages: 3,
      });
      expect(p1.spotlight?.tmdbId).toBe(1);
      expect(p1.recommendations.map((r) => r.tmdbId)).toEqual([1, 2]);
      expect(p2.recommendations.map((r) => r.tmdbId)).toEqual([3, 4]);

      expect(() =>
        generateHybridRecommendations({
          candidates,
          vocabulary: null,
          itemFactorStore: null,
          artifactStatus: "unavailable",
          page: 0,
        }),
      ).toThrow(RecommenderValidationError);

      expect(() =>
        generateHybridRecommendations({
          candidates,
          vocabulary: null,
          itemFactorStore: null,
          artifactStatus: "unavailable",
          pageSize: 101,
        }),
      ).toThrow(RecommenderValidationError);
    });

    it("orchestrates server-side TMDB retrieval + artifact fallback cleanly", async () => {
      const filters: DiscoveryFilters = {
        mediaType: "all",
        genreIds: [878],
        genreMode: "and",
        language: "all",
        yearFrom: null,
        yearTo: null,
        minRating: null,
        providerId: null,
        region: "IN",
      };

      mockDiscoverMedia.mockResolvedValue({
        page: 1,
        totalPages: 1,
        totalResults: 1,
        results: [makeMedia({ tmdbId: 200 })],
      });
      mockGetTrendingMovies.mockResolvedValue({
        page: 1,
        totalPages: 1,
        totalResults: 1,
        results: [makeMedia({ tmdbId: 201 })],
      });
      mockGetTrendingTv.mockResolvedValue({
        page: 1,
        totalPages: 1,
        totalResults: 1,
        results: [makeMedia({ tmdbId: 70523, mediaType: "tv", genreIds: [10765] })],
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
      mockLoadActiveMlArtifactBundle.mockResolvedValue({
        status: "unavailable",
        reasonCode: "ARTIFACTS_DIR_NOT_CONFIGURED",
        message: "Not configured",
      });

      const res = await recommendForUserServer({
        filters,
        seenHistory: [makeSeen(100, "like")],
      });

      expect(res.artifactStatus).toBe("unavailable");
      expect(res.collaborativeActive).toBe(false);
      expect(res.recommendations.map((r) => `${r.mediaType}:${r.tmdbId}`)).toContain(
        "tv:70523",
      );
    });
  });
});
