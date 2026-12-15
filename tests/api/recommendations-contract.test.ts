import { describe, expect, it } from "vitest";
import {
  MAX_GUEST_INTERACTION_SIGNALS,
  MAX_GUEST_SEEN_HISTORY,
  MAX_GUEST_WATCHLIST,
  MAX_RECOMMENDATION_GENRE_IDS,
  recommendationApiRequestSchema,
  recommendationApiResponseSchema,
  toPublicRecommendationApiResponse,
} from "@/lib/api/recommendations-contract";
import type { HybridRecommendationResult } from "@/lib/ml/recommender";

function makeValidFilters() {
  return {
    mediaType: "all" as const,
    genreIds: [878, 35],
    genreMode: "or" as const,
    language: "all" as const,
    yearFrom: 2010,
    yearTo: 2025,
    minRating: 7.0,
    providerId: 8,
    region: "IN" as const,
  };
}

function makeValidRecommendedItem() {
  return {
    tmdbId: 862,
    mediaType: "movie" as const,
    title: "Toy Story",
    originalTitle: "Toy Story",
    overview: "Woody and Buzz adventure.",
    posterPath: "/uXDfjJbdP4ijW5hWSBrPrlKpxab.jpg",
    backdropPath: null,
    releaseDate: "1995-11-22",
    releaseYear: 1995,
    genreIds: [16, 35, 10751],
    originalLanguage: "en",
    voteAverage: 8.0,
    voteCount: 20000,
    popularity: 26.8,
    scores: {
      contentSimilarityScore: 0.72,
      collaborativeScore: 0.81,
      qualityScore: 0.8,
      popularityScore: 0.9,
      hybridScore: 0.76,
      scoringMode: "hybrid_cf_cb" as const,
      matchPercentage: 92,
    },
    explanation: {
      summary: "Matches Animation & Comedy • Trained collaborative taste alignment",
      breakdown: {
        topGenreIds: [16, 35],
        topGenreNames: ["Animation", "Comedy"],
        topSemanticTerms: ["woody", "buzz"],
        topSeenMatchTitle: "Monsters, Inc.",
        topSeenContribution: 0.45,
        collaborativeContribution: 0.28,
        primaryDriver: "history_and_genre" as const,
      },
    },
  };
}

describe("Task 11.3: Recommendation API Zod Request & Response Schemas", () => {
  it("accepts a valid request without guestContext and applies expected defaults", () => {
    const parsed = recommendationApiRequestSchema.safeParse({
      filters: makeValidFilters(),
    });
    expect(parsed.success).toBe(true);
    if (parsed.success) {
      expect(parsed.data.page).toBe(1);
      expect(parsed.data.pageSize).toBe(20);
      expect(parsed.data.discoverySource).toBe("hybrid");
      expect(parsed.data.enableCollaborative).toBe(true);
      expect(parsed.data.guestContext).toBeUndefined();
    }
  });

  it("accepts a full valid guest request with bounded history, watchlist, and interaction signals", () => {
    const parsed = recommendationApiRequestSchema.safeParse({
      filters: makeValidFilters(),
      page: 2,
      pageSize: 15,
      discoverySource: "discover_strict",
      enableCollaborative: false,
      guestContext: {
        preferences: {
          preferredGenres: [28, 878],
          preferredLanguages: ["en", "hi"],
          region: "IN",
          onboardingCompleted: true,
        },
        seenHistory: [
          {
            tmdbId: 27205,
            mediaType: "movie",
            title: "Inception",
            posterPath: null,
            genreIds: [28, 878],
            overview: "A thief enters shared dreams.",
            originalLanguage: "en",
            voteAverage: 8.8,
            feedback: "like",
            watchedAt: "2026-12-10T10:00:00Z",
          },
        ],
        watchlist: [
          {
            tmdbId: 70523,
            mediaType: "tv",
            title: "Dark Matter",
            posterPath: "/dm.jpg",
            genreIds: [10765],
            addedAt: "2026-12-11T12:00:00Z",
          },
        ],
        interactionSignals: [
          {
            tmdbId: 999,
            mediaType: "movie",
            eventType: "dismiss",
            timestamp: "2026-12-12T08:00:00+05:30",
          },
        ],
      },
    });
    expect(parsed.success).toBe(true);
  });

  it("rejects invalid media types, TMDB IDs, counts, page bounds, year range, ratings, interaction types, unknown keys, and string lengths", () => {
    // Unknown top-level / spoofed identity key rejected
    expect(
      recommendationApiRequestSchema.safeParse({
        filters: makeValidFilters(),
        userId: "spoofed-admin-id",
      }).success,
    ).toBe(false);

    // Unknown key inside filters rejected
    expect(
      recommendationApiRequestSchema.safeParse({
        filters: { ...makeValidFilters(), secretFlag: true },
      }).success,
    ).toBe(false);

    // Invalid mediaType
    expect(
      recommendationApiRequestSchema.safeParse({
        filters: { ...makeValidFilters(), mediaType: "anime" },
      }).success,
    ).toBe(false);

    // Invalid TMDB ID in providerId / genreIds / seenHistory
    expect(
      recommendationApiRequestSchema.safeParse({
        filters: { ...makeValidFilters(), providerId: 0 },
      }).success,
    ).toBe(false);
    expect(
      recommendationApiRequestSchema.safeParse({
        filters: makeValidFilters(),
        guestContext: {
          seenHistory: [
            {
              tmdbId: -42,
              mediaType: "movie",
              title: "Bad ID",
              posterPath: null,
              genreIds: [],
              overview: "",
              originalLanguage: "en",
              voteAverage: 7,
              feedback: "like",
              watchedAt: "2026-12-10T10:00:00Z",
            },
          ],
        },
      }).success,
    ).toBe(false);

    // > 30 genreIds
    expect(
      recommendationApiRequestSchema.safeParse({
        filters: {
          ...makeValidFilters(),
          genreIds: Array.from(
            { length: MAX_RECOMMENDATION_GENRE_IDS + 1 },
            (_, i) => i + 1,
          ),
        },
      }).success,
    ).toBe(false);

    // > 250 guestHistory entries
    const validSeenEntry = {
      tmdbId: 100,
      mediaType: "movie",
      title: "Sample",
      posterPath: null,
      genreIds: [28],
      overview: "",
      originalLanguage: "en",
      voteAverage: 7.5,
      feedback: "neutral",
      watchedAt: "2026-12-10T10:00:00Z",
    };
    expect(
      recommendationApiRequestSchema.safeParse({
        filters: makeValidFilters(),
        guestContext: {
          seenHistory: Array.from(
            { length: MAX_GUEST_SEEN_HISTORY + 1 },
            () => validSeenEntry,
          ),
        },
      }).success,
    ).toBe(false);

    // > 250 watchlist / interactionSignals entries
    expect(
      recommendationApiRequestSchema.safeParse({
        filters: makeValidFilters(),
        guestContext: {
          watchlist: Array.from({ length: MAX_GUEST_WATCHLIST + 1 }, (_, i) => ({
            tmdbId: i + 1,
            mediaType: "movie",
            title: "W",
            posterPath: null,
            genreIds: [],
            addedAt: "2026-12-10T10:00:00Z",
          })),
        },
      }).success,
    ).toBe(false);

    expect(
      recommendationApiRequestSchema.safeParse({
        filters: makeValidFilters(),
        guestContext: {
          interactionSignals: Array.from(
            { length: MAX_GUEST_INTERACTION_SIGNALS + 1 },
            (_, i) => ({
              tmdbId: i + 1,
              mediaType: "movie",
              eventType: "click",
              timestamp: "2026-12-10T10:00:00Z",
            }),
          ),
        },
      }).success,
    ).toBe(false);

    // Invalid page & pageSize bounds (page: 1..10, pageSize: 1..40)
    expect(
      recommendationApiRequestSchema.safeParse({
        filters: makeValidFilters(),
        page: 0,
      }).success,
    ).toBe(false);
    expect(
      recommendationApiRequestSchema.safeParse({
        filters: makeValidFilters(),
        page: 11,
      }).success,
    ).toBe(false);
    expect(
      recommendationApiRequestSchema.safeParse({
        filters: makeValidFilters(),
        pageSize: 41,
      }).success,
    ).toBe(false);

    // Invalid year range & rating
    expect(
      recommendationApiRequestSchema.safeParse({
        filters: { ...makeValidFilters(), yearFrom: 2025, yearTo: 2020 },
      }).success,
    ).toBe(false);
    expect(
      recommendationApiRequestSchema.safeParse({
        filters: { ...makeValidFilters(), minRating: 10.5 },
      }).success,
    ).toBe(false);

    // Invalid interaction type & malformed date & oversized strings
    expect(
      recommendationApiRequestSchema.safeParse({
        filters: makeValidFilters(),
        guestContext: {
          interactionSignals: [
            {
              tmdbId: 10,
              mediaType: "movie",
              eventType: "share_to_social",
              timestamp: "2026-12-10T10:00:00Z",
            },
          ],
        },
      }).success,
    ).toBe(false);

    expect(
      recommendationApiRequestSchema.safeParse({
        filters: makeValidFilters(),
        guestContext: {
          seenHistory: [
            { ...validSeenEntry, watchedAt: "invalid-date" },
          ],
        },
      }).success,
    ).toBe(false);

    expect(
      recommendationApiRequestSchema.safeParse({
        filters: makeValidFilters(),
        guestContext: {
          seenHistory: [
            { ...validSeenEntry, title: "x".repeat(301) },
          ],
        },
      }).success,
    ).toBe(false);

    expect(
      recommendationApiRequestSchema.safeParse({
        filters: makeValidFilters(),
        guestContext: {
          seenHistory: [
            { ...validSeenEntry, overview: "o".repeat(2001) },
          ],
        },
      }).success,
    ).toBe(false);
  });

  it("projects valid recommendation results cleanly and rejects invalid or leaky response payloads", () => {
    const internalResult: HybridRecommendationResult = {
      spotlight: makeValidRecommendedItem(),
      recommendations: [makeValidRecommendedItem()],
      totalCandidatesEvaluated: 1,
      excludedSeenCount: 2,
      isColdStart: false,
      collaborativeActive: true,
      modelVersionTag: "bpr-ml25m-v1.1.0",
      pagination: {
        page: 1,
        pageSize: 20,
        totalItems: 1,
        totalPages: 1,
      },
      coldStartScenario: "established_preferences",
      artifactStatus: "loaded",
      modelTrained: true,
      usedTextVocabulary: true,
      fallbackReasons: ["none"],
      excludedDismissedCount: 0,
      invalidCandidateCount: 0,
      rankingWeightsVersion: "cinemind-rank-v1",
    };

    const publicPayload = toPublicRecommendationApiResponse(
      internalResult,
      "guest",
    );
    expect(publicPayload.viewerMode).toBe("guest");
    expect(publicPayload.modelVersionTag).toBe("bpr-ml25m-v1.1.0");
    expect("fallbackReasons" in publicPayload).toBe(false);
    expect("rankingWeightsVersion" in publicPayload).toBe(false);

    // Reject leaky private fields on strict response contract
    expect(
      recommendationApiResponseSchema.safeParse({
        ...publicPayload,
        artifactPath: "D:\\CineMind\\ml\\data\\artifacts\\bpr-ml25m-v1.1.0",
      }).success,
    ).toBe(false);

    // Reject out-of-range matchPercentage (only 0 or 72..99 allowed)
    expect(
      recommendationApiResponseSchema.safeParse({
        ...publicPayload,
        recommendations: [
          {
            ...makeValidRecommendedItem(),
            scores: {
              ...makeValidRecommendedItem().scores,
              matchPercentage: 55,
            },
          },
        ],
      }).success,
    ).toBe(false);
  });
});
