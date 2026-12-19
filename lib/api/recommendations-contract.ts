import { z } from "zod";
import type { HybridRecommendationResult } from "@/lib/ml/recommender";
import type { SupportedRegion } from "@/types/media";

export const MAX_RECOMMENDATION_GENRE_IDS = 30;
export const MAX_PREFERRED_LANGUAGES = 15;
export const MAX_GUEST_SEEN_HISTORY = 250;
export const MAX_GUEST_WATCHLIST = 250;
export const MAX_GUEST_INTERACTION_SIGNALS = 250;
export const MAX_RECOMMENDATION_PAGE = 10;
export const MAX_RECOMMENDATION_PAGE_SIZE = 40;

const VERSION_TAG_PATTERN = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;

export const mediaTypeSchema = z.enum(["movie", "tv"]);
export const discoveryMediaFilterSchema = z.enum(["all", "movie", "tv"]);
export const genreMatchModeSchema = z.enum(["and", "or"]);
export const supportedRegionSchema = z.enum([
  "IN",
  "US",
  "GB",
  "CA",
  "AU",
  "JP",
  "KR",
]);
export const supportedLanguageCodeSchema = z.enum([
  "all",
  "en",
  "hi",
  "te",
  "ta",
  "ml",
  "kn",
  "bn",
  "ko",
  "ja",
  "es",
  "fr",
  "de",
]);
export const feedbackTypeSchema = z.enum(["like", "neutral", "dislike"]);
export const interactionEventTypeSchema = z.enum([
  "impression",
  "click",
  "trailer_play",
  "mark_seen",
  "like",
  "dislike",
  "watchlist_add",
  "watchlist_remove",
  "dismiss",
]);
export const discoverySourceSchema = z.enum(["hybrid", "discover_strict"]);
export const hybridScoringModeSchema = z.enum([
  "hybrid_cf_cb",
  "content_only_fallback",
  "cold_start_bayesian",
]);

const positiveTmdbIdSchema = z.number().int().positive().max(2_147_483_647);

const boundedDateStringSchema = z
  .string()
  .trim()
  .min(1)
  .max(64)
  .refine((val) => Number.isFinite(Date.parse(val)), {
    message: "Invalid date string; expected a valid ISO date.",
  });

const boundedTitleSchema = z.string().trim().min(1).max(300);
const boundedOverviewSchema = z.string().max(2000);
const boundedLanguageCodeSchema = z.string().trim().max(16);
const nullablePosterPathSchema = z.string().trim().max(300).nullable();

export const recommendationSortBySchema = z.enum([
  "hybrid",
  "popularity",
  "rating",
  "newest",
]);

export const originCountrySchema = z
  .string()
  .trim()
  .transform((value) => value.toUpperCase())
  .refine((value) => /^[A-Z]{2}$/.test(value), {
    message: "originCountry must be a 2-letter ISO 3166-1 country code.",
  });

export const discoveryFiltersRequestSchema = z
  .object({
    mediaType: discoveryMediaFilterSchema,
    genreIds: z
      .array(positiveTmdbIdSchema)
      .max(MAX_RECOMMENDATION_GENRE_IDS),
    genreMode: genreMatchModeSchema,
    language: supportedLanguageCodeSchema,
    yearFrom: z.number().int().min(1880).max(2100).nullable(),
    yearTo: z.number().int().min(1880).max(2100).nullable(),
    minRating: z.number().finite().min(0).max(10).nullable(),
    providerId: positiveTmdbIdSchema.nullable(),
    region: supportedRegionSchema,
    originCountry: originCountrySchema.nullable().optional(),
  })
  .strict()
  .refine(
    (f) => f.yearFrom === null || f.yearTo === null || f.yearFrom <= f.yearTo,
    {
      message: "yearFrom must be less than or equal to yearTo.",
      path: ["yearFrom"],
    },
  );

export const guestPreferencesSchema = z
  .object({
    preferredGenres: z
      .array(positiveTmdbIdSchema)
      .max(MAX_RECOMMENDATION_GENRE_IDS)
      .optional(),
    preferredLanguages: z
      .array(z.string().trim().min(2).max(16))
      .max(MAX_PREFERRED_LANGUAGES)
      .optional(),
    region: supportedRegionSchema.optional(),
    onboardingCompleted: z.boolean().optional(),
  })
  .strict();

export const guestSeenEntrySchema = z
  .object({
    tmdbId: positiveTmdbIdSchema,
    mediaType: mediaTypeSchema,
    title: boundedTitleSchema,
    posterPath: nullablePosterPathSchema,
    genreIds: z
      .array(positiveTmdbIdSchema)
      .max(MAX_RECOMMENDATION_GENRE_IDS),
    overview: boundedOverviewSchema,
    originalLanguage: boundedLanguageCodeSchema,
    voteAverage: z.number().finite().min(0).max(10),
    feedback: feedbackTypeSchema,
    watchedAt: boundedDateStringSchema,
  })
  .strict();

export const guestWatchlistEntrySchema = z
  .object({
    tmdbId: positiveTmdbIdSchema,
    mediaType: mediaTypeSchema,
    title: boundedTitleSchema,
    posterPath: nullablePosterPathSchema,
    genreIds: z
      .array(positiveTmdbIdSchema)
      .max(MAX_RECOMMENDATION_GENRE_IDS),
    addedAt: boundedDateStringSchema,
  })
  .strict();

export const guestVectorizableItemSchema = z
  .object({
    tmdbId: positiveTmdbIdSchema,
    mediaType: mediaTypeSchema,
    title: boundedTitleSchema.optional(),
    overview: boundedOverviewSchema.optional(),
    genreIds: z
      .array(positiveTmdbIdSchema)
      .max(MAX_RECOMMENDATION_GENRE_IDS),
    originalLanguage: boundedLanguageCodeSchema.optional(),
  })
  .strict();

export const guestInteractionSignalSchema = z
  .object({
    tmdbId: positiveTmdbIdSchema,
    mediaType: mediaTypeSchema,
    eventType: interactionEventTypeSchema,
    timestamp: boundedDateStringSchema,
    item: guestVectorizableItemSchema.optional(),
  })
  .strict();

export const guestContextSchema = z
  .object({
    preferences: guestPreferencesSchema.optional(),
    seenHistory: z
      .array(guestSeenEntrySchema)
      .max(MAX_GUEST_SEEN_HISTORY)
      .optional(),
    watchlist: z
      .array(guestWatchlistEntrySchema)
      .max(MAX_GUEST_WATCHLIST)
      .optional(),
    interactionSignals: z
      .array(guestInteractionSignalSchema)
      .max(MAX_GUEST_INTERACTION_SIGNALS)
      .optional(),
  })
  .strict();

export const recommendationApiRequestSchema = z
  .object({
    filters: discoveryFiltersRequestSchema,
    page: z.number().int().min(1).max(MAX_RECOMMENDATION_PAGE).default(1),
    pageSize: z
      .number()
      .int()
      .min(1)
      .max(MAX_RECOMMENDATION_PAGE_SIZE)
      .default(20),
    discoverySource: discoverySourceSchema.default("hybrid"),
    sortBy: recommendationSortBySchema.optional(),
    enableCollaborative: z.boolean().default(true),
    guestContext: guestContextSchema.optional(),
  })
  .strict();

export type RecommendationApiRequest = z.infer<
  typeof recommendationApiRequestSchema
>;

// ------------------------------------------------------------------------------
// Public Recommendation API Response Schema (Forbids Internal Secrets/Paths)
// ------------------------------------------------------------------------------

const contentSimilarityBreakdownSchema = z
  .object({
    genreSimilarity: z.number().finite().min(-1).max(1),
    tfidfSimilarity: z.number().finite().min(-1).max(1),
    languageMatch: z.number().finite().min(-1).max(1),
    combinedContentSimilarity: z.number().finite().min(-1).max(1),
  })
  .strict();

const collaborativeFilteringScoreSchema = z
  .object({
    rawBprScore: z.number().finite().nullable(),
    normalizedScore: z.number().finite().min(0).max(1).nullable(),
    isEligible: z.boolean(),
    source: z.enum(["bpr_mf", "unavailable_cold_start"]),
  })
  .strict();

const mlComponentScoresSchema = z
  .object({
    contentSimilarityScore: z.number().finite().min(-1).max(1),
    contentBreakdown: contentSimilarityBreakdownSchema.optional(),
    collaborativeScore: z.number().finite().min(0).max(1).nullable(),
    collaborativeDetails: collaborativeFilteringScoreSchema.optional(),
    qualityScore: z.number().finite().min(0).max(1),
    popularityScore: z.number().finite().min(0).max(1),
    bayesianQualityScore: z.number().finite().min(0).max(1).optional(),
    hybridScore: z.number().finite().min(0),
    scoringMode: hybridScoringModeSchema,
    matchPercentage: z
      .number()
      .int()
      .refine((v) => v === 0 || (v >= 72 && v <= 99), {
        message: "matchPercentage must be 0 (cold-start) or in [72, 99].",
      }),
  })
  .strict();

const recommendationReasonSchema = z
  .object({
    summary: z.string().trim().min(1).max(400),
    breakdown: z
      .object({
        topGenreIds: z.array(positiveTmdbIdSchema).max(5),
        topGenreNames: z.array(z.string().max(100)).max(5),
        topSemanticTerms: z.array(z.string().max(64)).max(10),
        topSeenMatchTitle: z.string().max(300).nullable(),
        topSeenContribution: z.number().finite().min(0),
        collaborativeContribution: z.number().finite().nullable(),
        primaryDriver: z.enum([
          "collaborative_bpr",
          "history_and_genre",
          "explicit_preferences",
          "semantic_overlap",
          "cold_start_quality",
        ]),
      })
      .strict(),
  })
  .strict();

export const recommendedMediaItemResponseSchema = z
  .object({
    tmdbId: positiveTmdbIdSchema,
    mediaType: mediaTypeSchema,
    title: z.string().min(1).max(500),
    originalTitle: z.string().max(500),
    overview: z.string().max(5000),
    posterPath: z.string().max(300).nullable(),
    backdropPath: z.string().max(300).nullable(),
    releaseDate: z.string().max(32).nullable(),
    releaseYear: z.number().int().min(1800).max(2200).nullable(),
    genreIds: z.array(z.number().int().positive()),
    originalLanguage: z.string().max(32),
    voteAverage: z.number().finite().min(0).max(10),
    voteCount: z.number().int().min(0),
    popularity: z.number().finite().min(0),
    scores: mlComponentScoresSchema,
    explanation: recommendationReasonSchema,
  })
  .strict();

export const recommendationApiResponseSchema = z
  .object({
    spotlight: recommendedMediaItemResponseSchema.nullable(),
    recommendations: z.array(recommendedMediaItemResponseSchema),
    pagination: z
      .object({
        page: z.number().int().min(1),
        pageSize: z.number().int().min(1).max(MAX_RECOMMENDATION_PAGE_SIZE),
        totalItems: z.number().int().min(0),
        totalPages: z.number().int().min(0),
      })
      .strict(),
    totalCandidatesEvaluated: z.number().int().min(0),
    excludedSeenCount: z.number().int().min(0),
    isColdStart: z.boolean(),
    coldStartScenario: z.enum([
      "no_history_no_prefs",
      "onboarding_only",
      "sparse_preferences",
      "established_preferences",
    ]),
    collaborativeActive: z.boolean(),
    usedTextVocabulary: z.boolean(),
    modelVersionTag: z
      .string()
      .regex(VERSION_TAG_PATTERN)
      .nullable(),
    modelTrained: z.boolean(),
    artifactStatus: z.enum(["loaded", "unavailable", "rejected"]),
    viewerMode: z.enum(["authenticated", "guest"]),
  })
  .strict();

export type RecommendationApiResponse = z.infer<
  typeof recommendationApiResponseSchema
>;

export type RecommendationViewerMode = "authenticated" | "guest";

/**
 * Projects an internal `HybridRecommendationResult` onto the strict public API
 * response contract, withholding internal diagnostics (paths, rejection codes,
 * fallback internals) while validating the outgoing payload structure.
 */
export function toPublicRecommendationApiResponse(
  result: HybridRecommendationResult,
  viewerMode: RecommendationViewerMode,
): RecommendationApiResponse {
  return recommendationApiResponseSchema.parse({
    spotlight: result.spotlight,
    recommendations: [...result.recommendations],
    pagination: result.pagination,
    totalCandidatesEvaluated: result.totalCandidatesEvaluated,
    excludedSeenCount: result.excludedSeenCount,
    isColdStart: result.isColdStart,
    coldStartScenario: result.coldStartScenario,
    collaborativeActive: result.collaborativeActive,
    usedTextVocabulary: result.usedTextVocabulary,
    modelVersionTag:
      result.artifactStatus === "loaded" ? result.modelVersionTag : null,
    modelTrained: result.modelTrained,
    artifactStatus: result.artifactStatus,
    viewerMode,
  });
}

export type ValidatedSupportedRegion = SupportedRegion;
