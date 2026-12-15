import { z } from "zod";
import {
  feedbackTypeSchema,
  MAX_PREFERRED_LANGUAGES,
  MAX_RECOMMENDATION_GENRE_IDS,
  mediaTypeSchema,
  supportedRegionSchema,
} from "@/lib/api/recommendations-contract";
import {
  DEFAULT_LIBRARY_PAGE_SIZE,
  MAX_LIBRARY_PAGE_SIZE,
} from "@/lib/supabase/queries";

export const MAX_LIBRARY_PAGE = 1000;

const positiveTmdbIdSchema = z.number().int().positive().max(2_147_483_647);

const boundedIsoDateSchema = z
  .string()
  .trim()
  .min(1)
  .max(64)
  .refine((val) => Number.isFinite(Date.parse(val)), {
    message: "Invalid timestamp; expected a valid ISO date string.",
  });

const positiveIntFromQuerySchema = z
  .string()
  .trim()
  .regex(/^\d+$/, "Expected a positive integer.")
  .transform((v) => Number(v))
  .refine((n) => Number.isSafeInteger(n) && n >= 1, {
    message: "Expected a positive integer >= 1.",
  });

export const libraryPaginationQuerySchema = z
  .object({
    page: positiveIntFromQuerySchema
      .refine((n) => n <= MAX_LIBRARY_PAGE, {
        message: `page must be <= ${MAX_LIBRARY_PAGE}.`,
      })
      .optional(),
    pageSize: positiveIntFromQuerySchema
      .refine((n) => n <= MAX_LIBRARY_PAGE_SIZE, {
        message: `pageSize must be <= ${MAX_LIBRARY_PAGE_SIZE}.`,
      })
      .optional(),
  })
  .strict();

export function parseLibraryPaginationParams(url: URL): {
  readonly page: number;
  readonly pageSize: number;
} {
  const rawEntries: Record<string, string> = {};
  url.searchParams.forEach((value, key) => {
    rawEntries[key] = value;
  });

  const parsed = libraryPaginationQuerySchema.parse(rawEntries);
  return {
    page: parsed.page ?? 1,
    pageSize: parsed.pageSize ?? DEFAULT_LIBRARY_PAGE_SIZE,
  };
}

export const mediaItemKeyBodySchema = z
  .object({
    tmdbId: positiveTmdbIdSchema,
    mediaType: mediaTypeSchema,
  })
  .strict();

export const mediaItemKeyQuerySchema = z
  .object({
    tmdbId: positiveIntFromQuerySchema.refine(
      (n) => n <= 2_147_483_647,
      "Invalid TMDB ID.",
    ),
    mediaType: mediaTypeSchema,
  })
  .strict();

// ------------------------------------------------------------------------------
// Profile Contracts
// ------------------------------------------------------------------------------

export const profilePatchRequestSchema = z
  .object({
    username: z.string().trim().min(1).max(80).nullable().optional(),
    preferredGenres: z
      .array(positiveTmdbIdSchema)
      .max(MAX_RECOMMENDATION_GENRE_IDS)
      .optional(),
    preferredLanguages: z
      .array(
        z
          .string()
          .trim()
          .min(2)
          .max(16)
          .refine((code) => code.toLowerCase() !== "all", {
            message: 'Preferred language cannot be "all".',
          }),
      )
      .max(MAX_PREFERRED_LANGUAGES)
      .optional(),
    region: supportedRegionSchema.optional(),
    onboardingCompleted: z.boolean().optional(),
  })
  .strict()
  .refine(
    (payload) =>
      payload.username !== undefined ||
      payload.preferredGenres !== undefined ||
      payload.preferredLanguages !== undefined ||
      payload.region !== undefined ||
      payload.onboardingCompleted !== undefined,
    {
      message: "PATCH body must include at least one updatable profile field.",
    },
  );

export type ProfilePatchRequest = z.infer<typeof profilePatchRequestSchema>;

export const userPreferencesResponseSchema = z
  .object({
    preferredGenres: z.array(positiveTmdbIdSchema),
    preferredLanguages: z.array(z.string()),
    region: supportedRegionSchema,
    onboardingCompleted: z.boolean(),
  })
  .strict();

export const libraryProfileResponseSchema = z
  .object({
    profileExists: z.boolean(),
    username: z.string().nullable(),
    preferences: userPreferencesResponseSchema,
  })
  .strict();

export type LibraryProfileResponse = z.infer<
  typeof libraryProfileResponseSchema
>;

// ------------------------------------------------------------------------------
// Seen History Contracts
// ------------------------------------------------------------------------------

export const seenUpsertRequestSchema = z
  .object({
    tmdbId: positiveTmdbIdSchema,
    mediaType: mediaTypeSchema,
    title: z.string().trim().min(1).max(300),
    posterPath: z.string().trim().min(1).max(300).nullable().optional(),
    genreIds: z
      .array(positiveTmdbIdSchema)
      .max(MAX_RECOMMENDATION_GENRE_IDS)
      .optional(),
    overview: z.string().max(2000).optional(),
    originalLanguage: z
      .string()
      .trim()
      .max(16)
      .transform((val) => val.toLowerCase())
      .optional(),
    voteAverage: z.number().finite().min(0).max(10).nullable().optional(),
    feedback: feedbackTypeSchema.optional(),
    watchedAt: boundedIsoDateSchema.optional(),
  })
  .strict();

export type SeenUpsertRequest = z.infer<typeof seenUpsertRequestSchema>;

export const seenEntryResponseSchema = z
  .object({
    tmdbId: positiveTmdbIdSchema,
    mediaType: mediaTypeSchema,
    title: z.string().min(1),
    posterPath: z.string().nullable(),
    genreIds: z.array(positiveTmdbIdSchema),
    overview: z.string(),
    originalLanguage: z.string(),
    voteAverage: z.number().finite().min(0).max(10),
    feedback: feedbackTypeSchema,
    watchedAt: z.string().min(1),
  })
  .strict();

export const libraryPaginationMetaSchema = z
  .object({
    page: z.number().int().min(1),
    pageSize: z.number().int().min(1).max(MAX_LIBRARY_PAGE_SIZE),
    totalItems: z.number().int().min(0),
    totalPages: z.number().int().min(0),
  })
  .strict();

export const seenListResponseSchema = z
  .object({
    items: z.array(seenEntryResponseSchema),
    pagination: libraryPaginationMetaSchema,
  })
  .strict();

export const seenMutationResponseSchema = z
  .object({
    item: seenEntryResponseSchema,
  })
  .strict();

// ------------------------------------------------------------------------------
// Watchlist Contracts
// ------------------------------------------------------------------------------

export const watchlistUpsertRequestSchema = z
  .object({
    tmdbId: positiveTmdbIdSchema,
    mediaType: mediaTypeSchema,
    title: z.string().trim().min(1).max(300),
    posterPath: z.string().trim().min(1).max(300).nullable().optional(),
    genreIds: z
      .array(positiveTmdbIdSchema)
      .max(MAX_RECOMMENDATION_GENRE_IDS)
      .optional(),
    addedAt: boundedIsoDateSchema.optional(),
  })
  .strict();

export type WatchlistUpsertRequest = z.infer<
  typeof watchlistUpsertRequestSchema
>;

export const watchlistEntryResponseSchema = z
  .object({
    tmdbId: positiveTmdbIdSchema,
    mediaType: mediaTypeSchema,
    title: z.string().min(1),
    posterPath: z.string().nullable(),
    genreIds: z.array(positiveTmdbIdSchema),
    addedAt: z.string().min(1),
  })
  .strict();

export const watchlistListResponseSchema = z
  .object({
    items: z.array(watchlistEntryResponseSchema),
    pagination: libraryPaginationMetaSchema,
  })
  .strict();

export const watchlistMutationResponseSchema = z
  .object({
    item: watchlistEntryResponseSchema,
  })
  .strict();

export const libraryDeleteResponseSchema = z
  .object({
    deleted: z.boolean(),
    tmdbId: positiveTmdbIdSchema,
    mediaType: mediaTypeSchema,
  })
  .strict();
