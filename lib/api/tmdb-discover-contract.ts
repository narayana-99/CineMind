import { z } from "zod";
import {
  discoveryFiltersRequestSchema,
  discoveryMediaFilterSchema,
  genreMatchModeSchema,
  MAX_RECOMMENDATION_GENRE_IDS,
  mediaTypeSchema,
  originCountrySchema,
  supportedLanguageCodeSchema,
} from "@/lib/api/recommendations-contract";
import {
  parseStrictUrlQueryParams,
  TMDB_MAX_INT32_ID,
  tmdbPositiveIntFromQuerySchema,
  tmdbPositiveIntIdSchema,
  tmdbRegionSchema,
} from "@/lib/api/tmdb-query-utils";
import type { DiscoveryFilters } from "@/types/media";

export const MAX_TMDB_DISCOVER_PAGE = 500;
export const MIN_DISCOVER_YEAR = 1880;
export const MAX_DISCOVER_YEAR = 2100;

const commaSeparatedGenreIdsSchema = z
  .string()
  .trim()
  .min(1, "genreIds cannot be empty when provided.")
  .transform((raw, ctx) => {
    const tokens = raw.split(",").map((token) => token.trim());
    const ids: number[] = [];
    const seen = new Set<number>();

    for (const token of tokens) {
      if (!/^\d+$/.test(token)) {
        ctx.addIssue({
          code: "custom",
          message: `Invalid genre ID "${token}"; expected comma-separated positive integers.`,
        });
        return z.NEVER;
      }

      const parsed = Number(token);
      if (
        !Number.isSafeInteger(parsed) ||
        parsed < 1 ||
        parsed > TMDB_MAX_INT32_ID
      ) {
        ctx.addIssue({
          code: "custom",
          message: `Genre ID "${token}" must be a positive TMDB integer identifier.`,
        });
        return z.NEVER;
      }

      if (!seen.has(parsed)) {
        seen.add(parsed);
        ids.push(parsed);
      }
    }

    if (ids.length > MAX_RECOMMENDATION_GENRE_IDS) {
      ctx.addIssue({
        code: "custom",
        message: `At most ${MAX_RECOMMENDATION_GENRE_IDS} unique genreIds are allowed.`,
      });
      return z.NEVER;
    }

    return ids;
  });

const yearFromQuerySchema = z
  .string()
  .trim()
  .regex(/^\d{4}$/, "Expected a 4-digit year.")
  .transform((value) => Number(value))
  .refine(
    (year) =>
      Number.isSafeInteger(year) &&
      year >= MIN_DISCOVER_YEAR &&
      year <= MAX_DISCOVER_YEAR,
    {
      message: `Year must be between ${MIN_DISCOVER_YEAR} and ${MAX_DISCOVER_YEAR}.`,
    },
  );

const ratingFromQuerySchema = z
  .string()
  .trim()
  .regex(/^\d+(?:\.\d+)?$/, "minRating must be a non-negative number.")
  .transform((value) => Number(value))
  .refine((rating) => Number.isFinite(rating) && rating >= 0 && rating <= 10, {
    message: "minRating must be between 0 and 10.",
  });

export const tmdbDiscoverSortBySchema = z.enum([
  "popularity.desc",
  "vote_average.desc",
  "release_date.desc",
  "vote_count.desc",
]);

export const tmdbDiscoverQuerySchema = z
  .object({
    mediaType: discoveryMediaFilterSchema.optional().default("all"),
    genreIds: commaSeparatedGenreIdsSchema.optional(),
    genreMode: genreMatchModeSchema.optional().default("or"),
    language: supportedLanguageCodeSchema.optional().default("all"),
    originCountry: originCountrySchema.optional(),
    sortBy: tmdbDiscoverSortBySchema.optional().default("popularity.desc"),
    yearFrom: yearFromQuerySchema.optional(),
    yearTo: yearFromQuerySchema.optional(),
    minRating: ratingFromQuerySchema.optional(),
    providerId: tmdbPositiveIntFromQuerySchema.optional(),
    region: tmdbRegionSchema.optional().default("IN"),
    page: tmdbPositiveIntFromQuerySchema
      .refine((num) => num <= MAX_TMDB_DISCOVER_PAGE, {
        message: `page must be <= ${MAX_TMDB_DISCOVER_PAGE}.`,
      })
      .optional()
      .default(1),
  })
  .strict()
  .refine(
    (q) =>
      q.yearFrom === undefined ||
      q.yearTo === undefined ||
      q.yearFrom <= q.yearTo,
    {
      message: "yearFrom must be less than or equal to yearTo.",
      path: ["yearFrom"],
    },
  );

export type TmdbDiscoverQuery = z.infer<typeof tmdbDiscoverQuerySchema>;

export const tmdbDiscoverMediaItemSchema = z
  .object({
    tmdbId: tmdbPositiveIntIdSchema,
    mediaType: mediaTypeSchema,
    title: z.string().max(500),
    originalTitle: z.string().max(500),
    overview: z.string().max(5000),
    posterPath: z.string().max(300).nullable(),
    backdropPath: z.string().max(300).nullable(),
    releaseDate: z.string().max(64).nullable(),
    releaseYear: z.number().int().min(1800).max(2100).nullable(),
    genreIds: z.array(z.number().int().positive()),
    originalLanguage: z.string().max(32),
    voteAverage: z.number().finite(),
    voteCount: z.number().int().min(0),
    popularity: z.number().finite(),
  })
  .strict();

export const tmdbDiscoverApiResponseSchema = z
  .object({
    filters: discoveryFiltersRequestSchema,
    sortBy: tmdbDiscoverSortBySchema,
    page: z.number().int().min(1),
    totalPages: z.number().int().min(0),
    totalResults: z.number().int().min(0),
    results: z.array(tmdbDiscoverMediaItemSchema),
  })
  .strict();

export type TmdbDiscoverApiResponse = z.infer<
  typeof tmdbDiscoverApiResponseSchema
>;

export function toDiscoveryFilters(query: TmdbDiscoverQuery): DiscoveryFilters {
  return {
    mediaType: query.mediaType,
    genreIds: query.genreIds ?? [],
    genreMode: query.genreMode,
    language: query.language,
    yearFrom: query.yearFrom ?? null,
    yearTo: query.yearTo ?? null,
    minRating: query.minRating ?? null,
    providerId: query.providerId ?? null,
    region: query.region,
    ...(query.originCountry !== undefined
      ? { originCountry: query.originCountry }
      : {}),
  };
}

/**
 * Extracts and strictly validates URL query parameters for `GET /api/tmdb/discovery/discover`.
 * Rejects duplicate parameters, unexpected parameters, and invalid values.
 */
export function parseTmdbDiscoverQueryParams(url: URL): TmdbDiscoverQuery {
  return parseStrictUrlQueryParams(url, tmdbDiscoverQuerySchema);
}
