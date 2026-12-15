import { z } from "zod";
import {
  parseStrictUrlQueryParams,
  tmdbLanguageSchema,
  tmdbPositiveIntIdSchema,
} from "@/lib/api/tmdb-query-utils";

export const DEFAULT_GENRES_LANGUAGE = "en-US" as const;
export const MAX_GENRE_LIST_ITEMS = 100;

export const tmdbGenresTypeSchema = z.enum(["movie", "tv", "both"]);
export const tmdbGenresLanguageSchema = tmdbLanguageSchema;

export const tmdbGenresQuerySchema = z
  .object({
    type: tmdbGenresTypeSchema.optional().default("both"),
    language: tmdbGenresLanguageSchema
      .optional()
      .default(DEFAULT_GENRES_LANGUAGE),
  })
  .strict();

export type TmdbGenresQuery = z.infer<typeof tmdbGenresQuerySchema>;

export const canonicalGenreGroupSchema = z.enum([
  "action_adventure",
  "sci_fi_fantasy",
  "war_politics",
  "animation",
  "comedy",
  "crime",
  "documentary",
  "drama",
  "family",
  "horror",
  "kids",
  "music",
  "mystery",
  "news",
  "reality",
  "romance",
  "soap",
  "talk",
  "thriller",
  "western",
  "history",
  "tv_movie",
]);

export const genreOptionResponseSchema = z
  .object({
    id: tmdbPositiveIntIdSchema,
    name: z.string().max(120),
    sourceType: z.enum(["movie", "tv", "shared"]),
    canonicalGroup: canonicalGenreGroupSchema,
    movieIds: z.array(tmdbPositiveIntIdSchema).max(20),
    tvIds: z.array(tmdbPositiveIntIdSchema).max(20),
  })
  .strict();

export const canonicalGenreMappingResponseSchema = z
  .object({
    canonicalGroup: canonicalGenreGroupSchema,
    label: z.string().max(120),
    movieIds: z.array(tmdbPositiveIntIdSchema).max(20),
    tvIds: z.array(tmdbPositiveIntIdSchema).max(20),
  })
  .strict();

export const tmdbGenresApiResponseSchema = z
  .object({
    type: tmdbGenresTypeSchema,
    language: tmdbGenresLanguageSchema,
    movieGenres: z.array(genreOptionResponseSchema).max(MAX_GENRE_LIST_ITEMS),
    tvGenres: z.array(genreOptionResponseSchema).max(MAX_GENRE_LIST_ITEMS),
    unifiedGenres: z.array(genreOptionResponseSchema).max(MAX_GENRE_LIST_ITEMS),
    canonicalMappings: z
      .array(canonicalGenreMappingResponseSchema)
      .max(MAX_GENRE_LIST_ITEMS),
    dimensionWeights: z
      .object({
        exact: z.number().finite().min(0).max(1),
        canonicalBridge: z.number().finite().min(0).max(1),
      })
      .strict(),
  })
  .strict();

export type TmdbGenresApiResponse = z.infer<typeof tmdbGenresApiResponseSchema>;

/**
 * Extracts and strictly validates URL query parameters for `GET /api/tmdb/genres`.
 * Rejects duplicate parameters, unexpected parameters, and invalid values.
 */
export function parseTmdbGenresQueryParams(url: URL): TmdbGenresQuery {
  return parseStrictUrlQueryParams(url, tmdbGenresQuerySchema);
}
