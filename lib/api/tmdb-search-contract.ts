import { z } from "zod";
import {
  parseStrictUrlQueryParams,
  tmdbLanguageSchema,
  tmdbPositiveIntFromQuerySchema,
  tmdbPositiveIntIdSchema,
  tmdbRegionSchema,
} from "@/lib/api/tmdb-query-utils";

export const MAX_TMDB_SEARCH_QUERY_LENGTH = 200;
export const MAX_TMDB_SEARCH_PAGE = 500;

export const tmdbSearchTypeSchema = z.enum(["movie", "tv", "multi"]);
export const tmdbSearchLanguageSchema = tmdbLanguageSchema;
export const tmdbSearchRegionSchema = tmdbRegionSchema;

export const tmdbSearchQuerySchema = z
  .object({
    query: z
      .string({ message: "Search query is required." })
      .trim()
      .min(1, "Search query cannot be empty.")
      .max(
        MAX_TMDB_SEARCH_QUERY_LENGTH,
        `Search query must be at most ${MAX_TMDB_SEARCH_QUERY_LENGTH} characters.`,
      ),
    type: tmdbSearchTypeSchema.optional().default("multi"),
    page: tmdbPositiveIntFromQuerySchema
      .refine((num) => num <= MAX_TMDB_SEARCH_PAGE, {
        message: `page must be <= ${MAX_TMDB_SEARCH_PAGE}.`,
      })
      .optional()
      .default(1),
    language: tmdbSearchLanguageSchema.optional(),
    region: tmdbSearchRegionSchema.optional(),
  })
  .strict();

export type TmdbSearchType = z.infer<typeof tmdbSearchTypeSchema>;
export type TmdbSearchQuery = z.infer<typeof tmdbSearchQuerySchema>;

export const tmdbSearchResultItemSchema = z
  .object({
    id: tmdbPositiveIntIdSchema,
    resultType: z.enum(["movie", "tv", "person"]),
    title: z.string().max(500),
    subtitle: z.string().max(5000).nullable(),
    posterOrProfilePath: z.string().max(300).nullable(),
    releaseYear: z.number().int().min(1800).max(2100).nullable(),
    voteAverage: z.number().finite().nullable(),
    knownForDepartment: z.string().max(120).optional(),
  })
  .strict();

export type TmdbSearchResultItem = z.infer<typeof tmdbSearchResultItemSchema>;

export const tmdbSearchApiResponseSchema = z
  .object({
    query: z.string().min(1).max(MAX_TMDB_SEARCH_QUERY_LENGTH),
    type: tmdbSearchTypeSchema,
    page: z.number().int().min(1),
    totalPages: z.number().int().min(0),
    totalResults: z.number().int().min(0),
    results: z.array(tmdbSearchResultItemSchema),
  })
  .strict();

export type TmdbSearchApiResponse = z.infer<typeof tmdbSearchApiResponseSchema>;

/**
 * Extracts and strictly validates URL query parameters for `GET /api/tmdb/search`.
 * Rejects duplicate parameters, unexpected parameters, and invalid values.
 */
export function parseTmdbSearchQueryParams(url: URL): TmdbSearchQuery {
  return parseStrictUrlQueryParams(url, tmdbSearchQuerySchema);
}
