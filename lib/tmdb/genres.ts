import "server-only";

import { z } from "zod";
import { tmdbFetch, TmdbValidationError } from "@/lib/tmdb/client";
import {
  buildGenreOptionFromRaw,
  CANONICAL_GENRE_MAPPINGS,
  CANONICAL_GENRE_DIMENSION_WEIGHT,
  encodeGenreSubVector,
  EXACT_GENRE_DIMENSION_WEIGHT,
  GenreMappingValidationError,
  getCanonicalGroupForGenreId,
  getGenreLabelById,
  KNOWN_TMDB_GENRES,
  mergeMovieAndTvGenres,
  resolveGenreIdsForEndpoint,
  resolveGenresForMediaType,
} from "@/lib/tmdb/genre-map";
import type { GenreOption, TmdbGenreRaw } from "@/types/media";

const GENRES_REVALIDATE_SECONDS = 86_400;
const LANGUAGE_TAG_PATTERN = /^[a-z]{2}(?:-[A-Z]{2})?$/;

const tmdbGenreListSchema = z.object({
  genres: z.array(
    z.object({
      id: z.number().int().positive(),
      name: z.string(),
    }),
  ),
});

function validateGenreLanguage(language: string): string {
  const trimmed = language.trim();
  if (!LANGUAGE_TAG_PATTERN.test(trimmed)) {
    throw new TmdbValidationError(
      `Invalid genre language "${language}": expected ISO code such as "en" or "en-US".`,
    );
  }
  return trimmed;
}

/**
 * Fetches official TMDB movie genres from `/genre/movie/list` (24h cache)
 * while preserving original TMDB IDs and attaching canonical metadata.
 */
export async function getMovieGenres(
  language = "en-US",
): Promise<readonly GenreOption[]> {
  const validLanguage = validateGenreLanguage(language);

  const response = await tmdbFetch<{ readonly genres: readonly TmdbGenreRaw[] }>(
    "/genre/movie/list",
    {
      query: { language: validLanguage },
      cachePolicy: "public-cached",
      revalidateSeconds: GENRES_REVALIDATE_SECONDS,
      cacheTags: ["tmdb:genres:movie", `tmdb:lang:${validLanguage}`],
      schema: tmdbGenreListSchema,
    },
  );

  return response.genres.map((raw) => buildGenreOptionFromRaw(raw, "movie"));
}

/**
 * Fetches official TMDB TV genres from `/genre/tv/list` (24h cache)
 * while preserving original TMDB IDs and attaching canonical metadata.
 */
export async function getTvGenres(
  language = "en-US",
): Promise<readonly GenreOption[]> {
  const validLanguage = validateGenreLanguage(language);

  const response = await tmdbFetch<{ readonly genres: readonly TmdbGenreRaw[] }>(
    "/genre/tv/list",
    {
      query: { language: validLanguage },
      cachePolicy: "public-cached",
      revalidateSeconds: GENRES_REVALIDATE_SECONDS,
      cacheTags: ["tmdb:genres:tv", `tmdb:lang:${validLanguage}`],
      schema: tmdbGenreListSchema,
    },
  );

  return response.genres.map((raw) => buildGenreOptionFromRaw(raw, "tv"));
}

/**
 * Fetches and merges Movie + TV genre lists in parallel without collapsing
 * distinct TMDB genre identities (e.g., 878, 14, and 10765 all stay distinct).
 */
export async function getUnifiedGenres(
  language = "en-US",
): Promise<readonly GenreOption[]> {
  const validLanguage = validateGenreLanguage(language);

  const [movieRes, tvRes] = await Promise.all([
    tmdbFetch<{ readonly genres: readonly TmdbGenreRaw[] }>(
      "/genre/movie/list",
      {
        query: { language: validLanguage },
        cachePolicy: "public-cached",
        revalidateSeconds: GENRES_REVALIDATE_SECONDS,
        cacheTags: ["tmdb:genres:movie", `tmdb:lang:${validLanguage}`],
        schema: tmdbGenreListSchema,
      },
    ),
    tmdbFetch<{ readonly genres: readonly TmdbGenreRaw[] }>("/genre/tv/list", {
      query: { language: validLanguage },
      cachePolicy: "public-cached",
      revalidateSeconds: GENRES_REVALIDATE_SECONDS,
      cacheTags: ["tmdb:genres:tv", `tmdb:lang:${validLanguage}`],
      schema: tmdbGenreListSchema,
    }),
  ]);

  return mergeMovieAndTvGenres(movieRes.genres, tvRes.genres);
}

// Re-export pure mapping utilities for convenient server-side imports
export {
  buildGenreOptionFromRaw,
  CANONICAL_GENRE_DIMENSION_WEIGHT,
  CANONICAL_GENRE_MAPPINGS,
  encodeGenreSubVector,
  EXACT_GENRE_DIMENSION_WEIGHT,
  GenreMappingValidationError,
  getCanonicalGroupForGenreId,
  getGenreLabelById,
  KNOWN_TMDB_GENRES,
  mergeMovieAndTvGenres,
  resolveGenreIdsForEndpoint,
  resolveGenresForMediaType,
};
