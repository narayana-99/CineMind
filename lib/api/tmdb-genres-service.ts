import "server-only";

import { type NextResponse } from "next/server";
import { mapApiErrorToNextResponse } from "@/lib/api/error-mapper";
import { createEndpointRateLimiter } from "@/lib/api/rate-limiter";
import {
  MAX_GENRE_LIST_ITEMS,
  parseTmdbGenresQueryParams,
  tmdbGenresApiResponseSchema,
} from "@/lib/api/tmdb-genres-contract";
import {
  buildPrivateTmdbJsonResponse,
  enforcePublicTmdbRateLimit,
  type TmdbRateLimitOptions,
} from "@/lib/api/tmdb-route-helpers";
import {
  CANONICAL_GENRE_DIMENSION_WEIGHT,
  CANONICAL_GENRE_MAPPINGS,
  EXACT_GENRE_DIMENSION_WEIGHT,
  mergeMovieAndTvGenres,
} from "@/lib/tmdb/genre-map";
import { getMovieGenres, getTvGenres } from "@/lib/tmdb/genres";
import type { GenreOption } from "@/types/media";

/**
 * Dedicated single-process sliding-window limiter for `/api/tmdb/genres`:
 * - Authenticated users: 60 requests / 60s
 * - Guests: 20 requests / 60s
 */
export const defaultTmdbGenresRateLimiter = createEndpointRateLimiter({
  namespace: "tmdb_genres",
});

export type HandleTmdbGenresOptions = TmdbRateLimitOptions;

/**
 * End-to-end request pipeline for `GET /api/tmdb/genres`:
 * 1. Strict query validation (`type` default `"both"`, `language` default `"en-US"`)
 * 2. Optional authenticated-user resolution for tiered rate limiting
 * 3. Sliding-window rate limiting
 * 4. Reuse `lib/tmdb/genres.ts` + `lib/tmdb/genre-map.ts` without duplicate TMDB calls
 * 5. Consistent typed response with `private, no-store` headers
 * 6. Redacted error mapping without credential or internal stack leakage
 */
export async function handleTmdbGenresGet(
  request: Request,
  options: HandleTmdbGenresOptions = {},
): Promise<NextResponse> {
  try {
    const url = new URL(request.url);
    const parsedQuery = parseTmdbGenresQueryParams(url);

    await enforcePublicTmdbRateLimit(
      request,
      options.rateLimiter ?? defaultTmdbGenresRateLimiter,
      options,
    );

    let movieGenres: readonly GenreOption[] = [];
    let tvGenres: readonly GenreOption[] = [];
    let unifiedGenres: readonly GenreOption[] = [];

    if (parsedQuery.type === "movie") {
      movieGenres = await getMovieGenres(parsedQuery.language);
      unifiedGenres = movieGenres;
    } else if (parsedQuery.type === "tv") {
      tvGenres = await getTvGenres(parsedQuery.language);
      unifiedGenres = tvGenres;
    } else {
      const [fetchedMovieGenres, fetchedTvGenres] = await Promise.all([
        getMovieGenres(parsedQuery.language),
        getTvGenres(parsedQuery.language),
      ]);
      movieGenres = fetchedMovieGenres;
      tvGenres = fetchedTvGenres;
      unifiedGenres = mergeMovieAndTvGenres(
        fetchedMovieGenres,
        fetchedTvGenres,
      );
    }

    const payload = tmdbGenresApiResponseSchema.parse({
      type: parsedQuery.type,
      language: parsedQuery.language,
      movieGenres: movieGenres.slice(0, MAX_GENRE_LIST_ITEMS),
      tvGenres: tvGenres.slice(0, MAX_GENRE_LIST_ITEMS),
      unifiedGenres: unifiedGenres.slice(0, MAX_GENRE_LIST_ITEMS),
      canonicalMappings: Object.values(CANONICAL_GENRE_MAPPINGS).slice(
        0,
        MAX_GENRE_LIST_ITEMS,
      ),
      dimensionWeights: {
        exact: EXACT_GENRE_DIMENSION_WEIGHT,
        canonicalBridge: CANONICAL_GENRE_DIMENSION_WEIGHT,
      },
    });

    return buildPrivateTmdbJsonResponse(payload);
  } catch (error) {
    return mapApiErrorToNextResponse(error, {
      route: "/api/tmdb/genres",
      privateNoStore: true,
      varyByCookie: true,
    });
  }
}
