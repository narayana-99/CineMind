import "server-only";

import { type NextResponse } from "next/server";
import { mapApiErrorToNextResponse } from "@/lib/api/error-mapper";
import { createEndpointRateLimiter } from "@/lib/api/rate-limiter";
import {
  buildPrivateTmdbJsonResponse,
  enforcePublicTmdbRateLimit,
  type TmdbRateLimitOptions,
} from "@/lib/api/tmdb-route-helpers";
import {
  parseTmdbSearchQueryParams,
  tmdbSearchApiResponseSchema,
  type TmdbSearchQuery,
  type TmdbSearchResultItem,
} from "@/lib/api/tmdb-search-contract";
import { normalizeMediaItemToSearchResult } from "@/lib/tmdb/normalizers";
import {
  searchMovies,
  searchMulti,
  searchTv,
  type TmdbSearchOptions,
} from "@/lib/tmdb/search";
import type { SearchResultItem } from "@/types/media";

/**
 * Dedicated single-process sliding-window limiter for `/api/tmdb/search`:
 * - Authenticated users: 60 requests / 60s
 * - Guests: 20 requests / 60s
 */
export const defaultTmdbSearchRateLimiter = createEndpointRateLimiter({
  namespace: "tmdb_search",
});

export type HandleTmdbSearchOptions = TmdbRateLimitOptions;

function isValidSearchResultItem(item: SearchResultItem): boolean {
  return Number.isSafeInteger(item.id) && item.id > 0;
}

async function executeValidatedSearch(
  params: TmdbSearchQuery,
): Promise<{
  readonly page: number;
  readonly totalPages: number;
  readonly totalResults: number;
  readonly results: readonly TmdbSearchResultItem[];
}> {
  const searchOptions: TmdbSearchOptions = {
    ...(params.language !== undefined ? { language: params.language } : {}),
    ...(params.region !== undefined ? { region: params.region } : {}),
  };

  if (params.type === "movie") {
    const movieResults = await searchMovies(
      params.query,
      params.page,
      searchOptions,
    );
    return {
      page: movieResults.page,
      totalPages: movieResults.totalPages,
      totalResults: movieResults.totalResults,
      results: movieResults.results
        .map(normalizeMediaItemToSearchResult)
        .filter(isValidSearchResultItem),
    };
  }

  if (params.type === "tv") {
    const tvResults = await searchTv(
      params.query,
      params.page,
      searchOptions,
    );
    return {
      page: tvResults.page,
      totalPages: tvResults.totalPages,
      totalResults: tvResults.totalResults,
      results: tvResults.results
        .map(normalizeMediaItemToSearchResult)
        .filter(isValidSearchResultItem),
    };
  }

  const multiResults = await searchMulti(
    params.query,
    params.page,
    searchOptions,
  );
  return {
    page: multiResults.page,
    totalPages: multiResults.totalPages,
    totalResults: multiResults.totalResults,
    results: multiResults.results.filter(isValidSearchResultItem),
  };
}

/**
 * End-to-end request pipeline for `GET /api/tmdb/search`:
 * 1. Strict URL query parameter validation (`query`, `type`, `page`, `language`, `region`)
 * 2. Optional user resolution for tiered rate-limiting (safe guest fallback)
 * 3. Sliding-window rate limiting
 * 4. Upstream TMDB search delegation (`no-store`) via `lib/tmdb/search.ts`
 * 5. Consistent normalized result validation + `private, no-store` privacy headers
 * 6. Centralized error mapping without leaking TMDB credentials
 */
export async function handleTmdbSearchGet(
  request: Request,
  options: HandleTmdbSearchOptions = {},
): Promise<NextResponse> {
  try {
    const url = new URL(request.url);
    const parsedQuery = parseTmdbSearchQueryParams(url);

    await enforcePublicTmdbRateLimit(
      request,
      options.rateLimiter ?? defaultTmdbSearchRateLimiter,
      options,
    );

    const searchResult = await executeValidatedSearch(parsedQuery);

    const payload = tmdbSearchApiResponseSchema.parse({
      query: parsedQuery.query,
      type: parsedQuery.type,
      page: searchResult.page,
      totalPages: searchResult.totalPages,
      totalResults: searchResult.totalResults,
      results: [...searchResult.results],
    });

    return buildPrivateTmdbJsonResponse(payload);
  } catch (error) {
    return mapApiErrorToNextResponse(error, {
      route: "/api/tmdb/search",
      privateNoStore: true,
      varyByCookie: true,
    });
  }
}
