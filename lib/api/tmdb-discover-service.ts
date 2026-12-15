import "server-only";

import { type NextResponse } from "next/server";
import { mapApiErrorToNextResponse } from "@/lib/api/error-mapper";
import { createEndpointRateLimiter } from "@/lib/api/rate-limiter";
import {
  parseTmdbDiscoverQueryParams,
  tmdbDiscoverApiResponseSchema,
  toDiscoveryFilters,
} from "@/lib/api/tmdb-discover-contract";
import {
  buildPrivateTmdbJsonResponse,
  enforcePublicTmdbRateLimit,
  type TmdbRateLimitOptions,
} from "@/lib/api/tmdb-route-helpers";
import { discoverMedia } from "@/lib/tmdb/catalog";

/**
 * Dedicated sliding-window limiter for `/api/tmdb/discovery/discover`:
 * - Authenticated users: 60 requests / 60s
 * - Guests: 20 requests / 60s
 */
export const defaultTmdbDiscoverRateLimiter = createEndpointRateLimiter({
  namespace: "tmdb_discover",
});

export type HandleTmdbDiscoverOptions = TmdbRateLimitOptions;

/**
 * End-to-end request pipeline for `GET /api/tmdb/discovery/discover`:
 * 1. Strict query validation (`mediaType`, `genreIds`, `genreMode`, `language`, years, rating, provider, region, page)
 * 2. Optional authenticated-user resolution for tiered rate limiting
 * 3. Sliding-window rate limiting
 * 4. Server-only TMDB discovery catalog execution via `lib/tmdb/catalog.ts`
 * 5. Validated JSON response with `Cache-Control: private, no-store` & `Vary: Cookie`
 * 6. Centralized error mapping without credential or internal-stack exposure
 */
export async function handleTmdbDiscoverGet(
  request: Request,
  options: HandleTmdbDiscoverOptions = {},
): Promise<NextResponse> {
  try {
    const url = new URL(request.url);
    const parsedQuery = parseTmdbDiscoverQueryParams(url);

    await enforcePublicTmdbRateLimit(
      request,
      options.rateLimiter ?? defaultTmdbDiscoverRateLimiter,
      options,
    );

    const filters = toDiscoveryFilters(parsedQuery);
    const result = await discoverMedia(
      { ...filters, sortBy: parsedQuery.sortBy },
      parsedQuery.page,
    );

    const payload = tmdbDiscoverApiResponseSchema.parse({
      filters,
      sortBy: parsedQuery.sortBy,
      page: result.page,
      totalPages: result.totalPages,
      totalResults: result.totalResults,
      results: result.results,
    });

    return buildPrivateTmdbJsonResponse(payload);
  } catch (error) {
    return mapApiErrorToNextResponse(error, {
      route: "/api/tmdb/discovery/discover",
      privateNoStore: true,
      varyByCookie: true,
    });
  }
}
