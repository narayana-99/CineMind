import "server-only";

import { type NextResponse } from "next/server";
import { mapApiErrorToNextResponse } from "@/lib/api/error-mapper";
import { createEndpointRateLimiter } from "@/lib/api/rate-limiter";
import {
  parseTmdbDetailsQueryParams,
  toPublicTmdbDetailsResponse,
} from "@/lib/api/tmdb-details-contract";
import {
  buildPrivateTmdbJsonResponse,
  enforcePublicTmdbRateLimit,
  type TmdbRateLimitOptions,
} from "@/lib/api/tmdb-route-helpers";
import { getMovieDetails, getTvDetails } from "@/lib/tmdb/catalog";
import { validateProviderRegion } from "@/lib/tmdb/providers";

/**
 * Dedicated single-process sliding-window limiter for `/api/tmdb/details`:
 * - Authenticated users: 60 requests / 60s
 * - Guests: 20 requests / 60s
 */
export const defaultTmdbDetailsRateLimiter = createEndpointRateLimiter({
  namespace: "tmdb_details",
});

export type HandleTmdbDetailsOptions = TmdbRateLimitOptions;

/**
 * End-to-end request pipeline for `GET /api/tmdb/details`:
 * 1. Strict query validation (`id`, `type`, optional `language`, optional `region`)
 * 2. Optional authenticated-user resolution for tiered rate limiting
 * 3. Sliding-window rate limiting
 * 4. Single-request TMDB details fetch (`append_to_response` via `lib/tmdb/catalog.ts`)
 * 5. Bounded response validation & `private, no-store` headers
 * 6. Centralized error mapping without credential or internal-stack exposure
 */
export async function handleTmdbDetailsGet(
  request: Request,
  options: HandleTmdbDetailsOptions = {},
): Promise<NextResponse> {
  try {
    const url = new URL(request.url);
    const parsedQuery = parseTmdbDetailsQueryParams(url);
    const validatedRegion = validateProviderRegion(parsedQuery.region);

    await enforcePublicTmdbRateLimit(
      request,
      options.rateLimiter ?? defaultTmdbDetailsRateLimiter,
      options,
    );

    const detailsOptions =
      parsedQuery.language !== undefined
        ? { language: parsedQuery.language }
        : undefined;

    const details =
      parsedQuery.type === "movie"
        ? await getMovieDetails(parsedQuery.id, validatedRegion, detailsOptions)
        : await getTvDetails(parsedQuery.id, validatedRegion, detailsOptions);

    const payload = toPublicTmdbDetailsResponse(details);

    return buildPrivateTmdbJsonResponse(payload);
  } catch (error) {
    return mapApiErrorToNextResponse(error, {
      route: "/api/tmdb/details",
      privateNoStore: true,
      varyByCookie: true,
    });
  }
}
