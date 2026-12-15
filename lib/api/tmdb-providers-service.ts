import "server-only";

import { type NextResponse } from "next/server";
import { mapApiErrorToNextResponse } from "@/lib/api/error-mapper";
import { createEndpointRateLimiter } from "@/lib/api/rate-limiter";
import {
  parseTmdbProvidersQueryParams,
  toPublicTmdbProvidersResponse,
} from "@/lib/api/tmdb-providers-contract";
import {
  buildPrivateTmdbJsonResponse,
  enforcePublicTmdbRateLimit,
  type TmdbRateLimitOptions,
} from "@/lib/api/tmdb-route-helpers";
import {
  getMediaWatchProviders,
  validateProviderRegion,
} from "@/lib/tmdb/providers";

/**
 * Dedicated single-process sliding-window limiter for `/api/tmdb/providers`:
 * - Authenticated users: 60 requests / 60s
 * - Guests: 20 requests / 60s
 */
export const defaultTmdbProvidersRateLimiter = createEndpointRateLimiter({
  namespace: "tmdb_providers",
});

export type HandleTmdbProvidersOptions = TmdbRateLimitOptions;

/**
 * End-to-end request pipeline for `GET /api/tmdb/providers`:
 * 1. Strict query validation (`id`, `type`, optional `region` defaulting to `IN`)
 * 2. Optional authenticated-user resolution for tiered rate limiting
 * 3. Sliding-window rate limiting
 * 4. Single-request TMDB watch-provider fetch via `getMediaWatchProviders()`
 * 5. Bounded response projection with `private, no-store` privacy headers
 * 6. Centralized redacted error mapping without credential or internal exposure
 */
export async function handleTmdbProvidersGet(
  request: Request,
  options: HandleTmdbProvidersOptions = {},
): Promise<NextResponse> {
  try {
    const url = new URL(request.url);
    const parsedQuery = parseTmdbProvidersQueryParams(url);
    const validatedRegion = validateProviderRegion(parsedQuery.region);

    await enforcePublicTmdbRateLimit(
      request,
      options.rateLimiter ?? defaultTmdbProvidersRateLimiter,
      options,
    );

    const providers = await getMediaWatchProviders(
      parsedQuery.type,
      parsedQuery.id,
      validatedRegion,
    );

    const payload = toPublicTmdbProvidersResponse(
      parsedQuery.id,
      parsedQuery.type,
      providers,
    );

    return buildPrivateTmdbJsonResponse(payload);
  } catch (error) {
    return mapApiErrorToNextResponse(error, {
      route: "/api/tmdb/providers",
      privateNoStore: true,
      varyByCookie: true,
    });
  }
}
