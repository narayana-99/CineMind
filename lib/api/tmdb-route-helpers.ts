import "server-only";

import { NextResponse } from "next/server";
import { ApiRateLimitedError } from "@/lib/api/body-reader";
import { PRIVATE_API_SECURITY_HEADERS } from "@/lib/api/error-mapper";
import {
  type RateLimitStore,
  resolveRateLimitIdentity,
} from "@/lib/api/rate-limiter";
import {
  getAuthenticatedUser,
  SupabaseAuthServiceError,
} from "@/lib/supabase/server";

export interface TmdbRateLimitOptions {
  readonly rateLimiter?: RateLimitStore;
  readonly trustProxyHeaders?: boolean;
}

/**
 * Resolves optional Supabase authentication safely for public TMDB catalog routes.
 * Transient Supabase Auth outages fall back to the stricter guest rate-limit tier
 * rather than failing public catalog lookups.
 */
export async function resolveOptionalTmdbUserId(): Promise<string | null> {
  try {
    const user = await getAuthenticatedUser();
    return user?.id ?? null;
  } catch (error) {
    if (error instanceof SupabaseAuthServiceError) {
      return null;
    }
    throw error;
  }
}

/**
 * Enforces sliding-window guest (20/60s) or authenticated (60/60s) rate limits
 * consistently across public TMDB catalog endpoints.
 */
export async function enforcePublicTmdbRateLimit(
  request: Request,
  rateLimiter: RateLimitStore,
  options: Pick<TmdbRateLimitOptions, "trustProxyHeaders"> = {},
): Promise<void> {
  const authenticatedUserId = await resolveOptionalTmdbUserId();
  const identity = resolveRateLimitIdentity({
    authenticatedUserId,
    headers: request.headers,
    trustProxyHeaders: options.trustProxyHeaders,
  });

  const rateDecision = await rateLimiter.consume(identity.key, identity.tier);
  if (!rateDecision.allowed) {
    throw new ApiRateLimitedError(
      rateDecision.retryAfterSeconds,
      "Too many TMDB catalog requests. Please retry shortly.",
    );
  }
}

/**
 * Returns a JSON response with `Cache-Control: private, no-store` and `Vary: Cookie`.
 */
export function buildPrivateTmdbJsonResponse<T>(
  payload: T,
  status = 200,
): NextResponse<T> {
  return NextResponse.json(payload, {
    status,
    headers: PRIVATE_API_SECURITY_HEADERS,
  });
}
