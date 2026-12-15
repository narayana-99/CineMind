import "server-only";

import type { User } from "@supabase/supabase-js";
import { NextResponse } from "next/server";
import {
  ApiBadRequestError,
  ApiRateLimitedError,
  ApiUnauthorizedError,
  readBoundedJsonBody,
} from "@/lib/api/body-reader";
import {
  mapApiErrorToNextResponse,
  PRIVATE_API_SECURITY_HEADERS,
} from "@/lib/api/error-mapper";
import { validateMutationOriginAndHost } from "@/lib/api/origin-guard";
import {
  eventsApiResponseSchema,
  parseEventsApiRequest,
} from "@/lib/api/events-contract";
import {
  createEndpointRateLimiter,
  type RateLimitStore,
  resolveRateLimitIdentity,
} from "@/lib/api/rate-limiter";
import { SupabaseNotConfiguredError } from "@/lib/env";
import {
  InvalidModelVersionReferenceError,
  isModelVersionForeignKeyError,
  recordRecommendationEvents,
  type UserScopedSupabaseClient,
} from "@/lib/supabase/queries";
import {
  createSupabaseServerClient,
  getAuthenticatedUser,
} from "@/lib/supabase/server";
import type { RecommendationEventTableInsert } from "@/lib/supabase/types";

/**
 * Separate bounded limiter for telemetry event ingestion so interactive
 * recommendation traffic and event logging do not starve each other.
 */
export const defaultEventsRateLimiter = createEndpointRateLimiter({
  namespace: "events",
  authenticated: {
    maxRequests: 120,
    windowMs: 60_000,
  },
});

export interface HandleEventsPostOptions {
  readonly rateLimiter?: RateLimitStore;
  readonly now?: () => number;
}

async function requireAuthenticatedEventsContext(): Promise<{
  readonly user: User;
  readonly supabase: UserScopedSupabaseClient;
}> {
  const user = await getAuthenticatedUser();
  if (!user) {
    throw new ApiUnauthorizedError();
  }

  const supabase = await createSupabaseServerClient();
  if (!supabase) {
    throw new SupabaseNotConfiguredError();
  }

  return { user, supabase };
}

function roundToScale(value: number | null | undefined, scale: number): number | null {
  if (value === null || value === undefined) {
    return null;
  }
  const factor = 10 ** scale;
  return Math.round(value * factor) / factor;
}

/**
 * Append-only authenticated handler for `POST /api/events`.
 * - Enforces `application/json` & 128 KiB limit
 * - Requires verified cookie-authenticated Supabase user (`401` for guests)
 * - Validates full single/batch (`1..100`) payload & timestamp window before DB write
 * - Uses RLS-scoped cookie client (`auth.uid() = user_id`), never `service_role`
 * - Persists via single atomic append-only batch INSERT without retries/updates
 */
export async function handleEventsPost(
  request: Request,
  options: HandleEventsPostOptions = {},
): Promise<NextResponse> {
  try {
    validateMutationOriginAndHost(request);
    const now = options.now ?? (() => Date.now());

    // 1. Require verified Supabase authentication & cookie-scoped RLS client
    const { user, supabase } = await requireAuthenticatedEventsContext();

    // 2. Enforce authenticated distributed/sliding-window rate limit before body read & Zod
    const rateLimiter = options.rateLimiter ?? defaultEventsRateLimiter;
    const identity = resolveRateLimitIdentity({
      authenticatedUserId: user.id,
      headers: request.headers,
    });
    const rateDecision = await rateLimiter.consume(identity.key, identity.tier);
    if (!rateDecision.allowed) {
      throw new ApiRateLimitedError(rateDecision.retryAfterSeconds);
    }

    // 3. Validate request content type, size, and strict Zod schema
    const rawBody = await readBoundedJsonBody(request);
    const validatedEvents = parseEventsApiRequest(rawBody, now);

    // 4. Construct insert rows strictly deriving `user_id` from verified session
    const defaultTimestamp = new Date(now()).toISOString();
    const rowsToInsert: RecommendationEventTableInsert[] = validatedEvents.map(
      (ev) => ({
        user_id: user.id,
        model_version_id: ev.modelVersionId ?? null,
        tmdb_id: ev.tmdbId,
        media_type: ev.mediaType,
        event_type: ev.eventType,
        rank_position: ev.rankPosition ?? null,
        content_similarity_score: roundToScale(ev.contentSimilarityScore, 5),
        collaborative_score: roundToScale(ev.collaborativeScore, 5),
        quality_score: roundToScale(ev.qualityScore, 4),
        hybrid_score: roundToScale(ev.hybridScore, 5),
        match_percentage: ev.matchPercentage ?? null,
        scoring_mode: ev.scoringMode ?? "content_only_fallback",
        context_filters: ev.contextFilters ?? {},
        created_at: ev.createdAt
          ? new Date(Date.parse(ev.createdAt)).toISOString()
          : defaultTimestamp,
      }),
    );

    let persistedRows;
    try {
      persistedRows = await recordRecommendationEvents(supabase, rowsToInsert);
    } catch (insertError) {
      if (
        insertError instanceof InvalidModelVersionReferenceError ||
        isModelVersionForeignKeyError(insertError)
      ) {
        throw new ApiBadRequestError(
          "Referenced model version does not exist or is unavailable.",
          "INVALID_MODEL_VERSION",
        );
      }
      throw insertError;
    }

    if (persistedRows.length !== rowsToInsert.length) {
      throw new Error(
        `Recommendation events persistence integrity mismatch: expected ${rowsToInsert.length} rows, received ${persistedRows.length}.`,
      );
    }

    const payload = eventsApiResponseSchema.parse({
      acceptedCount: persistedRows.length,
      atomicBatch: true,
      idempotencyGuarantee: "at_least_once_append_only",
      events: persistedRows.map((row) => ({
        id: row.id,
        tmdbId: row.tmdb_id,
        mediaType: row.media_type,
        eventType: row.event_type,
        createdAt: row.created_at,
      })),
    });

    return NextResponse.json(payload, {
      status: 201,
      headers: PRIVATE_API_SECURITY_HEADERS,
    });
  } catch (error) {
    return mapApiErrorToNextResponse(error, {
      route: "/api/events",
      privateNoStore: true,
      varyByCookie: true,
    });
  }
}
