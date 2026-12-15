import "server-only";

import { NextResponse } from "next/server";
import {
  ApiRateLimitedError,
  readBoundedJsonBody,
} from "@/lib/api/body-reader";
import {
  mapApiErrorToNextResponse,
  PRIVATE_API_SECURITY_HEADERS,
} from "@/lib/api/error-mapper";
import { validateMutationOriginAndHost } from "@/lib/api/origin-guard";
import {
  defaultRecommendationRateLimiter,
  type RateLimitStore,
  resolveRateLimitIdentity,
} from "@/lib/api/rate-limiter";
import {
  type RecommendationApiRequest,
  recommendationApiRequestSchema,
  toPublicRecommendationApiResponse,
} from "@/lib/api/recommendations-contract";
import { SupabaseNotConfiguredError } from "@/lib/env";
import {
  type UserInteractionSignal,
  watchlistToInteractionSignals,
} from "@/lib/ml/interactions";
import { recommendForUserServer } from "@/lib/ml/recommend-server";
import {
  buildVectorizableItemLookup,
  mapProfileRowToUserPreferences,
  mapRecommendationEventRowsToSignals,
  mapSeenMovieRowsToEntries,
  mapWatchlistRowsToEntries,
} from "@/lib/supabase/mappers";
import {
  fetchRecentRecommendationEvents,
  fetchSeenMovies,
  fetchUserProfile,
  fetchWatchlist,
} from "@/lib/supabase/queries";
import {
  createSupabaseServerClient,
  getAuthenticatedUser,
} from "@/lib/supabase/server";
import type { SeenMediaEntry, UserPreferences } from "@/types/media";

interface ResolvedRecommendationInputs {
  readonly viewerMode: "authenticated" | "guest";
  readonly preferences?: Partial<UserPreferences>;
  readonly seenHistory?: readonly SeenMediaEntry[];
  readonly interactionSignals: readonly UserInteractionSignal[];
}

export interface RecommendationHydrationLimits {
  readonly seenLimit?: number;
  readonly watchlistLimit?: number;
  readonly eventsLimit?: number;
}

export interface HandleRecommendationsOptions {
  readonly rateLimiter?: RateLimitStore;
  readonly trustProxyHeaders?: boolean;
  readonly hydrationLimits?: RecommendationHydrationLimits;
}

async function hydrateAuthenticatedInputs(
  userId: string,
  hydrationLimits: RecommendationHydrationLimits = {},
): Promise<ResolvedRecommendationInputs> {
  const supabase = await createSupabaseServerClient();
  if (!supabase) {
    throw new SupabaseNotConfiguredError();
  }

  // Strictly cookie-scoped RLS client (`auth.uid() = user_id`), never service_role.
  // Library queries apply deterministic descending recency limits (default 500 seen,
  // 250 watchlist, 200 recent events) to prevent unbounded DB/memory hydration.
  const [profileRow, seenRows, watchlistRows, eventRows] = await Promise.all([
    fetchUserProfile(supabase, userId),
    hydrationLimits.seenLimit !== undefined
      ? fetchSeenMovies(supabase, userId, { limit: hydrationLimits.seenLimit })
      : fetchSeenMovies(supabase, userId),
    hydrationLimits.watchlistLimit !== undefined
      ? fetchWatchlist(supabase, userId, {
          limit: hydrationLimits.watchlistLimit,
        })
      : fetchWatchlist(supabase, userId),
    fetchRecentRecommendationEvents(supabase, {
      limit: hydrationLimits.eventsLimit ?? 200,
    }),
  ]);

  const preferences = mapProfileRowToUserPreferences(profileRow);
  const seenHistory = mapSeenMovieRowsToEntries(seenRows);
  const watchlistEntries = mapWatchlistRowsToEntries(watchlistRows);
  const itemLookup = buildVectorizableItemLookup(seenHistory, watchlistEntries);
  const persistedSignals = mapRecommendationEventRowsToSignals(
    eventRows,
    itemLookup,
  );

  // `seenHistory` is already translated into `like`/`dislike`/`mark_seen` signals inside
  // `recommendForUserServer` -> `generateHybridRecommendations`, so avoid duplicating it here.
  const interactionSignals: UserInteractionSignal[] = [
    ...watchlistToInteractionSignals(watchlistEntries),
    ...persistedSignals,
  ];

  return {
    viewerMode: "authenticated",
    preferences,
    seenHistory,
    interactionSignals,
  };
}

function resolveGuestInputs(
  guestContext: RecommendationApiRequest["guestContext"],
): ResolvedRecommendationInputs {
  if (!guestContext) {
    return {
      viewerMode: "guest",
      interactionSignals: [],
    };
  }

  const watchlistSignals = guestContext.watchlist
    ? watchlistToInteractionSignals(guestContext.watchlist)
    : [];
  const rawSignals: UserInteractionSignal[] = (
    guestContext.interactionSignals ?? []
  ).map((sig) => ({
    tmdbId: sig.tmdbId,
    mediaType: sig.mediaType,
    eventType: sig.eventType,
    timestamp: sig.timestamp,
    item: sig.item
      ? {
          tmdbId: sig.item.tmdbId,
          mediaType: sig.item.mediaType,
          title: sig.item.title ?? "",
          overview: sig.item.overview ?? "",
          genreIds: sig.item.genreIds,
          originalLanguage: sig.item.originalLanguage ?? "",
        }
      : undefined,
  }));
  const interactionSignals: UserInteractionSignal[] = [
    ...watchlistSignals,
    ...rawSignals,
  ];

  return {
    viewerMode: "guest",
    preferences: guestContext.preferences,
    seenHistory: guestContext.seenHistory,
    interactionSignals,
  };
}

/**
 * End-to-end request pipeline for `POST /api/recommendations`:
 * 1. CSRF `Origin`/`Host` guard
 * 2. Server-verified authentication resolution (`getAuthenticatedUser()`)
 * 3. Identity-scoped distributed-capable sliding-window rate limiting (before body parsing)
 * 4. Bounded `application/json` streaming read (`<= 128 KiB`)
 * 5. Strict Zod schema validation (`recommendationApiRequestSchema`)
 * 6. Authenticated RLS hydration OR isolated guest context assembly
 * 7. Page-aware, filter-strict hybrid ML recommendation execution
 * 8. Strict public response projection (`Cache-Control: private, no-store`)
 * 9. Centralized redacted error mapping
 */
export async function handleRecommendationsPost(
  request: Request,
  options: HandleRecommendationsOptions = {},
): Promise<NextResponse> {
  try {
    validateMutationOriginAndHost(request);

    const user = await getAuthenticatedUser();
    const rateLimiter =
      options.rateLimiter ?? defaultRecommendationRateLimiter;
    const identity = resolveRateLimitIdentity({
      authenticatedUserId: user?.id ?? null,
      headers: request.headers,
      trustProxyHeaders: options.trustProxyHeaders,
    });

    const rateDecision = await rateLimiter.consume(identity.key, identity.tier);
    if (!rateDecision.allowed) {
      throw new ApiRateLimitedError(rateDecision.retryAfterSeconds);
    }

    const rawBody = await readBoundedJsonBody(request);
    const parsedRequest = recommendationApiRequestSchema.parse(rawBody);

    const resolvedInputs = user
      ? await hydrateAuthenticatedInputs(user.id, options.hydrationLimits)
      : resolveGuestInputs(parsedRequest.guestContext);

    // Restrict BPR collaborative fold-in strictly to verified authenticated sessions.
    const enableCollaborative =
      user !== null && parsedRequest.enableCollaborative;

    const recommendationResult = await recommendForUserServer({
      filters: parsedRequest.filters,
      preferences: resolvedInputs.preferences,
      seenHistory: resolvedInputs.seenHistory,
      interactionSignals: resolvedInputs.interactionSignals,
      enableCollaborative,
      discoverySource: parsedRequest.discoverySource,
      ...(parsedRequest.sortBy !== undefined
        ? { sortBy: parsedRequest.sortBy }
        : {}),
      page: parsedRequest.page,
      pageSize: parsedRequest.pageSize,
    });

    const publicPayload = toPublicRecommendationApiResponse(
      recommendationResult,
      resolvedInputs.viewerMode,
    );

    return NextResponse.json(publicPayload, {
      status: 200,
      headers: PRIVATE_API_SECURITY_HEADERS,
    });
  } catch (error) {
    return mapApiErrorToNextResponse(error, {
      route: "/api/recommendations",
      privateNoStore: true,
      varyByCookie: true,
    });
  }
}
