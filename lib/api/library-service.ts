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
  createEndpointRateLimiter,
  type RateLimitStore,
  resolveRateLimitIdentity,
} from "@/lib/api/rate-limiter";
import {
  libraryDeleteResponseSchema,
  libraryProfileResponseSchema,
  mediaItemKeyBodySchema,
  mediaItemKeyQuerySchema,
  parseLibraryPaginationParams,
  profilePatchRequestSchema,
  seenListResponseSchema,
  seenMutationResponseSchema,
  seenUpsertRequestSchema,
  watchlistListResponseSchema,
  watchlistMutationResponseSchema,
  watchlistUpsertRequestSchema,
} from "@/lib/api/library-contract";
import { SupabaseNotConfiguredError } from "@/lib/env";
import {
  mapProfileRowToUserPreferences,
  mapSeenMovieRowsToEntries,
  mapSeenMovieRowToEntry,
  mapWatchlistRowsToEntries,
  mapWatchlistRowToEntry,
} from "@/lib/supabase/mappers";
import {
  fetchSeenMoviesPaginated,
  fetchUserProfile,
  fetchWatchlistPaginated,
  removeSeenMovie,
  removeWatchlistItem,
  updateUserProfile,
  upsertSeenMovies,
  upsertWatchlistItems,
  type UserScopedSupabaseClient,
} from "@/lib/supabase/queries";
import {
  createSupabaseServerClient,
  getAuthenticatedUser,
} from "@/lib/supabase/server";
import type { ProfileTableUpdate } from "@/lib/supabase/types";

/**
 * Dedicated sliding-window limiters for authenticated library CRUD endpoints:
 * - Mutations (POST/PATCH/DELETE): 60 requests / 60s per verified user
 * - Paginated Reads (GET): 120 requests / 60s per verified user (supports multi-page verification)
 */
export const defaultLibraryMutationRateLimiter = createEndpointRateLimiter({
  namespace: "library_write",
  authenticated: {
    maxRequests: 60,
    windowMs: 60_000,
  },
});

export const defaultLibraryReadRateLimiter = createEndpointRateLimiter({
  namespace: "library_read",
  authenticated: {
    maxRequests: 120,
    windowMs: 60_000,
  },
});

export interface HandleLibraryOptions {
  readonly rateLimiter?: RateLimitStore;
}

function buildPrivateJsonResponse<T>(payload: T, status = 200): NextResponse<T> {
  return NextResponse.json(payload, {
    status,
    headers: PRIVATE_API_SECURITY_HEADERS,
  });
}

async function enforceAuthenticatedLibraryRateLimit(
  userId: string,
  limiter: RateLimitStore,
): Promise<void> {
  const identity = resolveRateLimitIdentity({
    authenticatedUserId: userId,
  });
  const decision = await limiter.consume(identity.key, identity.tier);
  if (!decision.allowed) {
    throw new ApiRateLimitedError(
      decision.retryAfterSeconds,
      "Too many library requests. Please retry shortly.",
    );
  }
}

/**
 * Resolves the verified authenticated user and cookie-scoped RLS Supabase client.
 * Never falls back to guest mode and never uses service_role.
 */
async function requireAuthenticatedLibraryContext(): Promise<{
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

async function parseMediaKeyForDelete(
  request: Request,
): Promise<{ readonly tmdbId: number; readonly mediaType: "movie" | "tv" }> {
  const url = new URL(request.url);
  const queryEntries: Record<string, string> = {};
  url.searchParams.forEach((value, key) => {
    queryEntries[key] = value;
  });

  if (Object.keys(queryEntries).length > 0) {
    return mediaItemKeyQuerySchema.parse(queryEntries);
  }

  if (request.headers.get("content-type")) {
    const rawBody = await readBoundedJsonBody(request);
    return mediaItemKeyBodySchema.parse(rawBody);
  }

  throw new ApiBadRequestError(
    "Missing required query parameters tmdbId and mediaType.",
  );
}

// ------------------------------------------------------------------------------
// Profile Handlers
// ------------------------------------------------------------------------------

export async function handleLibraryProfileGet(
  options: HandleLibraryOptions = {},
): Promise<NextResponse> {
  try {
    const { user, supabase } = await requireAuthenticatedLibraryContext();
    await enforceAuthenticatedLibraryRateLimit(
      user.id,
      options.rateLimiter ?? defaultLibraryReadRateLimiter,
    );
    const row = await fetchUserProfile(supabase, user.id);

    const response = libraryProfileResponseSchema.parse({
      profileExists: row !== null,
      username: row?.username ?? null,
      preferences: mapProfileRowToUserPreferences(row),
    });

    return buildPrivateJsonResponse(response);
  } catch (error) {
    return mapApiErrorToNextResponse(error, {
      route: "/api/library/profile",
      privateNoStore: true,
      varyByCookie: true,
    });
  }
}

export async function handleLibraryProfilePatch(
  request: Request,
  options: HandleLibraryOptions = {},
): Promise<NextResponse> {
  try {
    validateMutationOriginAndHost(request);
    const { user, supabase } = await requireAuthenticatedLibraryContext();
    await enforceAuthenticatedLibraryRateLimit(
      user.id,
      options.rateLimiter ?? defaultLibraryMutationRateLimiter,
    );
    const rawBody = await readBoundedJsonBody(request);
    const parsed = profilePatchRequestSchema.parse(rawBody);

    // Explicitly include ONLY fields present in PATCH so omitted columns remain intact.
    const updates: ProfileTableUpdate = {};
    if (parsed.username !== undefined) {
      updates.username = parsed.username;
    }
    if (parsed.preferredGenres !== undefined) {
      updates.preferred_genres = Array.from(new Set(parsed.preferredGenres));
    }
    if (parsed.preferredLanguages !== undefined) {
      updates.preferred_languages = Array.from(
        new Set(
          parsed.preferredLanguages.map((lang) => lang.trim().toLowerCase()),
        ),
      );
    }
    if (parsed.region !== undefined) {
      updates.region = parsed.region;
    }
    if (parsed.onboardingCompleted !== undefined) {
      updates.onboarding_completed = parsed.onboardingCompleted;
    }

    const savedRow = await updateUserProfile(supabase, user.id, updates);

    const response = libraryProfileResponseSchema.parse({
      profileExists: true,
      username: savedRow.username ?? null,
      preferences: mapProfileRowToUserPreferences(savedRow),
    });

    return buildPrivateJsonResponse(response);
  } catch (error) {
    return mapApiErrorToNextResponse(error, {
      route: "/api/library/profile",
      privateNoStore: true,
      varyByCookie: true,
    });
  }
}

// ------------------------------------------------------------------------------
// Seen History Handlers
// ------------------------------------------------------------------------------

export async function handleLibrarySeenGet(
  request: Request,
  options: HandleLibraryOptions = {},
): Promise<NextResponse> {
  try {
    const { user, supabase } = await requireAuthenticatedLibraryContext();
    await enforceAuthenticatedLibraryRateLimit(
      user.id,
      options.rateLimiter ?? defaultLibraryReadRateLimiter,
    );
    const { page, pageSize } = parseLibraryPaginationParams(
      new URL(request.url),
    );

    const { rows, totalItems } = await fetchSeenMoviesPaginated(
      supabase,
      user.id,
      { page, pageSize },
    );

    const items = mapSeenMovieRowsToEntries(rows);
    const totalPages =
      totalItems === 0 ? 0 : Math.ceil(totalItems / pageSize);

    const response = seenListResponseSchema.parse({
      items,
      pagination: {
        page,
        pageSize,
        totalItems,
        totalPages,
      },
    });

    return buildPrivateJsonResponse(response);
  } catch (error) {
    return mapApiErrorToNextResponse(error, {
      route: "/api/library/seen",
      privateNoStore: true,
      varyByCookie: true,
    });
  }
}

export async function handleLibrarySeenPost(
  request: Request,
  options: HandleLibraryOptions = {},
): Promise<NextResponse> {
  try {
    validateMutationOriginAndHost(request);
    const { user, supabase } = await requireAuthenticatedLibraryContext();
    await enforceAuthenticatedLibraryRateLimit(
      user.id,
      options.rateLimiter ?? defaultLibraryMutationRateLimiter,
    );
    const rawBody = await readBoundedJsonBody(request);
    const parsed = seenUpsertRequestSchema.parse(rawBody);

    const watchedAt = parsed.watchedAt
      ? new Date(Date.parse(parsed.watchedAt)).toISOString()
      : new Date().toISOString();

    const savedRows = await upsertSeenMovies(supabase, [
      {
        user_id: user.id,
        tmdb_id: parsed.tmdbId,
        media_type: parsed.mediaType,
        title: parsed.title,
        poster_path: parsed.posterPath ?? null,
        genre_ids: Array.from(new Set(parsed.genreIds ?? [])),
        overview: parsed.overview ?? null,
        original_language: parsed.originalLanguage || null,
        vote_average: parsed.voteAverage ?? null,
        // Default mark_seen remains neutral consumption (0.00 ML weight), never positive like.
        feedback: parsed.feedback ?? "neutral",
        watched_at: watchedAt,
      },
    ]);

    const firstRow = savedRows[0];
    const mapped = firstRow ? mapSeenMovieRowToEntry(firstRow) : null;
    if (!mapped) {
      throw new Error("Persisted seen entry failed domain mapping validation.");
    }

    const response = seenMutationResponseSchema.parse({ item: mapped });
    return buildPrivateJsonResponse(response);
  } catch (error) {
    return mapApiErrorToNextResponse(error, {
      route: "/api/library/seen",
      privateNoStore: true,
      varyByCookie: true,
    });
  }
}

export async function handleLibrarySeenDelete(
  request: Request,
  options: HandleLibraryOptions = {},
): Promise<NextResponse> {
  try {
    validateMutationOriginAndHost(request);
    const { user, supabase } = await requireAuthenticatedLibraryContext();
    await enforceAuthenticatedLibraryRateLimit(
      user.id,
      options.rateLimiter ?? defaultLibraryMutationRateLimiter,
    );
    const { tmdbId, mediaType } = await parseMediaKeyForDelete(request);

    const deleted = await removeSeenMovie(
      supabase,
      user.id,
      tmdbId,
      mediaType,
    );

    const response = libraryDeleteResponseSchema.parse({
      deleted,
      tmdbId,
      mediaType,
    });
    return buildPrivateJsonResponse(response);
  } catch (error) {
    return mapApiErrorToNextResponse(error, {
      route: "/api/library/seen",
      privateNoStore: true,
      varyByCookie: true,
    });
  }
}

// ------------------------------------------------------------------------------
// Watchlist Handlers
// ------------------------------------------------------------------------------

export async function handleLibraryWatchlistGet(
  request: Request,
  options: HandleLibraryOptions = {},
): Promise<NextResponse> {
  try {
    const { user, supabase } = await requireAuthenticatedLibraryContext();
    await enforceAuthenticatedLibraryRateLimit(
      user.id,
      options.rateLimiter ?? defaultLibraryReadRateLimiter,
    );
    const { page, pageSize } = parseLibraryPaginationParams(
      new URL(request.url),
    );

    const { rows, totalItems } = await fetchWatchlistPaginated(
      supabase,
      user.id,
      { page, pageSize },
    );

    const items = mapWatchlistRowsToEntries(rows);
    const totalPages =
      totalItems === 0 ? 0 : Math.ceil(totalItems / pageSize);

    const response = watchlistListResponseSchema.parse({
      items,
      pagination: {
        page,
        pageSize,
        totalItems,
        totalPages,
      },
    });

    return buildPrivateJsonResponse(response);
  } catch (error) {
    return mapApiErrorToNextResponse(error, {
      route: "/api/library/watchlist",
      privateNoStore: true,
      varyByCookie: true,
    });
  }
}

export async function handleLibraryWatchlistPost(
  request: Request,
  options: HandleLibraryOptions = {},
): Promise<NextResponse> {
  try {
    validateMutationOriginAndHost(request);
    const { user, supabase } = await requireAuthenticatedLibraryContext();
    await enforceAuthenticatedLibraryRateLimit(
      user.id,
      options.rateLimiter ?? defaultLibraryMutationRateLimiter,
    );
    const rawBody = await readBoundedJsonBody(request);
    const parsed = watchlistUpsertRequestSchema.parse(rawBody);

    const addedAt = parsed.addedAt
      ? new Date(Date.parse(parsed.addedAt)).toISOString()
      : new Date().toISOString();

    const savedRows = await upsertWatchlistItems(supabase, [
      {
        user_id: user.id,
        tmdb_id: parsed.tmdbId,
        media_type: parsed.mediaType,
        title: parsed.title,
        poster_path: parsed.posterPath ?? null,
        genre_ids: Array.from(new Set(parsed.genreIds ?? [])),
        added_at: addedAt,
      },
    ]);

    const firstRow = savedRows[0];
    const mapped = firstRow ? mapWatchlistRowToEntry(firstRow) : null;
    if (!mapped) {
      throw new Error(
        "Persisted watchlist entry failed domain mapping validation.",
      );
    }

    const response = watchlistMutationResponseSchema.parse({ item: mapped });
    return buildPrivateJsonResponse(response);
  } catch (error) {
    return mapApiErrorToNextResponse(error, {
      route: "/api/library/watchlist",
      privateNoStore: true,
      varyByCookie: true,
    });
  }
}

export async function handleLibraryWatchlistDelete(
  request: Request,
  options: HandleLibraryOptions = {},
): Promise<NextResponse> {
  try {
    validateMutationOriginAndHost(request);
    const { user, supabase } = await requireAuthenticatedLibraryContext();
    await enforceAuthenticatedLibraryRateLimit(
      user.id,
      options.rateLimiter ?? defaultLibraryMutationRateLimiter,
    );
    const { tmdbId, mediaType } = await parseMediaKeyForDelete(request);

    const deleted = await removeWatchlistItem(
      supabase,
      user.id,
      tmdbId,
      mediaType,
    );

    const response = libraryDeleteResponseSchema.parse({
      deleted,
      tmdbId,
      mediaType,
    });
    return buildPrivateJsonResponse(response);
  } catch (error) {
    return mapApiErrorToNextResponse(error, {
      route: "/api/library/watchlist",
      privateNoStore: true,
      varyByCookie: true,
    });
  }
}
