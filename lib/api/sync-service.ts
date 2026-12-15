import "server-only";

import type { User } from "@supabase/supabase-js";
import { NextResponse } from "next/server";
import {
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
  MAX_PREFERRED_LANGUAGES,
  MAX_RECOMMENDATION_GENRE_IDS,
} from "@/lib/api/recommendations-contract";
import {
  type CollectionSyncOutcome,
  type LibrarySyncRequest,
  librarySyncRequestSchema,
  librarySyncResponseSchema,
  type ProfileSyncOutcome,
  type SyncFailedEntry,
  type SyncProfilePayload,
} from "@/lib/api/sync-contract";
import { SupabaseNotConfiguredError } from "@/lib/env";
import {
  DEFAULT_USER_PREFERENCES,
  mapProfileRowToUserPreferences,
} from "@/lib/supabase/mappers";
import {
  fetchSeenMoviesForTmdbIds,
  fetchUserProfile,
  fetchWatchlistForTmdbIds,
  updateUserProfile,
  upsertSeenMovies,
  upsertWatchlistItems,
  type UserScopedSupabaseClient,
} from "@/lib/supabase/queries";
import {
  createSupabaseServerClient,
  getAuthenticatedUser,
} from "@/lib/supabase/server";
import type {
  ProfileTableRow,
  SeenMovieTableInsert,
  SeenMovieTableRow,
  WatchlistTableInsert,
  WatchlistTableRow,
} from "@/lib/supabase/types";
import type { FeedbackType, MediaType } from "@/types/media";

/**
 * Dedicated sliding-window limiter for authenticated guest-to-cloud sync chunks
 * so multi-chunk synchronization does not starve normal library reads/writes.
 */
export const defaultSyncRateLimiter = createEndpointRateLimiter({
  namespace: "library_sync",
  authenticated: {
    maxRequests: 30,
    windowMs: 60_000,
  },
});

export interface HandleLibrarySyncPostOptions {
  readonly rateLimiter?: RateLimitStore;
  readonly now?: () => number;
}

async function requireAuthenticatedSyncContext(): Promise<{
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

function dedupePositiveInts(
  first: readonly number[],
  second: readonly number[],
  maxItems: number,
): number[] {
  const seen = new Set<number>();
  const result: number[] = [];

  for (const list of [first, second]) {
    for (const id of list) {
      if (Number.isInteger(id) && id > 0 && !seen.has(id)) {
        seen.add(id);
        result.push(id);
        if (result.length >= maxItems) {
          return result;
        }
      }
    }
  }

  return result;
}

function dedupeLanguageCodes(
  first: readonly string[],
  second: readonly string[],
  maxItems: number,
): string[] {
  const seen = new Set<string>();
  const result: string[] = [];

  for (const list of [first, second]) {
    for (const raw of list) {
      const normalized = raw.trim().toLowerCase();
      if (
        normalized.length >= 2 &&
        normalized.length <= 16 &&
        normalized !== "all" &&
        !seen.has(normalized)
      ) {
        seen.add(normalized);
        result.push(normalized);
        if (result.length >= maxItems) {
          return result;
        }
      }
    }
  }

  return result;
}

function arraysEqual<T>(a: readonly T[], b: readonly T[]): boolean {
  if (a.length !== b.length) {
    return false;
  }
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) {
      return false;
    }
  }
  return true;
}

function toMutablePreferences(row: ProfileTableRow) {
  const mapped = mapProfileRowToUserPreferences(row);
  return {
    preferredGenres: [...mapped.preferredGenres],
    preferredLanguages: [...mapped.preferredLanguages],
    region: mapped.region,
    onboardingCompleted: mapped.onboardingCompleted,
  };
}

function compositeMediaKey(mediaType: MediaType, tmdbId: number): string {
  return `${mediaType}:${tmdbId}`;
}

function toFailedEntries(
  items: ReadonlyArray<{ readonly tmdbId: number; readonly mediaType: MediaType }>,
): SyncFailedEntry[] {
  return items.map((item) => ({
    tmdbId: item.tmdbId,
    mediaType: item.mediaType,
  }));
}

async function syncProfileCategory(
  supabase: UserScopedSupabaseClient,
  userId: string,
  guestProfile: SyncProfilePayload | undefined,
  nowMs: number,
): Promise<ProfileSyncOutcome> {
  if (!guestProfile) {
    return {
      status: "skipped",
      attempted: false,
      updated: false,
    };
  }

  try {
    const existing: ProfileTableRow | null = await fetchUserProfile(
      supabase,
      userId,
    );

    const existingGenres = existing?.preferred_genres ?? [];
    const mergedGenres = dedupePositiveInts(
      existingGenres,
      guestProfile.preferredGenres ?? [],
      MAX_RECOMMENDATION_GENRE_IDS,
    );

    const existingLanguages = existing?.preferred_languages ?? [];
    const mergedLanguages = dedupeLanguageCodes(
      existingLanguages,
      guestProfile.preferredLanguages ?? [],
      MAX_PREFERRED_LANGUAGES,
    );

    const mergedOnboardingCompleted = Boolean(
      (existing?.onboarding_completed ?? false) ||
        (guestProfile.onboardingCompleted ?? false),
    );

    const mergedRegion =
      existing === null
        ? (guestProfile.region ?? DEFAULT_USER_PREFERENCES.region)
        : !existing.onboarding_completed &&
            guestProfile.onboardingCompleted === true &&
            guestProfile.region !== undefined
          ? guestProfile.region
          : existing.region;

    const existingUsername =
      existing?.username && existing.username.trim().length > 0
        ? existing.username
        : null;
    const guestUsername =
      guestProfile.username && guestProfile.username.trim().length > 0
        ? guestProfile.username.trim()
        : null;
    const mergedUsername = existingUsername ?? guestUsername;

    const needsWrite =
      existing === null ||
      !arraysEqual(existingGenres, mergedGenres) ||
      !arraysEqual(
        dedupeLanguageCodes(existingLanguages, [], MAX_PREFERRED_LANGUAGES),
        mergedLanguages,
      ) ||
      existing.region !== mergedRegion ||
      existing.onboarding_completed !== mergedOnboardingCompleted ||
      (existing.username ?? null) !== mergedUsername;

    if (!needsWrite && existing) {
      return {
        status: "synced",
        attempted: true,
        updated: false,
        username: existing.username,
        preferences: toMutablePreferences(existing),
      };
    }

    const saved = await updateUserProfile(supabase, userId, {
      username: mergedUsername,
      preferred_genres: mergedGenres,
      preferred_languages: mergedLanguages,
      region: mergedRegion,
      onboarding_completed: mergedOnboardingCompleted,
      updated_at: new Date(nowMs).toISOString(),
    });

    return {
      status: "synced",
      attempted: true,
      updated: true,
      username: saved.username,
      preferences: toMutablePreferences(saved),
    };
  } catch {
    return {
      status: "failed",
      attempted: true,
      updated: false,
      error: {
        code: "PROFILE_SYNC_FAILED",
        message: "Unable to synchronize profile preferences.",
      },
    };
  }
}

type SeenInputItem = NonNullable<LibrarySyncRequest["seen"]>[number];

function resolveSeenConflict(
  userId: string,
  guest: SeenInputItem,
  cloud: SeenMovieTableRow | undefined,
  nowIso: string,
): {
  readonly action: "insert" | "update" | "preserve_cloud";
  readonly row?: SeenMovieTableInsert;
} {
  const guestGenreIds = dedupePositiveInts(
    guest.genreIds ?? [],
    [],
    MAX_RECOMMENDATION_GENRE_IDS,
  );
  const guestFeedback: FeedbackType = guest.feedback ?? "neutral";
  const guestWatchedIso = guest.watchedAt ?? nowIso;
  const guestMs = Date.parse(guestWatchedIso);
  const guestPoster = guest.posterPath ?? null;
  const guestOverview = guest.overview ?? "";
  const guestLang = guest.originalLanguage ?? "";
  const guestVote = guest.voteAverage ?? 0;

  if (!cloud) {
    return {
      action: "insert",
      row: {
        user_id: userId,
        tmdb_id: guest.tmdbId,
        media_type: guest.mediaType,
        title: guest.title,
        poster_path: guestPoster,
        genre_ids: guestGenreIds,
        overview: guestOverview,
        original_language: guestLang,
        vote_average: guestVote,
        feedback: guestFeedback,
        watched_at: guestWatchedIso,
      },
    };
  }

  const cloudMs = Date.parse(cloud.watched_at);
  const guestIsStrictlyNewer = !Number.isFinite(cloudMs) || guestMs > cloudMs;
  const timestampsEqual = Number.isFinite(cloudMs) && guestMs === cloudMs;

  let winningFeedback: FeedbackType = cloud.feedback;
  let winningWatchedAt = cloud.watched_at;

  if (guestIsStrictlyNewer) {
    // Newer guest interaction wins, except a neutral mark never silently wipes
    // an already-recorded explicit cloud preference (like/dislike).
    if (guestFeedback !== "neutral" || cloud.feedback === "neutral") {
      winningFeedback = guestFeedback;
      winningWatchedAt = guestWatchedIso;
    } else {
      winningFeedback = cloud.feedback;
      winningWatchedAt = guestWatchedIso;
    }
  } else if (timestampsEqual) {
    if (cloud.feedback === "neutral" && guestFeedback !== "neutral") {
      winningFeedback = guestFeedback;
    }
  }

  const mergedGenres = dedupePositiveInts(
    cloud.genre_ids,
    guestGenreIds,
    MAX_RECOMMENDATION_GENRE_IDS,
  );
  const mergedPoster = cloud.poster_path ?? guestPoster;
  const mergedOverview =
    cloud.overview && cloud.overview.length > 0 ? cloud.overview : guestOverview;
  const mergedLang =
    cloud.original_language && cloud.original_language.length > 0
      ? cloud.original_language
      : guestLang;
  const mergedVote =
    typeof cloud.vote_average === "number" && cloud.vote_average > 0
      ? cloud.vote_average
      : guestVote;

  const hasChanges =
    winningFeedback !== cloud.feedback ||
    winningWatchedAt !== cloud.watched_at ||
    !arraysEqual(cloud.genre_ids, mergedGenres) ||
    cloud.poster_path !== mergedPoster ||
    (cloud.overview ?? "") !== mergedOverview ||
    (cloud.original_language ?? "") !== mergedLang ||
    (cloud.vote_average ?? 0) !== mergedVote;

  if (!hasChanges) {
    return { action: "preserve_cloud" };
  }

  return {
    action: "update",
    row: {
      user_id: userId,
      tmdb_id: guest.tmdbId,
      media_type: guest.mediaType,
      title:
        guestIsStrictlyNewer && guest.title.length > 0
          ? guest.title
          : cloud.title,
      poster_path: mergedPoster,
      genre_ids: mergedGenres,
      overview: mergedOverview,
      original_language: mergedLang,
      vote_average: mergedVote,
      feedback: winningFeedback,
      watched_at: winningWatchedAt,
    },
  };
}

async function syncSeenCategory(
  supabase: UserScopedSupabaseClient,
  userId: string,
  items: readonly SeenInputItem[] | undefined,
  nowMs: number,
): Promise<CollectionSyncOutcome> {
  if (!items || items.length === 0) {
    return {
      status: "skipped",
      submittedCount: 0,
      insertedCount: 0,
      updatedCount: 0,
      preservedCloudCount: 0,
      failedEntries: [],
    };
  }

  const nowIso = new Date(nowMs).toISOString();
  let rowsToUpsert: SeenMovieTableInsert[] = [];
  let pendingFailedList = toFailedEntries(items);

  try {
    const existingRows = await fetchSeenMoviesForTmdbIds(
      supabase,
      userId,
      items.map((item) => item.tmdbId),
    );
    const existingByKey = new Map<string, SeenMovieTableRow>();
    for (const row of existingRows) {
      existingByKey.set(compositeMediaKey(row.media_type, row.tmdb_id), row);
    }

    let plannedInserts = 0;
    let plannedUpdates = 0;
    let preservedCloudCount = 0;
    rowsToUpsert = [];

    for (const item of items) {
      const cloud = existingByKey.get(
        compositeMediaKey(item.mediaType, item.tmdbId),
      );
      const decision = resolveSeenConflict(userId, item, cloud, nowIso);
      if (decision.action === "insert" && decision.row) {
        rowsToUpsert.push(decision.row);
        plannedInserts += 1;
      } else if (decision.action === "update" && decision.row) {
        rowsToUpsert.push(decision.row);
        plannedUpdates += 1;
      } else {
        preservedCloudCount += 1;
      }
    }

    if (rowsToUpsert.length > 0) {
      pendingFailedList = rowsToUpsert.map((row) => ({
        tmdbId: row.tmdb_id,
        mediaType: row.media_type,
      }));
      const savedRows = await upsertSeenMovies(supabase, rowsToUpsert);
      if (savedRows.length !== rowsToUpsert.length) {
        return {
          status: "failed",
          submittedCount: items.length,
          insertedCount: 0,
          updatedCount: 0,
          preservedCloudCount,
          failedEntries: pendingFailedList,
          error: {
            code: "SEEN_SYNC_VERIFICATION_FAILED",
            message:
              "Seen history persistence verification did not match submitted rows.",
          },
        };
      }
    }

    return {
      status: "synced",
      submittedCount: items.length,
      insertedCount: plannedInserts,
      updatedCount: plannedUpdates,
      preservedCloudCount,
      failedEntries: [],
    };
  } catch {
    return {
      status: "failed",
      submittedCount: items.length,
      insertedCount: 0,
      updatedCount: 0,
      preservedCloudCount: 0,
      failedEntries: pendingFailedList,
      error: {
        code: "SEEN_SYNC_FAILED",
        message: "Unable to synchronize seen history entries.",
      },
    };
  }
}

type WatchlistInputItem = NonNullable<LibrarySyncRequest["watchlist"]>[number];

function resolveWatchlistConflict(
  userId: string,
  guest: WatchlistInputItem,
  cloud: WatchlistTableRow | undefined,
  nowIso: string,
): {
  readonly action: "insert" | "update" | "preserve_cloud";
  readonly row?: WatchlistTableInsert;
} {
  const guestGenreIds = dedupePositiveInts(
    guest.genreIds ?? [],
    [],
    MAX_RECOMMENDATION_GENRE_IDS,
  );
  const guestAddedIso = guest.addedAt ?? nowIso;
  const guestMs = Date.parse(guestAddedIso);
  const guestPoster = guest.posterPath ?? null;

  if (!cloud) {
    return {
      action: "insert",
      row: {
        user_id: userId,
        tmdb_id: guest.tmdbId,
        media_type: guest.mediaType,
        title: guest.title,
        poster_path: guestPoster,
        genre_ids: guestGenreIds,
        added_at: guestAddedIso,
      },
    };
  }

  const cloudMs = Date.parse(cloud.added_at);
  const guestIsStrictlyNewer = !Number.isFinite(cloudMs) || guestMs > cloudMs;

  const winningAddedAt = guestIsStrictlyNewer ? guestAddedIso : cloud.added_at;
  const mergedGenres = dedupePositiveInts(
    cloud.genre_ids,
    guestGenreIds,
    MAX_RECOMMENDATION_GENRE_IDS,
  );
  const mergedPoster = cloud.poster_path ?? guestPoster;
  const winningTitle =
    guestIsStrictlyNewer && guest.title.length > 0 ? guest.title : cloud.title;

  const hasChanges =
    winningAddedAt !== cloud.added_at ||
    !arraysEqual(cloud.genre_ids, mergedGenres) ||
    cloud.poster_path !== mergedPoster ||
    winningTitle !== cloud.title;

  if (!hasChanges) {
    return { action: "preserve_cloud" };
  }

  return {
    action: "update",
    row: {
      user_id: userId,
      tmdb_id: guest.tmdbId,
      media_type: guest.mediaType,
      title: winningTitle,
      poster_path: mergedPoster,
      genre_ids: mergedGenres,
      added_at: winningAddedAt,
    },
  };
}

async function syncWatchlistCategory(
  supabase: UserScopedSupabaseClient,
  userId: string,
  items: readonly WatchlistInputItem[] | undefined,
  nowMs: number,
): Promise<CollectionSyncOutcome> {
  if (!items || items.length === 0) {
    return {
      status: "skipped",
      submittedCount: 0,
      insertedCount: 0,
      updatedCount: 0,
      preservedCloudCount: 0,
      failedEntries: [],
    };
  }

  const nowIso = new Date(nowMs).toISOString();
  let rowsToUpsert: WatchlistTableInsert[] = [];
  let pendingFailedList = toFailedEntries(items);

  try {
    const existingRows = await fetchWatchlistForTmdbIds(
      supabase,
      userId,
      items.map((item) => item.tmdbId),
    );
    const existingByKey = new Map<string, WatchlistTableRow>();
    for (const row of existingRows) {
      existingByKey.set(compositeMediaKey(row.media_type, row.tmdb_id), row);
    }

    let plannedInserts = 0;
    let plannedUpdates = 0;
    let preservedCloudCount = 0;
    rowsToUpsert = [];

    for (const item of items) {
      const cloud = existingByKey.get(
        compositeMediaKey(item.mediaType, item.tmdbId),
      );
      const decision = resolveWatchlistConflict(userId, item, cloud, nowIso);
      if (decision.action === "insert" && decision.row) {
        rowsToUpsert.push(decision.row);
        plannedInserts += 1;
      } else if (decision.action === "update" && decision.row) {
        rowsToUpsert.push(decision.row);
        plannedUpdates += 1;
      } else {
        preservedCloudCount += 1;
      }
    }

    if (rowsToUpsert.length > 0) {
      pendingFailedList = rowsToUpsert.map((row) => ({
        tmdbId: row.tmdb_id,
        mediaType: row.media_type,
      }));
      const savedRows = await upsertWatchlistItems(supabase, rowsToUpsert);
      if (savedRows.length !== rowsToUpsert.length) {
        return {
          status: "failed",
          submittedCount: items.length,
          insertedCount: 0,
          updatedCount: 0,
          preservedCloudCount,
          failedEntries: pendingFailedList,
          error: {
            code: "WATCHLIST_SYNC_VERIFICATION_FAILED",
            message:
              "Watchlist persistence verification did not match submitted rows.",
          },
        };
      }
    }

    return {
      status: "synced",
      submittedCount: items.length,
      insertedCount: plannedInserts,
      updatedCount: plannedUpdates,
      preservedCloudCount,
      failedEntries: [],
    };
  } catch {
    return {
      status: "failed",
      submittedCount: items.length,
      insertedCount: 0,
      updatedCount: 0,
      preservedCloudCount: 0,
      failedEntries: pendingFailedList,
      error: {
        code: "WATCHLIST_SYNC_FAILED",
        message: "Unable to synchronize watchlist entries.",
      },
    };
  }
}

/**
 * Authenticated guest-to-cloud synchronization handler (`POST /api/library/sync`).
 *
 * Security & data integrity guarantees:
 * - Enforces verified cookie-based Supabase authentication (`401` when unauthenticated)
 * - Uses RLS-scoped cookie client (`auth.uid() = user_id`), never `service_role`
 * - Enforces `application/json`, 128 KiB bounded body size, and strict Zod schema
 * - Enforces dedicated authenticated sliding-window rate limits
 * - Never deletes cloud-only user records and never creates implicit ML events
 * - Reports independent category status and returns `500` if all attempted categories fail
 */
export async function handleLibrarySyncPost(
  request: Request,
  options: HandleLibrarySyncPostOptions = {},
): Promise<NextResponse> {
  try {
    validateMutationOriginAndHost(request);
    const now = options.now ?? (() => Date.now());

    // 1. Require verified Supabase authentication & cookie-scoped RLS client
    const { user, supabase } = await requireAuthenticatedSyncContext();

    // 2. Enforce dedicated authenticated rate limit before body parsing or validation
    const rateLimiter = options.rateLimiter ?? defaultSyncRateLimiter;
    const identity = resolveRateLimitIdentity({
      authenticatedUserId: user.id,
    });
    const decision = await rateLimiter.consume(identity.key, identity.tier);
    if (!decision.allowed) {
      throw new ApiRateLimitedError(decision.retryAfterSeconds);
    }

    // 3. Enforce content-type, 128 KiB size cap, and strict request schema
    const rawBody = await readBoundedJsonBody(request);
    const parsedRequest = librarySyncRequestSchema.parse(rawBody);

    const nowMs = now();

    // 4. Synchronize each requested category independently using deterministic merge rules
    const profileOutcome = await syncProfileCategory(
      supabase,
      user.id,
      parsedRequest.profile,
      nowMs,
    );
    const seenOutcome = await syncSeenCategory(
      supabase,
      user.id,
      parsedRequest.seen,
      nowMs,
    );
    const watchlistOutcome = await syncWatchlistCategory(
      supabase,
      user.id,
      parsedRequest.watchlist,
      nowMs,
    );

    const attemptedStatuses = [
      profileOutcome.attempted ? profileOutcome.status : "skipped",
      seenOutcome.submittedCount > 0 ? seenOutcome.status : "skipped",
      watchlistOutcome.submittedCount > 0 ? watchlistOutcome.status : "skipped",
    ].filter((s) => s !== "skipped");

    const failedCount = attemptedStatuses.filter((s) => s === "failed").length;

    // Never claim 2xx success if every attempted category failed
    if (attemptedStatuses.length > 0 && failedCount === attemptedStatuses.length) {
      return NextResponse.json(
        {
          error: {
            code: "SYNC_FAILED",
            message:
              "Unable to synchronize guest library data. Existing guest data should be retained and retried safely.",
            retryable: true,
          },
          batchId: parsedRequest.batchId ?? null,
          profile: profileOutcome,
          seen: seenOutcome,
          watchlist: watchlistOutcome,
        },
        {
          status: 500,
          headers: PRIVATE_API_SECURITY_HEADERS,
        },
      );
    }

    const overallStatus = failedCount > 0 ? "partial" : "synced";
    const payload = librarySyncResponseSchema.parse({
      batchId: parsedRequest.batchId ?? null,
      overallStatus,
      profile: profileOutcome,
      seen: seenOutcome,
      watchlist: watchlistOutcome,
    });

    return NextResponse.json(payload, {
      status: overallStatus === "partial" ? 207 : 200,
      headers: PRIVATE_API_SECURITY_HEADERS,
    });
  } catch (error) {
    return mapApiErrorToNextResponse(error, {
      route: "POST /api/library/sync",
      privateNoStore: true,
      varyByCookie: true,
    });
  }
}
