import {
  libraryProfileResponseSchema,
  MAX_LIBRARY_PAGE,
  seenListResponseSchema,
  watchlistListResponseSchema,
} from "@/lib/api/library-contract";
import {
  MAX_PREFERRED_LANGUAGES,
  MAX_RECOMMENDATION_GENRE_IDS,
} from "@/lib/api/recommendations-contract";
import {
  type LibrarySyncRequest,
  librarySyncResponseSchema,
  MAX_SYNC_PAYLOAD_BYTES,
  MAX_SYNC_SEEN_ITEMS,
  MAX_SYNC_WATCHLIST_ITEMS,
} from "@/lib/api/sync-contract";
import {
  clearGuestLibraryStorage,
  clearGuestSyncCheckpoint,
  createEmptyGuestLibraryStorage,
  type GuestLibraryEnvelope,
  type GuestSyncCheckpoint,
  hasPendingGuestPreferences,
  readGuestLibrarySnapshot,
  readGuestSyncCheckpoint,
  resolveBrowserStorage,
  type StorageLike,
  writeGuestLibraryData,
  writeGuestSyncCheckpoint,
} from "@/lib/guest/library-storage";
import { MAX_LIBRARY_PAGE_SIZE } from "@/lib/supabase/queries";
import type {
  SeenMediaEntry,
  UserPreferences,
  WatchlistEntry,
} from "@/types/media";

export const DEFAULT_SYNC_ITEMS_PER_CHUNK = 50;
export const DEFAULT_SYNC_CHUNK_MAX_BYTES = 96 * 1024; // 96 KiB (safely below 128 KiB limit)
export const DEFAULT_VERIFICATION_PAGE_SIZE = MAX_LIBRARY_PAGE_SIZE;
export const DEFAULT_MAX_VERIFICATION_PAGES = 100;

export type FetchLike = (
  input: RequestInfo | URL,
  init?: RequestInit,
) => Promise<Response>;

export interface SyncGuestLibraryOptions {
  readonly userId: string;
  readonly storage?: StorageLike | null;
  readonly fetchFn?: FetchLike;
  readonly maxItemsPerChunk?: number;
  readonly maxChunkBytes?: number;
  readonly verificationPageSize?: number;
  readonly maxVerificationPages?: number;
  readonly now?: () => number;
}

export interface GuestSyncRunResult {
  readonly status:
    | "no_pending_data"
    | "synced"
    | "partial"
    | "failed"
    | "verification_failed"
    | "unavailable";
  readonly chunksAttempted: number;
  readonly chunksSucceeded: number;
  readonly profileSynced: boolean;
  readonly syncedSeenCount: number;
  readonly syncedWatchlistCount: number;
  readonly remainingSeenCount: number;
  readonly remainingWatchlistCount: number;
  readonly verificationPassed: boolean;
  readonly clearedGuestStorage: boolean;
  readonly preservedMidSyncChanges: boolean;
  readonly errorMessage: string | null;
}

const utf8Encoder = new TextEncoder();

function measureJsonByteLength(value: unknown): number {
  return utf8Encoder.encode(JSON.stringify(value)).byteLength;
}

function compositeMediaKey(
  mediaType: "movie" | "tv",
  tmdbId: number,
): string {
  return `${mediaType}:${tmdbId}`;
}

function numberArraysEqual(
  a: readonly number[],
  b: readonly number[],
): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function stringArraysEqual(
  a: readonly string[],
  b: readonly string[],
): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function seenEntriesEqual(a: SeenMediaEntry, b: SeenMediaEntry): boolean {
  return (
    a.tmdbId === b.tmdbId &&
    a.mediaType === b.mediaType &&
    a.title === b.title &&
    a.posterPath === b.posterPath &&
    a.overview === b.overview &&
    a.originalLanguage === b.originalLanguage &&
    a.voteAverage === b.voteAverage &&
    a.feedback === b.feedback &&
    a.watchedAt === b.watchedAt &&
    numberArraysEqual(a.genreIds, b.genreIds)
  );
}

function watchlistEntriesEqual(a: WatchlistEntry, b: WatchlistEntry): boolean {
  return (
    a.tmdbId === b.tmdbId &&
    a.mediaType === b.mediaType &&
    a.title === b.title &&
    a.posterPath === b.posterPath &&
    a.addedAt === b.addedAt &&
    numberArraysEqual(a.genreIds, b.genreIds)
  );
}

function preferencesEqual(a: UserPreferences, b: UserPreferences): boolean {
  return (
    a.region === b.region &&
    a.onboardingCompleted === b.onboardingCompleted &&
    numberArraysEqual(a.preferredGenres, b.preferredGenres) &&
    stringArraysEqual(a.preferredLanguages, b.preferredLanguages)
  );
}

function toSeenSyncPayloadItem(
  entry: SeenMediaEntry,
): NonNullable<LibrarySyncRequest["seen"]>[number] {
  return {
    tmdbId: entry.tmdbId,
    mediaType: entry.mediaType,
    title: entry.title,
    posterPath: entry.posterPath,
    genreIds: [...entry.genreIds],
    overview: entry.overview,
    originalLanguage: entry.originalLanguage || undefined,
    voteAverage: entry.voteAverage,
    feedback: entry.feedback,
    watchedAt: entry.watchedAt,
  };
}

function toWatchlistSyncPayloadItem(
  entry: WatchlistEntry,
): NonNullable<LibrarySyncRequest["watchlist"]>[number] {
  return {
    tmdbId: entry.tmdbId,
    mediaType: entry.mediaType,
    title: entry.title,
    posterPath: entry.posterPath,
    genreIds: [...entry.genreIds],
    addedAt: entry.addedAt,
  };
}

function toProfileSyncPayload(
  prefs: UserPreferences,
): NonNullable<LibrarySyncRequest["profile"]> {
  return {
    preferredGenres: [...prefs.preferredGenres],
    preferredLanguages: [...prefs.preferredLanguages],
    region: prefs.region,
    onboardingCompleted: prefs.onboardingCompleted,
  };
}

export interface PlannedSyncChunk {
  readonly batchId: string;
  readonly profile: UserPreferences | null;
  readonly seen: readonly SeenMediaEntry[];
  readonly watchlist: readonly WatchlistEntry[];
  readonly payload: LibrarySyncRequest;
}

/**
 * Splits pending profile, seen, and watchlist items into bounded chunks
 * respecting both item count caps (`<= 100`) and serialized UTF-8 byte cap (`< 128 KiB`).
 */
export function buildBoundedSyncChunks(
  pendingProfile: UserPreferences | null,
  pendingSeen: readonly SeenMediaEntry[],
  pendingWatchlist: readonly WatchlistEntry[],
  options: {
    readonly maxItemsPerChunk?: number;
    readonly maxChunkBytes?: number;
    readonly batchPrefix?: string;
  } = {},
): PlannedSyncChunk[] {
  const maxItems = Math.max(
    1,
    Math.min(
      Math.min(MAX_SYNC_SEEN_ITEMS, MAX_SYNC_WATCHLIST_ITEMS),
      options.maxItemsPerChunk ?? DEFAULT_SYNC_ITEMS_PER_CHUNK,
    ),
  );
  const maxBytes = Math.max(
    4096,
    Math.min(
      MAX_SYNC_PAYLOAD_BYTES - 1024,
      options.maxChunkBytes ?? DEFAULT_SYNC_CHUNK_MAX_BYTES,
    ),
  );
  const batchPrefix = options.batchPrefix ?? "sync";

  const chunks: PlannedSyncChunk[] = [];
  let includeProfile = pendingProfile;
  let seenCursor = 0;
  let watchlistCursor = 0;
  let chunkIndex = 1;

  while (
    includeProfile !== null ||
    seenCursor < pendingSeen.length ||
    watchlistCursor < pendingWatchlist.length
  ) {
    const batchId = `${batchPrefix}-${chunkIndex}`;
    let chunkProfile: UserPreferences | null = includeProfile;
    const chunkSeen: SeenMediaEntry[] = [];
    const chunkWatchlist: WatchlistEntry[] = [];

    const buildCandidate = (): LibrarySyncRequest => ({
      batchId,
      ...(chunkProfile ? { profile: toProfileSyncPayload(chunkProfile) } : {}),
      ...(chunkSeen.length > 0
        ? { seen: chunkSeen.map(toSeenSyncPayloadItem) }
        : {}),
      ...(chunkWatchlist.length > 0
        ? { watchlist: chunkWatchlist.map(toWatchlistSyncPayloadItem) }
        : {}),
    });

    if (chunkProfile !== null) {
      includeProfile = null;
    }

    while (
      seenCursor < pendingSeen.length &&
      chunkSeen.length + chunkWatchlist.length < maxItems
    ) {
      const nextSeen = pendingSeen[seenCursor];
      if (!nextSeen) {
        seenCursor += 1;
        continue;
      }
      chunkSeen.push(nextSeen);
      const bytes = measureJsonByteLength(buildCandidate());
      if (bytes > maxBytes) {
        chunkSeen.pop();
        if (
          chunkProfile === null &&
          chunkSeen.length === 0 &&
          chunkWatchlist.length === 0
        ) {
          chunkSeen.push(nextSeen);
          seenCursor += 1;
        }
        break;
      }
      seenCursor += 1;
    }

    while (
      watchlistCursor < pendingWatchlist.length &&
      chunkSeen.length + chunkWatchlist.length < maxItems
    ) {
      const nextWatchlist = pendingWatchlist[watchlistCursor];
      if (!nextWatchlist) {
        watchlistCursor += 1;
        continue;
      }
      chunkWatchlist.push(nextWatchlist);
      const bytes = measureJsonByteLength(buildCandidate());
      if (bytes > maxBytes) {
        chunkWatchlist.pop();
        if (
          chunkProfile === null &&
          chunkSeen.length === 0 &&
          chunkWatchlist.length === 0
        ) {
          chunkWatchlist.push(nextWatchlist);
          watchlistCursor += 1;
        }
        break;
      }
      watchlistCursor += 1;
    }

    if (
      chunkProfile === null &&
      chunkSeen.length === 0 &&
      chunkWatchlist.length === 0
    ) {
      break;
    }

    chunks.push({
      batchId,
      profile: chunkProfile,
      seen: chunkSeen,
      watchlist: chunkWatchlist,
      payload: buildCandidate(),
    });
    chunkProfile = null;
    chunkIndex += 1;
  }

  return chunks;
}

function initializeOrResumeCheckpoint(
  userId: string,
  snapshot: GuestLibraryEnvelope,
  existingCheckpoint: GuestSyncCheckpoint | null,
  nowIso: string,
): GuestSyncCheckpoint | null {
  const guestData = snapshot.data;

  // Discard stale checkpoint belonging to a different authenticated account.
  if (existingCheckpoint && existingCheckpoint.userId === userId) {
    const pendingSeenByKey = new Map<string, SeenMediaEntry>();
    for (const item of existingCheckpoint.pendingSeen) {
      pendingSeenByKey.set(compositeMediaKey(item.mediaType, item.tmdbId), item);
    }
    const verifiedSeenKeySet = new Set(
      existingCheckpoint.verification.verifiedSeenKeys,
    );
    let seenDirty = false;
    for (const item of guestData.seen) {
      const key = compositeMediaKey(item.mediaType, item.tmdbId);
      const syncedSnapshot = existingCheckpoint.syncedSeenEntries[key];
      if (!syncedSnapshot || !seenEntriesEqual(item, syncedSnapshot)) {
        pendingSeenByKey.set(key, item);
        verifiedSeenKeySet.delete(key);
        seenDirty = true;
      }
    }

    const pendingWatchlistByKey = new Map<string, WatchlistEntry>();
    for (const item of existingCheckpoint.pendingWatchlist) {
      pendingWatchlistByKey.set(
        compositeMediaKey(item.mediaType, item.tmdbId),
        item,
      );
    }
    const verifiedWatchlistKeySet = new Set(
      existingCheckpoint.verification.verifiedWatchlistKeys,
    );
    let watchlistDirty = false;
    for (const item of guestData.watchlist) {
      const key = compositeMediaKey(item.mediaType, item.tmdbId);
      const syncedSnapshot = existingCheckpoint.syncedWatchlistEntries[key];
      if (!syncedSnapshot || !watchlistEntriesEqual(item, syncedSnapshot)) {
        pendingWatchlistByKey.set(key, item);
        verifiedWatchlistKeySet.delete(key);
        watchlistDirty = true;
      }
    }

    const prefsChangedSinceBase =
      snapshot.prefsRevision > existingCheckpoint.basePrefsRevision &&
      hasPendingGuestPreferences(guestData.prefs) &&
      (!existingCheckpoint.syncedProfileSnapshot ||
        !preferencesEqual(
          guestData.prefs,
          existingCheckpoint.syncedProfileSnapshot,
        ));

    const pendingProfile =
      existingCheckpoint.pendingProfile ??
      (!existingCheckpoint.syncedProfile &&
      hasPendingGuestPreferences(guestData.prefs)
        ? guestData.prefs
        : prefsChangedSinceBase
          ? guestData.prefs
          : null);

    if (
      pendingProfile === null &&
      pendingSeenByKey.size === 0 &&
      pendingWatchlistByKey.size === 0 &&
      !existingCheckpoint.syncedProfile &&
      existingCheckpoint.syncedSeenCount === 0 &&
      existingCheckpoint.syncedWatchlistCount === 0
    ) {
      return null;
    }

    return {
      ...existingCheckpoint,
      pendingProfile,
      pendingSeen: Array.from(pendingSeenByKey.values()),
      pendingWatchlist: Array.from(pendingWatchlistByKey.values()),
      verification: {
        profileVerified:
          pendingProfile !== null
            ? false
            : existingCheckpoint.verification.profileVerified,
        seenVerified:
          seenDirty || pendingSeenByKey.size > 0
            ? false
            : existingCheckpoint.verification.seenVerified,
        watchlistVerified:
          watchlistDirty || pendingWatchlistByKey.size > 0
            ? false
            : existingCheckpoint.verification.watchlistVerified,
        verifiedSeenKeys: Array.from(verifiedSeenKeySet),
        verifiedWatchlistKeys: Array.from(verifiedWatchlistKeySet),
      },
      lastError: null,
    };
  }

  const shouldSyncProfile = hasPendingGuestPreferences(guestData.prefs);
  if (
    !shouldSyncProfile &&
    guestData.seen.length === 0 &&
    guestData.watchlist.length === 0
  ) {
    return null;
  }

  return {
    version: 1,
    userId,
    startedAt: nowIso,
    baseRevision: snapshot.revision,
    basePrefsRevision: snapshot.prefsRevision,
    pendingProfile: shouldSyncProfile ? guestData.prefs : null,
    syncedProfileSnapshot: null,
    expectedMergedProfile: null,
    pendingSeen: [...guestData.seen],
    pendingWatchlist: [...guestData.watchlist],
    syncedSeenEntries: {},
    syncedWatchlistEntries: {},
    syncedSeenCount: 0,
    syncedWatchlistCount: 0,
    syncedProfile: false,
    verification: {
      profileVerified: false,
      seenVerified: false,
      watchlistVerified: false,
      verifiedSeenKeys: [],
      verifiedWatchlistKeys: [],
    },
    lastError: null,
  };
}

function cloudProfileMatchesExpectations(
  cloudPrefs: UserPreferences,
  guestOrMerged: UserPreferences,
  hasAuthoritativeMergedRegion: boolean,
): boolean {
  const cloudGenreSet = new Set(cloudPrefs.preferredGenres);
  for (const genreId of guestOrMerged.preferredGenres.slice(
    0,
    MAX_RECOMMENDATION_GENRE_IDS,
  )) {
    if (!cloudGenreSet.has(genreId)) {
      return false;
    }
  }

  const cloudLanguageSet = new Set(
    cloudPrefs.preferredLanguages.map((code) => code.trim().toLowerCase()),
  );
  for (const rawLang of guestOrMerged.preferredLanguages.slice(
    0,
    MAX_PREFERRED_LANGUAGES,
  )) {
    const normalized = rawLang.trim().toLowerCase();
    if (
      normalized.length >= 2 &&
      normalized !== "all" &&
      !cloudLanguageSet.has(normalized)
    ) {
      return false;
    }
  }

  if (guestOrMerged.onboardingCompleted && !cloudPrefs.onboardingCompleted) {
    return false;
  }

  if (
    hasAuthoritativeMergedRegion &&
    cloudPrefs.region !== guestOrMerged.region
  ) {
    return false;
  }

  return true;
}

function seenEntrySatisfiesSyncInvariants(
  guest: SeenMediaEntry,
  cloud: {
    readonly tmdbId: number;
    readonly mediaType: "movie" | "tv";
    readonly title: string;
    readonly posterPath: string | null;
    readonly genreIds: readonly number[];
    readonly overview: string;
    readonly originalLanguage: string;
    readonly voteAverage: number;
    readonly feedback: "like" | "neutral" | "dislike";
    readonly watchedAt: string;
  },
): boolean {
  if (cloud.title.trim().length === 0) {
    return false;
  }

  const guestMs = Date.parse(guest.watchedAt);
  const cloudMs = Date.parse(cloud.watchedAt);
  if (
    !Number.isFinite(cloudMs) ||
    (Number.isFinite(guestMs) && cloudMs < guestMs)
  ) {
    return false;
  }

  // At equal timestamp, explicit guest like/dislike must never be downgraded to neutral.
  if (
    Number.isFinite(guestMs) &&
    cloudMs === guestMs &&
    guest.feedback !== "neutral" &&
    cloud.feedback === "neutral"
  ) {
    return false;
  }

  // Metadata enrichment invariants from sync-service conflict resolution:
  if (guest.posterPath !== null && cloud.posterPath === null) {
    return false;
  }
  if (guest.overview.trim().length > 0 && cloud.overview.trim().length === 0) {
    return false;
  }
  if (
    guest.originalLanguage.trim().length > 0 &&
    cloud.originalLanguage.trim().length === 0
  ) {
    return false;
  }
  if (guest.voteAverage > 0 && cloud.voteAverage <= 0) {
    return false;
  }
  if (
    guest.genreIds.length > 0 &&
    cloud.genreIds.length < MAX_RECOMMENDATION_GENRE_IDS
  ) {
    const cloudGenres = new Set(cloud.genreIds);
    for (const genreId of guest.genreIds.slice(0, MAX_RECOMMENDATION_GENRE_IDS)) {
      if (!cloudGenres.has(genreId)) {
        return false;
      }
    }
  }

  return true;
}

function watchlistEntrySatisfiesSyncInvariants(
  guest: WatchlistEntry,
  cloud: {
    readonly tmdbId: number;
    readonly mediaType: "movie" | "tv";
    readonly title: string;
    readonly posterPath: string | null;
    readonly genreIds: readonly number[];
    readonly addedAt: string;
  },
): boolean {
  if (cloud.title.trim().length === 0) {
    return false;
  }

  const guestMs = Date.parse(guest.addedAt);
  const cloudMs = Date.parse(cloud.addedAt);
  if (
    !Number.isFinite(cloudMs) ||
    (Number.isFinite(guestMs) && cloudMs < guestMs)
  ) {
    return false;
  }

  if (guest.posterPath !== null && cloud.posterPath === null) {
    return false;
  }

  if (
    guest.genreIds.length > 0 &&
    cloud.genreIds.length < MAX_RECOMMENDATION_GENRE_IDS
  ) {
    const cloudGenres = new Set(cloud.genreIds);
    for (const genreId of guest.genreIds.slice(0, MAX_RECOMMENDATION_GENRE_IDS)) {
      if (!cloudGenres.has(genreId)) {
        return false;
      }
    }
  }

  return true;
}

async function verifyCloudPersistence(
  fetchFn: FetchLike,
  initialCheckpoint: GuestSyncCheckpoint,
  storage: StorageLike,
  options: {
    readonly pageSize: number;
    readonly maxPages: number;
  },
): Promise<{
  readonly passed: boolean;
  readonly checkpoint: GuestSyncCheckpoint;
  readonly errorMessage: string | null;
}> {
  let checkpoint = initialCheckpoint;

  // 1. Verify merged profile preferences
  if (checkpoint.syncedProfile && !checkpoint.verification.profileVerified) {
    const expected =
      checkpoint.expectedMergedProfile ?? checkpoint.syncedProfileSnapshot;
    if (!expected) {
      return {
        passed: false,
        checkpoint,
        errorMessage: "Missing expected profile snapshot for cloud verification.",
      };
    }

    try {
      const profileRes = await fetchFn("/api/library/profile", {
        method: "GET",
        cache: "no-store",
      });
      if (!profileRes.ok) {
        return {
          passed: false,
          checkpoint,
          errorMessage: `Profile verification failed with HTTP ${profileRes.status}.`,
        };
      }
      const parsedProfile = libraryProfileResponseSchema.parse(
        await profileRes.json(),
      );
      if (!parsedProfile.profileExists) {
        return {
          passed: false,
          checkpoint,
          errorMessage: "Profile row does not exist in cloud after sync.",
        };
      }

      if (
        !cloudProfileMatchesExpectations(
          parsedProfile.preferences,
          expected,
          checkpoint.expectedMergedProfile !== null,
        )
      ) {
        return {
          passed: false,
          checkpoint,
          errorMessage:
            "Cloud profile preferences did not match expected synchronized merge.",
        };
      }

      checkpoint = {
        ...checkpoint,
        verification: {
          ...checkpoint.verification,
          profileVerified: true,
        },
      };
      writeGuestSyncCheckpoint(checkpoint, storage);
    } catch {
      return {
        passed: false,
        checkpoint,
        errorMessage: "Failed to verify synchronized profile preferences.",
      };
    }
  }

  // 2. Verify every synced seen-history entry via bounded pagination
  const allSeenKeys = Object.keys(checkpoint.syncedSeenEntries);
  if (allSeenKeys.length > 0 && !checkpoint.verification.seenVerified) {
    const verifiedSeenSet = new Set(checkpoint.verification.verifiedSeenKeys);
    const remainingTargets = new Map<string, SeenMediaEntry>();

    for (const [key, entry] of Object.entries(checkpoint.syncedSeenEntries)) {
      if (!verifiedSeenSet.has(key)) {
        remainingTargets.set(key, entry);
      }
    }

    if (remainingTargets.size > 0) {
      let page = 1;
      let totalPages = 1;

      while (page <= options.maxPages && remainingTargets.size > 0) {
        try {
          const seenRes = await fetchFn(
            `/api/library/seen?page=${page}&pageSize=${options.pageSize}`,
            {
              method: "GET",
              cache: "no-store",
            },
          );
          if (!seenRes.ok) {
            return {
              passed: false,
              checkpoint,
              errorMessage: `Seen verification page ${page} failed with HTTP ${seenRes.status}.`,
            };
          }

          const parsedSeen = seenListResponseSchema.parse(await seenRes.json());
          if (parsedSeen.pagination.page !== page) {
            return {
              passed: false,
              checkpoint,
              errorMessage: `Unexpected seen verification page index ${parsedSeen.pagination.page}.`,
            };
          }
          totalPages = parsedSeen.pagination.totalPages;

          for (const cloudItem of parsedSeen.items) {
            const key = compositeMediaKey(cloudItem.mediaType, cloudItem.tmdbId);
            const guestTarget = remainingTargets.get(key);
            if (!guestTarget) {
              continue;
            }
            if (!seenEntrySatisfiesSyncInvariants(guestTarget, cloudItem)) {
              return {
                passed: false,
                checkpoint,
                errorMessage: `Seen entry "${key}" failed cloud conflict/enrichment verification.`,
              };
            }
            verifiedSeenSet.add(key);
            remainingTargets.delete(key);
          }

          checkpoint = {
            ...checkpoint,
            verification: {
              ...checkpoint.verification,
              verifiedSeenKeys: Array.from(verifiedSeenSet),
            },
          };
          writeGuestSyncCheckpoint(checkpoint, storage);

          if (
            remainingTargets.size === 0 ||
            page >= totalPages ||
            parsedSeen.items.length === 0
          ) {
            break;
          }
          page += 1;
        } catch {
          return {
            passed: false,
            checkpoint,
            errorMessage: `Failed while verifying seen history page ${page}.`,
          };
        }
      }

      if (remainingTargets.size > 0) {
        return {
          passed: false,
          checkpoint,
          errorMessage: `${remainingTargets.size} synchronized seen entries could not be verified within bounded cloud pages.`,
        };
      }
    }

    checkpoint = {
      ...checkpoint,
      verification: {
        ...checkpoint.verification,
        seenVerified: true,
        verifiedSeenKeys: allSeenKeys,
      },
    };
    writeGuestSyncCheckpoint(checkpoint, storage);
  }

  // 3. Verify every synced watchlist entry via bounded pagination
  const allWatchlistKeys = Object.keys(checkpoint.syncedWatchlistEntries);
  if (
    allWatchlistKeys.length > 0 &&
    !checkpoint.verification.watchlistVerified
  ) {
    const verifiedWatchlistSet = new Set(
      checkpoint.verification.verifiedWatchlistKeys,
    );
    const remainingTargets = new Map<string, WatchlistEntry>();

    for (const [key, entry] of Object.entries(
      checkpoint.syncedWatchlistEntries,
    )) {
      if (!verifiedWatchlistSet.has(key)) {
        remainingTargets.set(key, entry);
      }
    }

    if (remainingTargets.size > 0) {
      let page = 1;
      let totalPages = 1;

      while (page <= options.maxPages && remainingTargets.size > 0) {
        try {
          const watchlistRes = await fetchFn(
            `/api/library/watchlist?page=${page}&pageSize=${options.pageSize}`,
            {
              method: "GET",
              cache: "no-store",
            },
          );
          if (!watchlistRes.ok) {
            return {
              passed: false,
              checkpoint,
              errorMessage: `Watchlist verification page ${page} failed with HTTP ${watchlistRes.status}.`,
            };
          }

          const parsedWatchlist = watchlistListResponseSchema.parse(
            await watchlistRes.json(),
          );
          if (parsedWatchlist.pagination.page !== page) {
            return {
              passed: false,
              checkpoint,
              errorMessage: `Unexpected watchlist verification page index ${parsedWatchlist.pagination.page}.`,
            };
          }
          totalPages = parsedWatchlist.pagination.totalPages;

          for (const cloudItem of parsedWatchlist.items) {
            const key = compositeMediaKey(cloudItem.mediaType, cloudItem.tmdbId);
            const guestTarget = remainingTargets.get(key);
            if (!guestTarget) {
              continue;
            }
            if (!watchlistEntrySatisfiesSyncInvariants(guestTarget, cloudItem)) {
              return {
                passed: false,
                checkpoint,
                errorMessage: `Watchlist entry "${key}" failed cloud conflict/enrichment verification.`,
              };
            }
            verifiedWatchlistSet.add(key);
            remainingTargets.delete(key);
          }

          checkpoint = {
            ...checkpoint,
            verification: {
              ...checkpoint.verification,
              verifiedWatchlistKeys: Array.from(verifiedWatchlistSet),
            },
          };
          writeGuestSyncCheckpoint(checkpoint, storage);

          if (
            remainingTargets.size === 0 ||
            page >= totalPages ||
            parsedWatchlist.items.length === 0
          ) {
            break;
          }
          page += 1;
        } catch {
          return {
            passed: false,
            checkpoint,
            errorMessage: `Failed while verifying watchlist page ${page}.`,
          };
        }
      }

      if (remainingTargets.size > 0) {
        return {
          passed: false,
          checkpoint,
          errorMessage: `${remainingTargets.size} synchronized watchlist entries could not be verified within bounded cloud pages.`,
        };
      }
    }

    checkpoint = {
      ...checkpoint,
      verification: {
        ...checkpoint.verification,
        watchlistVerified: true,
        verifiedWatchlistKeys: allWatchlistKeys,
      },
    };
    writeGuestSyncCheckpoint(checkpoint, storage);
  }

  return {
    passed: true,
    checkpoint,
    errorMessage: null,
  };
}

function reconcileGuestStorageAfterVerifiedSync(
  storage: StorageLike,
  checkpoint: GuestSyncCheckpoint,
  nowIso: string,
): {
  readonly clearedGuestStorage: boolean;
  readonly preservedMidSyncChanges: boolean;
} {
  const currentRead = readGuestLibrarySnapshot(storage);
  if (!currentRead.exists) {
    clearGuestSyncCheckpoint(storage);
    return {
      clearedGuestStorage: true,
      preservedMidSyncChanges: false,
    };
  }

  // Requirement 8: Clear guest data only after all categories have been verified
  // AND the storage revision still matches the synchronized snapshot.
  if (currentRead.envelope.revision === checkpoint.baseRevision) {
    clearGuestLibraryStorage(storage);
    clearGuestSyncCheckpoint(storage);
    return {
      clearedGuestStorage: true,
      preservedMidSyncChanges: false,
    };
  }

  const currentData = currentRead.envelope.data;

  // Keep only entries not in the synced snapshot or modified during sync/verification.
  const unsyncedSeen = currentData.seen.filter((entry) => {
    const key = compositeMediaKey(entry.mediaType, entry.tmdbId);
    const syncedSnapshot = checkpoint.syncedSeenEntries[key];
    return syncedSnapshot === undefined || !seenEntriesEqual(entry, syncedSnapshot);
  });

  const unsyncedWatchlist = currentData.watchlist.filter((entry) => {
    const key = compositeMediaKey(entry.mediaType, entry.tmdbId);
    const syncedSnapshot = checkpoint.syncedWatchlistEntries[key];
    return (
      syncedSnapshot === undefined ||
      !watchlistEntriesEqual(entry, syncedSnapshot)
    );
  });

  const prefsModifiedMidSync =
    currentRead.envelope.prefsRevision > checkpoint.basePrefsRevision &&
    hasPendingGuestPreferences(currentData.prefs);

  if (
    unsyncedSeen.length === 0 &&
    unsyncedWatchlist.length === 0 &&
    !prefsModifiedMidSync
  ) {
    // All verified guest changes are already in the cloud and no net local delta
    // remains after mid-sync edits/reverts; safe and idempotent to clear.
    clearGuestLibraryStorage(storage);
    clearGuestSyncCheckpoint(storage);
    return {
      clearedGuestStorage: true,
      preservedMidSyncChanges: false,
    };
  }

  const defaultPrefs = createEmptyGuestLibraryStorage().prefs;
  writeGuestLibraryData(
    {
      seen: unsyncedSeen,
      watchlist: unsyncedWatchlist,
      prefs: prefsModifiedMidSync ? currentData.prefs : defaultPrefs,
    },
    storage,
    nowIso,
  );
  clearGuestSyncCheckpoint(storage);

  return {
    clearedGuestStorage: false,
    preservedMidSyncChanges: true,
  };
}

const inflightSyncByStorage = new WeakMap<
  StorageLike,
  Map<string, Promise<GuestSyncRunResult>>
>();

async function runGuestLibrarySyncInternal(
  options: SyncGuestLibraryOptions,
  storage: StorageLike,
): Promise<GuestSyncRunResult> {
  const fetchFn = options.fetchFn ?? fetch;
  const now = options.now ?? (() => Date.now());
  const nowIso = new Date(now()).toISOString();
  const verificationPageSize = Math.max(
    1,
    Math.min(
      MAX_LIBRARY_PAGE_SIZE,
      options.verificationPageSize ?? DEFAULT_VERIFICATION_PAGE_SIZE,
    ),
  );
  const maxVerificationPages = Math.max(
    1,
    Math.min(
      MAX_LIBRARY_PAGE,
      options.maxVerificationPages ?? DEFAULT_MAX_VERIFICATION_PAGES,
    ),
  );

  const snapshotRead = readGuestLibrarySnapshot(storage);
  const existingCheckpoint = readGuestSyncCheckpoint(storage);

  const initialCheckpoint = initializeOrResumeCheckpoint(
    options.userId,
    snapshotRead.envelope,
    existingCheckpoint,
    nowIso,
  );

  if (!initialCheckpoint) {
    return {
      status: "no_pending_data",
      chunksAttempted: 0,
      chunksSucceeded: 0,
      profileSynced: false,
      syncedSeenCount: 0,
      syncedWatchlistCount: 0,
      remainingSeenCount: 0,
      remainingWatchlistCount: 0,
      verificationPassed: false,
      clearedGuestStorage: false,
      preservedMidSyncChanges: false,
      errorMessage: null,
    };
  }

  let checkpoint: GuestSyncCheckpoint = initialCheckpoint;
  writeGuestSyncCheckpoint(checkpoint, storage);

  const chunks = buildBoundedSyncChunks(
    checkpoint.pendingProfile,
    checkpoint.pendingSeen,
    checkpoint.pendingWatchlist,
    {
      maxItemsPerChunk: options.maxItemsPerChunk,
      maxChunkBytes: options.maxChunkBytes,
      batchPrefix: `sync-${now()}`,
    },
  );

  let chunksAttempted = 0;
  let chunksSucceeded = 0;
  let lastErrorMessage: string | null = null;

  for (const chunk of chunks) {
    chunksAttempted += 1;

    try {
      const response = await fetchFn("/api/library/sync", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(chunk.payload),
      });

      if (response.status !== 200 && response.status !== 207) {
        lastErrorMessage = `Sync request failed with HTTP ${response.status}.`;
        checkpoint = {
          ...checkpoint,
          lastError: lastErrorMessage,
        };
        writeGuestSyncCheckpoint(checkpoint, storage);

        if (
          response.status === 401 ||
          response.status === 429 ||
          response.status >= 500
        ) {
          break;
        }
        continue;
      }

      const rawJson: unknown = await response.json();
      const parsedResponse = librarySyncResponseSchema.parse(rawJson);

      const nextSyncedSeen: Record<string, SeenMediaEntry> = {
        ...checkpoint.syncedSeenEntries,
      };
      const failedSeenKeys = new Set(
        parsedResponse.seen.failedEntries.map((e) =>
          compositeMediaKey(e.mediaType, e.tmdbId),
        ),
      );
      const chunkSeenKeys = new Set(
        chunk.seen.map((e) => compositeMediaKey(e.mediaType, e.tmdbId)),
      );

      let nextPendingSeen: SeenMediaEntry[] = [...checkpoint.pendingSeen];
      if (parsedResponse.seen.status === "synced") {
        for (const entry of chunk.seen) {
          nextSyncedSeen[compositeMediaKey(entry.mediaType, entry.tmdbId)] =
            entry;
        }
        nextPendingSeen = nextPendingSeen.filter(
          (entry) =>
            !chunkSeenKeys.has(compositeMediaKey(entry.mediaType, entry.tmdbId)),
        );
      } else if (parsedResponse.seen.status === "failed") {
        for (const entry of chunk.seen) {
          const key = compositeMediaKey(entry.mediaType, entry.tmdbId);
          if (failedSeenKeys.size === 0 || failedSeenKeys.has(key)) {
            if (
              !nextPendingSeen.some(
                (p) => compositeMediaKey(p.mediaType, p.tmdbId) === key,
              )
            ) {
              nextPendingSeen.push(entry);
            }
          }
        }
        lastErrorMessage =
          parsedResponse.seen.error?.message ?? "Seen history sync failed.";
      }

      const nextSyncedWatchlist: Record<string, WatchlistEntry> = {
        ...checkpoint.syncedWatchlistEntries,
      };
      const failedWatchlistKeys = new Set(
        parsedResponse.watchlist.failedEntries.map((e) =>
          compositeMediaKey(e.mediaType, e.tmdbId),
        ),
      );
      const chunkWatchlistKeys = new Set(
        chunk.watchlist.map((e) => compositeMediaKey(e.mediaType, e.tmdbId)),
      );

      let nextPendingWatchlist: WatchlistEntry[] = [
        ...checkpoint.pendingWatchlist,
      ];
      if (parsedResponse.watchlist.status === "synced") {
        for (const entry of chunk.watchlist) {
          nextSyncedWatchlist[
            compositeMediaKey(entry.mediaType, entry.tmdbId)
          ] = entry;
        }
        nextPendingWatchlist = nextPendingWatchlist.filter(
          (entry) =>
            !chunkWatchlistKeys.has(
              compositeMediaKey(entry.mediaType, entry.tmdbId),
            ),
        );
      } else if (parsedResponse.watchlist.status === "failed") {
        for (const entry of chunk.watchlist) {
          const key = compositeMediaKey(entry.mediaType, entry.tmdbId);
          if (failedWatchlistKeys.size === 0 || failedWatchlistKeys.has(key)) {
            if (
              !nextPendingWatchlist.some(
                (p) => compositeMediaKey(p.mediaType, p.tmdbId) === key,
              )
            ) {
              nextPendingWatchlist.push(entry);
            }
          }
        }
        lastErrorMessage =
          parsedResponse.watchlist.error?.message ?? "Watchlist sync failed.";
      }

      const profileJustSynced =
        chunk.profile !== null && parsedResponse.profile.status === "synced";
      const nextPendingProfile = profileJustSynced
        ? null
        : checkpoint.pendingProfile;
      const nextSyncedProfile = checkpoint.syncedProfile || profileJustSynced;
      const nextSyncedProfileSnapshot = profileJustSynced
        ? chunk.profile
        : checkpoint.syncedProfileSnapshot;
      const nextExpectedMergedProfile = profileJustSynced
        ? (parsedResponse.profile.preferences ?? checkpoint.expectedMergedProfile)
        : checkpoint.expectedMergedProfile;

      if (parsedResponse.profile.status === "failed") {
        lastErrorMessage =
          parsedResponse.profile.error?.message ?? "Profile sync failed.";
      }

      if (parsedResponse.overallStatus === "synced") {
        chunksSucceeded += 1;
      }

      checkpoint = {
        ...checkpoint,
        pendingProfile: nextPendingProfile,
        syncedProfileSnapshot: nextSyncedProfileSnapshot,
        expectedMergedProfile: nextExpectedMergedProfile,
        pendingSeen: nextPendingSeen,
        pendingWatchlist: nextPendingWatchlist,
        syncedSeenEntries: nextSyncedSeen,
        syncedWatchlistEntries: nextSyncedWatchlist,
        syncedSeenCount: Object.keys(nextSyncedSeen).length,
        syncedWatchlistCount: Object.keys(nextSyncedWatchlist).length,
        syncedProfile: nextSyncedProfile,
        lastError: lastErrorMessage,
      };
      writeGuestSyncCheckpoint(checkpoint, storage);
    } catch {
      lastErrorMessage = "Network or response validation failure during sync.";
      checkpoint = {
        ...checkpoint,
        lastError: lastErrorMessage,
      };
      writeGuestSyncCheckpoint(checkpoint, storage);
      break;
    }
  }

  const allPendingCompleted =
    checkpoint.pendingProfile === null &&
    checkpoint.pendingSeen.length === 0 &&
    checkpoint.pendingWatchlist.length === 0;

  if (!allPendingCompleted) {
    const hasAnySuccess =
      checkpoint.syncedProfile ||
      checkpoint.syncedSeenCount > 0 ||
      checkpoint.syncedWatchlistCount > 0;

    return {
      status: hasAnySuccess ? "partial" : "failed",
      chunksAttempted,
      chunksSucceeded,
      profileSynced: checkpoint.syncedProfile,
      syncedSeenCount: checkpoint.syncedSeenCount,
      syncedWatchlistCount: checkpoint.syncedWatchlistCount,
      remainingSeenCount: checkpoint.pendingSeen.length,
      remainingWatchlistCount: checkpoint.pendingWatchlist.length,
      verificationPassed: false,
      clearedGuestStorage: false,
      preservedMidSyncChanges: false,
      errorMessage: lastErrorMessage,
    };
  }

  const verification = await verifyCloudPersistence(
    fetchFn,
    checkpoint,
    storage,
    {
      pageSize: verificationPageSize,
      maxPages: maxVerificationPages,
    },
  );
  checkpoint = verification.checkpoint;

  if (!verification.passed) {
    checkpoint = {
      ...checkpoint,
      lastError: verification.errorMessage,
    };
    writeGuestSyncCheckpoint(checkpoint, storage);

    return {
      status: "verification_failed",
      chunksAttempted,
      chunksSucceeded,
      profileSynced: checkpoint.syncedProfile,
      syncedSeenCount: checkpoint.syncedSeenCount,
      syncedWatchlistCount: checkpoint.syncedWatchlistCount,
      remainingSeenCount: 0,
      remainingWatchlistCount: 0,
      verificationPassed: false,
      clearedGuestStorage: false,
      preservedMidSyncChanges: false,
      errorMessage:
        verification.errorMessage ??
        "Cloud verification failed after sync; retaining guest localStorage.",
    };
  }

  const cleanup = reconcileGuestStorageAfterVerifiedSync(
    storage,
    checkpoint,
    new Date(now()).toISOString(),
  );

  return {
    status: "synced",
    chunksAttempted,
    chunksSucceeded,
    profileSynced: checkpoint.syncedProfile,
    syncedSeenCount: checkpoint.syncedSeenCount,
    syncedWatchlistCount: checkpoint.syncedWatchlistCount,
    remainingSeenCount: 0,
    remainingWatchlistCount: 0,
    verificationPassed: true,
    clearedGuestStorage: cleanup.clearedGuestStorage,
    preservedMidSyncChanges: cleanup.preservedMidSyncChanges,
    errorMessage: null,
  };
}

/**
 * Synchronizes guest-mode localStorage library data into the authenticated user's
 * Supabase account using chunked idempotent requests, persistent checkpoints,
 * single-flight concurrency protection, and verified post-sync clearing.
 */
export async function syncGuestLibraryToCloud(
  options: SyncGuestLibraryOptions,
): Promise<GuestSyncRunResult> {
  const storage = resolveBrowserStorage(options.storage);
  if (!storage || !options.userId.trim()) {
    return {
      status: "unavailable",
      chunksAttempted: 0,
      chunksSucceeded: 0,
      profileSynced: false,
      syncedSeenCount: 0,
      syncedWatchlistCount: 0,
      remainingSeenCount: 0,
      remainingWatchlistCount: 0,
      verificationPassed: false,
      clearedGuestStorage: false,
      preservedMidSyncChanges: false,
      errorMessage: null,
    };
  }

  let storageLocks = inflightSyncByStorage.get(storage);
  if (!storageLocks) {
    storageLocks = new Map<string, Promise<GuestSyncRunResult>>();
    inflightSyncByStorage.set(storage, storageLocks);
  }

  const existing = storageLocks.get(options.userId);
  if (existing) {
    return existing;
  }

  const runPromise = runGuestLibrarySyncInternal(options, storage).finally(
    () => {
      storageLocks?.delete(options.userId);
    },
  );

  storageLocks.set(options.userId, runPromise);
  return runPromise;
}

/**
 * Triggers guest-to-cloud sync only when authentication transitions from
 * unauthenticated (`null`) to an authenticated user ID and pending guest data
 * or an interrupted sync checkpoint exists for that user.
 */
export async function handleGuestToAuthenticatedTransition(params: {
  readonly previousUserId: string | null;
  readonly nextUserId: string | null;
  readonly storage?: StorageLike | null;
  readonly fetchFn?: FetchLike;
  readonly maxItemsPerChunk?: number;
  readonly maxChunkBytes?: number;
  readonly verificationPageSize?: number;
  readonly maxVerificationPages?: number;
  readonly now?: () => number;
}): Promise<GuestSyncRunResult | null> {
  if (params.previousUserId !== null || !params.nextUserId) {
    return null;
  }

  const storage = resolveBrowserStorage(params.storage);
  if (!storage) {
    return null;
  }

  const snapshot = readGuestLibrarySnapshot(storage);
  const checkpoint = readGuestSyncCheckpoint(storage);
  const hasResumeCheckpoint =
    checkpoint !== null && checkpoint.userId === params.nextUserId;

  if (
    !hasResumeCheckpoint &&
    !hasPendingGuestPreferences(snapshot.envelope.data.prefs) &&
    snapshot.envelope.data.seen.length === 0 &&
    snapshot.envelope.data.watchlist.length === 0
  ) {
    return null;
  }

  return syncGuestLibraryToCloud({
    userId: params.nextUserId,
    storage,
    fetchFn: params.fetchFn,
    maxItemsPerChunk: params.maxItemsPerChunk,
    maxChunkBytes: params.maxChunkBytes,
    verificationPageSize: params.verificationPageSize,
    maxVerificationPages: params.maxVerificationPages,
    now: params.now,
  });
}
