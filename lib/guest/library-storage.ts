import { DEFAULT_USER_PREFERENCES } from "@/lib/supabase/mappers";
import type {
  FeedbackType,
  GuestLibraryStorage,
  MediaType,
  SeenMediaEntry,
  SupportedRegion,
  UserPreferences,
  WatchlistEntry,
} from "@/types/media";

export const GUEST_LIBRARY_STORAGE_KEY = "cinemind:guest-library:v1";
export const GUEST_SYNC_CHECKPOINT_STORAGE_KEY =
  "cinemind:guest-sync-checkpoint:v1";

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export interface GuestLibraryEnvelope {
  readonly version: 1;
  readonly revision: number;
  readonly prefsRevision: number;
  readonly updatedAt: string;
  readonly data: GuestLibraryStorage;
}

export interface GuestLibraryReadResult {
  readonly envelope: GuestLibraryEnvelope;
  readonly exists: boolean;
  readonly corrupted: boolean;
}

export interface GuestVerificationState {
  readonly profileVerified: boolean;
  readonly seenVerified: boolean;
  readonly watchlistVerified: boolean;
  readonly verifiedSeenKeys: readonly string[];
  readonly verifiedWatchlistKeys: readonly string[];
}

export interface GuestSyncCheckpoint {
  readonly version: 1;
  readonly userId: string;
  readonly startedAt: string;
  readonly baseRevision: number;
  readonly basePrefsRevision: number;
  readonly pendingProfile: UserPreferences | null;
  readonly syncedProfileSnapshot: UserPreferences | null;
  readonly expectedMergedProfile: UserPreferences | null;
  readonly pendingSeen: readonly SeenMediaEntry[];
  readonly pendingWatchlist: readonly WatchlistEntry[];
  readonly syncedSeenEntries: Readonly<Record<string, SeenMediaEntry>>;
  readonly syncedWatchlistEntries: Readonly<Record<string, WatchlistEntry>>;
  readonly syncedSeenCount: number;
  readonly syncedWatchlistCount: number;
  readonly syncedProfile: boolean;
  readonly verification: GuestVerificationState;
  readonly lastError: string | null;
}

const VALID_REGIONS = new Set<SupportedRegion>([
  "IN",
  "US",
  "GB",
  "CA",
  "AU",
  "JP",
  "KR",
]);

const VALID_MEDIA_TYPES = new Set<MediaType>(["movie", "tv"]);
const VALID_FEEDBACK_TYPES = new Set<FeedbackType>([
  "like",
  "neutral",
  "dislike",
]);

export function resolveBrowserStorage(
  explicitStorage?: StorageLike | null,
): StorageLike | null {
  if (explicitStorage !== undefined) {
    return explicitStorage;
  }
  if (typeof window === "undefined") {
    return null;
  }
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

export function createEmptyGuestLibraryStorage(): GuestLibraryStorage {
  return {
    seen: [],
    watchlist: [],
    prefs: {
      preferredGenres: [...DEFAULT_USER_PREFERENCES.preferredGenres],
      preferredLanguages: [...DEFAULT_USER_PREFERENCES.preferredLanguages],
      region: DEFAULT_USER_PREFERENCES.region,
      onboardingCompleted: DEFAULT_USER_PREFERENCES.onboardingCompleted,
    },
  };
}

export function createEmptyGuestLibraryEnvelope(
  nowIso: string = new Date().toISOString(),
): GuestLibraryEnvelope {
  return {
    version: 1,
    revision: 0,
    prefsRevision: 0,
    updatedAt: nowIso,
    data: createEmptyGuestLibraryStorage(),
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function sanitizePositiveIntArray(raw: unknown): number[] {
  if (!Array.isArray(raw)) {
    return [];
  }
  const unique = new Set<number>();
  for (const item of raw) {
    if (typeof item === "number" && Number.isInteger(item) && item > 0) {
      unique.add(item);
    }
  }
  return Array.from(unique);
}

function sanitizeLanguageArray(raw: unknown): string[] {
  if (!Array.isArray(raw)) {
    return [];
  }
  const unique = new Set<string>();
  for (const item of raw) {
    if (typeof item !== "string") {
      continue;
    }
    const normalized = item.trim().toLowerCase();
    if (normalized.length >= 2 && normalized.length <= 16 && normalized !== "all") {
      unique.add(normalized);
    }
  }
  return Array.from(unique);
}

function sanitizeUserPreferences(raw: unknown): UserPreferences {
  if (!isRecord(raw)) {
    return createEmptyGuestLibraryStorage().prefs;
  }
  const region =
    typeof raw.region === "string" &&
    VALID_REGIONS.has(raw.region as SupportedRegion)
      ? (raw.region as SupportedRegion)
      : DEFAULT_USER_PREFERENCES.region;

  return {
    preferredGenres: sanitizePositiveIntArray(raw.preferredGenres),
    preferredLanguages: sanitizeLanguageArray(raw.preferredLanguages),
    region,
    onboardingCompleted: Boolean(raw.onboardingCompleted),
  };
}

function sanitizeSeenEntry(raw: unknown): SeenMediaEntry | null {
  if (!isRecord(raw)) {
    return null;
  }
  if (
    typeof raw.tmdbId !== "number" ||
    !Number.isInteger(raw.tmdbId) ||
    raw.tmdbId <= 0
  ) {
    return null;
  }
  if (
    typeof raw.mediaType !== "string" ||
    !VALID_MEDIA_TYPES.has(raw.mediaType as MediaType)
  ) {
    return null;
  }
  if (typeof raw.title !== "string" || raw.title.trim().length === 0) {
    return null;
  }
  const watchedAt =
    typeof raw.watchedAt === "string" && Number.isFinite(Date.parse(raw.watchedAt))
      ? raw.watchedAt
      : new Date(0).toISOString();
  const feedback: FeedbackType =
    typeof raw.feedback === "string" &&
    VALID_FEEDBACK_TYPES.has(raw.feedback as FeedbackType)
      ? (raw.feedback as FeedbackType)
      : "neutral";

  return {
    tmdbId: raw.tmdbId,
    mediaType: raw.mediaType as MediaType,
    title: raw.title.trim(),
    posterPath:
      typeof raw.posterPath === "string" && raw.posterPath.trim().length > 0
        ? raw.posterPath.trim()
        : null,
    genreIds: sanitizePositiveIntArray(raw.genreIds),
    overview: typeof raw.overview === "string" ? raw.overview : "",
    originalLanguage:
      typeof raw.originalLanguage === "string"
        ? raw.originalLanguage.trim().toLowerCase()
        : "",
    voteAverage:
      typeof raw.voteAverage === "number" &&
      Number.isFinite(raw.voteAverage) &&
      raw.voteAverage >= 0 &&
      raw.voteAverage <= 10
        ? raw.voteAverage
        : 0,
    feedback,
    watchedAt,
  };
}

function sanitizeWatchlistEntry(raw: unknown): WatchlistEntry | null {
  if (!isRecord(raw)) {
    return null;
  }
  if (
    typeof raw.tmdbId !== "number" ||
    !Number.isInteger(raw.tmdbId) ||
    raw.tmdbId <= 0
  ) {
    return null;
  }
  if (
    typeof raw.mediaType !== "string" ||
    !VALID_MEDIA_TYPES.has(raw.mediaType as MediaType)
  ) {
    return null;
  }
  if (typeof raw.title !== "string" || raw.title.trim().length === 0) {
    return null;
  }
  const addedAt =
    typeof raw.addedAt === "string" && Number.isFinite(Date.parse(raw.addedAt))
      ? raw.addedAt
      : new Date(0).toISOString();

  return {
    tmdbId: raw.tmdbId,
    mediaType: raw.mediaType as MediaType,
    title: raw.title.trim(),
    posterPath:
      typeof raw.posterPath === "string" && raw.posterPath.trim().length > 0
        ? raw.posterPath.trim()
        : null,
    genreIds: sanitizePositiveIntArray(raw.genreIds),
    addedAt,
  };
}

function dedupeSeenEntries(rawList: unknown): SeenMediaEntry[] {
  if (!Array.isArray(rawList)) {
    return [];
  }
  const byKey = new Map<string, SeenMediaEntry>();
  for (const item of rawList) {
    const parsed = sanitizeSeenEntry(item);
    if (!parsed) {
      continue;
    }
    const key = `${parsed.mediaType}:${parsed.tmdbId}`;
    byKey.set(key, parsed);
  }
  return Array.from(byKey.values());
}

function dedupeWatchlistEntries(rawList: unknown): WatchlistEntry[] {
  if (!Array.isArray(rawList)) {
    return [];
  }
  const byKey = new Map<string, WatchlistEntry>();
  for (const item of rawList) {
    const parsed = sanitizeWatchlistEntry(item);
    if (!parsed) {
      continue;
    }
    const key = `${parsed.mediaType}:${parsed.tmdbId}`;
    byKey.set(key, parsed);
  }
  return Array.from(byKey.values());
}

function preferencesEqual(a: UserPreferences, b: UserPreferences): boolean {
  if (
    a.region !== b.region ||
    a.onboardingCompleted !== b.onboardingCompleted ||
    a.preferredGenres.length !== b.preferredGenres.length ||
    a.preferredLanguages.length !== b.preferredLanguages.length
  ) {
    return false;
  }
  for (let i = 0; i < a.preferredGenres.length; i += 1) {
    if (a.preferredGenres[i] !== b.preferredGenres[i]) {
      return false;
    }
  }
  for (let i = 0; i < a.preferredLanguages.length; i += 1) {
    if (a.preferredLanguages[i] !== b.preferredLanguages[i]) {
      return false;
    }
  }
  return true;
}

export function hasPendingGuestPreferences(prefs: UserPreferences): boolean {
  return (
    prefs.onboardingCompleted ||
    prefs.preferredGenres.length > 0 ||
    prefs.preferredLanguages.length > 0 ||
    prefs.region !== DEFAULT_USER_PREFERENCES.region
  );
}

export function hasPendingGuestLibraryData(data: GuestLibraryStorage): boolean {
  return (
    data.seen.length > 0 ||
    data.watchlist.length > 0 ||
    hasPendingGuestPreferences(data.prefs)
  );
}

export function readGuestLibrarySnapshot(
  explicitStorage?: StorageLike | null,
): GuestLibraryReadResult {
  const storage = resolveBrowserStorage(explicitStorage);
  if (!storage) {
    return {
      envelope: createEmptyGuestLibraryEnvelope(),
      exists: false,
      corrupted: false,
    };
  }

  let rawText: string | null = null;
  try {
    rawText = storage.getItem(GUEST_LIBRARY_STORAGE_KEY);
  } catch {
    return {
      envelope: createEmptyGuestLibraryEnvelope(),
      exists: false,
      corrupted: true,
    };
  }

  if (!rawText) {
    return {
      envelope: createEmptyGuestLibraryEnvelope(),
      exists: false,
      corrupted: false,
    };
  }

  try {
    const parsed: unknown = JSON.parse(rawText);
    if (!isRecord(parsed)) {
      return {
        envelope: createEmptyGuestLibraryEnvelope(),
        exists: true,
        corrupted: true,
      };
    }

    // Version 1 enveloped format
    if (parsed.version === 1 && isRecord(parsed.data)) {
      const data: GuestLibraryStorage = {
        seen: dedupeSeenEntries(parsed.data.seen),
        watchlist: dedupeWatchlistEntries(parsed.data.watchlist),
        prefs: sanitizeUserPreferences(parsed.data.prefs),
      };
      return {
        envelope: {
          version: 1,
          revision:
            typeof parsed.revision === "number" &&
            Number.isInteger(parsed.revision) &&
            parsed.revision >= 0
              ? parsed.revision
              : 1,
          prefsRevision:
            typeof parsed.prefsRevision === "number" &&
            Number.isInteger(parsed.prefsRevision) &&
            parsed.prefsRevision >= 0
              ? parsed.prefsRevision
              : 1,
          updatedAt:
            typeof parsed.updatedAt === "string"
              ? parsed.updatedAt
              : new Date().toISOString(),
          data,
        },
        exists: true,
        corrupted: false,
      };
    }

    // Raw GuestLibraryStorage fallback compatibility
    if ("seen" in parsed || "watchlist" in parsed || "prefs" in parsed) {
      const data: GuestLibraryStorage = {
        seen: dedupeSeenEntries(parsed.seen),
        watchlist: dedupeWatchlistEntries(parsed.watchlist),
        prefs: sanitizeUserPreferences(parsed.prefs),
      };
      return {
        envelope: {
          version: 1,
          revision: 1,
          prefsRevision: hasPendingGuestPreferences(data.prefs) ? 1 : 0,
          updatedAt: new Date().toISOString(),
          data,
        },
        exists: true,
        corrupted: false,
      };
    }

    return {
      envelope: createEmptyGuestLibraryEnvelope(),
      exists: true,
      corrupted: true,
    };
  } catch {
    return {
      envelope: createEmptyGuestLibraryEnvelope(),
      exists: true,
      corrupted: true,
    };
  }
}

export function writeGuestLibraryData(
  data: GuestLibraryStorage,
  explicitStorage?: StorageLike | null,
  nowIso: string = new Date().toISOString(),
): GuestLibraryEnvelope | null {
  const storage = resolveBrowserStorage(explicitStorage);
  if (!storage) {
    return null;
  }

  const current = readGuestLibrarySnapshot(storage).envelope;
  const sanitized: GuestLibraryStorage = {
    seen: dedupeSeenEntries(data.seen),
    watchlist: dedupeWatchlistEntries(data.watchlist),
    prefs: sanitizeUserPreferences(data.prefs),
  };

  const prefsChanged = !preferencesEqual(current.data.prefs, sanitized.prefs);
  const nextEnvelope: GuestLibraryEnvelope = {
    version: 1,
    revision: current.revision + 1,
    prefsRevision: prefsChanged
      ? current.prefsRevision + 1
      : current.prefsRevision,
    updatedAt: nowIso,
    data: sanitized,
  };

  storage.setItem(GUEST_LIBRARY_STORAGE_KEY, JSON.stringify(nextEnvelope));
  return nextEnvelope;
}

export function clearGuestLibraryStorage(
  explicitStorage?: StorageLike | null,
): void {
  const storage = resolveBrowserStorage(explicitStorage);
  if (!storage) {
    return;
  }
  storage.removeItem(GUEST_LIBRARY_STORAGE_KEY);
}

export function readGuestSyncCheckpoint(
  explicitStorage?: StorageLike | null,
): GuestSyncCheckpoint | null {
  const storage = resolveBrowserStorage(explicitStorage);
  if (!storage) {
    return null;
  }
  let raw: string | null = null;
  try {
    raw = storage.getItem(GUEST_SYNC_CHECKPOINT_STORAGE_KEY);
  } catch {
    return null;
  }
  if (!raw) {
    return null;
  }

  try {
    const parsed: unknown = JSON.parse(raw);
    if (!isRecord(parsed) || parsed.version !== 1) {
      return null;
    }
    if (typeof parsed.userId !== "string" || parsed.userId.length === 0) {
      return null;
    }
    const syncedSeenEntries: Record<string, SeenMediaEntry> = {};
    if (isRecord(parsed.syncedSeenEntries)) {
      for (const [k, v] of Object.entries(parsed.syncedSeenEntries)) {
        const sanitized = sanitizeSeenEntry(v);
        if (sanitized) {
          syncedSeenEntries[k] = sanitized;
        }
      }
    }
    const syncedWatchlistEntries: Record<string, WatchlistEntry> = {};
    if (isRecord(parsed.syncedWatchlistEntries)) {
      for (const [k, v] of Object.entries(parsed.syncedWatchlistEntries)) {
        const sanitized = sanitizeWatchlistEntry(v);
        if (sanitized) {
          syncedWatchlistEntries[k] = sanitized;
        }
      }
    }

    const rawVerification = isRecord(parsed.verification)
      ? parsed.verification
      : null;
    const verification: GuestVerificationState = {
      profileVerified: Boolean(rawVerification?.profileVerified),
      seenVerified: Boolean(rawVerification?.seenVerified),
      watchlistVerified: Boolean(rawVerification?.watchlistVerified),
      verifiedSeenKeys: Array.isArray(rawVerification?.verifiedSeenKeys)
        ? rawVerification.verifiedSeenKeys.filter(
            (v): v is string => typeof v === "string",
          )
        : [],
      verifiedWatchlistKeys: Array.isArray(
        rawVerification?.verifiedWatchlistKeys,
      )
        ? rawVerification.verifiedWatchlistKeys.filter(
            (v): v is string => typeof v === "string",
          )
        : [],
    };

    return {
      version: 1,
      userId: parsed.userId,
      startedAt:
        typeof parsed.startedAt === "string"
          ? parsed.startedAt
          : new Date().toISOString(),
      baseRevision:
        typeof parsed.baseRevision === "number" ? parsed.baseRevision : 0,
      basePrefsRevision:
        typeof parsed.basePrefsRevision === "number"
          ? parsed.basePrefsRevision
          : 0,
      pendingProfile: parsed.pendingProfile
        ? sanitizeUserPreferences(parsed.pendingProfile)
        : null,
      syncedProfileSnapshot: parsed.syncedProfileSnapshot
        ? sanitizeUserPreferences(parsed.syncedProfileSnapshot)
        : null,
      expectedMergedProfile: parsed.expectedMergedProfile
        ? sanitizeUserPreferences(parsed.expectedMergedProfile)
        : null,
      pendingSeen: dedupeSeenEntries(parsed.pendingSeen),
      pendingWatchlist: dedupeWatchlistEntries(parsed.pendingWatchlist),
      syncedSeenEntries,
      syncedWatchlistEntries,
      syncedSeenCount:
        typeof parsed.syncedSeenCount === "number"
          ? parsed.syncedSeenCount
          : Object.keys(syncedSeenEntries).length,
      syncedWatchlistCount:
        typeof parsed.syncedWatchlistCount === "number"
          ? parsed.syncedWatchlistCount
          : Object.keys(syncedWatchlistEntries).length,
      syncedProfile: Boolean(parsed.syncedProfile),
      verification,
      lastError: typeof parsed.lastError === "string" ? parsed.lastError : null,
    };
  } catch {
    return null;
  }
}

export function writeGuestSyncCheckpoint(
  checkpoint: GuestSyncCheckpoint,
  explicitStorage?: StorageLike | null,
): void {
  const storage = resolveBrowserStorage(explicitStorage);
  if (!storage) {
    return;
  }
  storage.setItem(
    GUEST_SYNC_CHECKPOINT_STORAGE_KEY,
    JSON.stringify(checkpoint),
  );
}

export function clearGuestSyncCheckpoint(
  explicitStorage?: StorageLike | null,
): void {
  const storage = resolveBrowserStorage(explicitStorage);
  if (!storage) {
    return;
  }
  storage.removeItem(GUEST_SYNC_CHECKPOINT_STORAGE_KEY);
}
