"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useAuth } from "@/components/auth/AuthProvider";
import {
  createRecommendationEventItemSchema,
  eventsApiResponseSchema,
  MAX_RECOMMENDATION_EVENTS_BATCH,
  type RecommendationEventInputItem,
} from "@/lib/api/events-contract";
import {
  libraryDeleteResponseSchema,
  libraryProfileResponseSchema,
  MAX_LIBRARY_PAGE,
  profilePatchRequestSchema,
  seenListResponseSchema,
  seenMutationResponseSchema,
  seenUpsertRequestSchema,
  watchlistListResponseSchema,
  watchlistMutationResponseSchema,
  watchlistUpsertRequestSchema,
} from "@/lib/api/library-contract";
import { DEFAULT_USER_PREFERENCES } from "@/lib/supabase/mappers";
import {
  readGuestLibrarySnapshot,
  resolveBrowserStorage,
  type StorageLike,
  writeGuestLibraryData,
} from "@/lib/guest/library-storage";
import {
  type FetchLike,
  type GuestSyncRunResult,
  handleGuestToAuthenticatedTransition,
  syncGuestLibraryToCloud,
} from "@/lib/guest/sync-client";
import { MAX_LIBRARY_PAGE_SIZE } from "@/lib/supabase/queries";
import type {
  FeedbackType,
  MediaType,
  SeenMediaEntry,
  SupportedRegion,
  UserPreferences,
  WatchlistEntry,
} from "@/types/media";

export type LibrarySyncStatus =
  | "idle"
  | "syncing"
  | "synced"
  | "partial"
  | "failed"
  | "verification_failed"
  | "unavailable";

export type LibraryAuthTransitionState =
  | "idle"
  | "loading_auth"
  | "guest_to_authenticated"
  | "account_switched"
  | "signed_out";

export interface MediaItemKey {
  readonly tmdbId: number;
  readonly mediaType: MediaType;
}

export type RecommendationEventMetadata = Omit<
  RecommendationEventInputItem,
  "tmdbId" | "mediaType" | "eventType"
>;

export interface LibraryTelemetryOptions {
  readonly telemetry?: RecommendationEventMetadata;
}

export interface AddToWatchlistInput extends LibraryTelemetryOptions {
  readonly tmdbId: number;
  readonly mediaType: MediaType;
  readonly title: string;
  readonly posterPath?: string | null;
  readonly genreIds?: readonly number[];
  readonly addedAt?: string;
}

export interface MarkAsSeenInput extends LibraryTelemetryOptions {
  readonly tmdbId: number;
  readonly mediaType: MediaType;
  readonly title: string;
  readonly posterPath?: string | null;
  readonly genreIds?: readonly number[];
  readonly overview?: string;
  readonly originalLanguage?: string;
  readonly voteAverage?: number | null;
  readonly feedback?: FeedbackType;
  readonly watchedAt?: string;
}

export interface TrackRecommendationEventInput
  extends RecommendationEventInputItem {
  readonly dedupeKey?: string;
  readonly allowDuplicateImpression?: boolean;
}

export interface TrackEventResult {
  readonly status: "sent" | "deduped" | "skipped_guest" | "failed";
  readonly acceptedCount: number;
  readonly errorMessage: string | null;
}

export interface LibraryMutationResult<T> {
  readonly ok: boolean;
  readonly item: T | null;
  readonly error: string | null;
}

export interface LibraryDeleteResult {
  readonly ok: boolean;
  readonly deleted: boolean;
  readonly error: string | null;
}

export interface UpdatePreferencesInput {
  readonly preferredGenres?: readonly number[];
  readonly preferredLanguages?: readonly string[];
  readonly region?: SupportedRegion;
  readonly onboardingCompleted?: boolean;
}

export interface PreferencesMutationResult {
  readonly ok: boolean;
  readonly preferences: UserPreferences;
  readonly error: string | null;
}

export interface UseUserLibraryOptions {
  readonly storage?: StorageLike | null;
  readonly fetchFn?: FetchLike;
  readonly autoSyncOnAuth?: boolean;
  readonly includeProfile?: boolean;
  readonly pageSize?: number;
  readonly maxPages?: number;
  readonly now?: () => number;
}

export interface UseUserLibraryResult {
  readonly watchlist: readonly WatchlistEntry[];
  readonly seenHistory: readonly SeenMediaEntry[];
  readonly preferences: UserPreferences;
  readonly preferencesLoaded: boolean;
  readonly preferencesLoading: boolean;
  readonly preferencesError: string | null;
  readonly isLoading: boolean;
  readonly isSyncing: boolean;
  readonly syncStatus: LibrarySyncStatus;
  readonly lastSyncResult: GuestSyncRunResult | null;
  readonly error: string | null;
  readonly isAuthenticated: boolean;
  readonly userId: string | null;
  readonly authTransitionState: LibraryAuthTransitionState;
  readonly storageAvailable: boolean;
  readonly addToWatchlist: (
    input: AddToWatchlistInput,
  ) => Promise<LibraryMutationResult<WatchlistEntry>>;
  readonly removeFromWatchlist: (
    key: MediaItemKey,
    options?: LibraryTelemetryOptions,
  ) => Promise<LibraryDeleteResult>;
  readonly markAsSeen: (
    input: MarkAsSeenInput,
  ) => Promise<LibraryMutationResult<SeenMediaEntry>>;
  readonly removeFromSeen: (key: MediaItemKey) => Promise<LibraryDeleteResult>;
  readonly updatePreferences: (
    input: UpdatePreferencesInput,
  ) => Promise<PreferencesMutationResult>;
  readonly refreshPreferences: () => Promise<void>;
  readonly isInWatchlist: (tmdbId: number, mediaType: MediaType) => boolean;
  readonly isSeen: (tmdbId: number, mediaType: MediaType) => boolean;
  readonly getSeenEntry: (
    tmdbId: number,
    mediaType: MediaType,
  ) => SeenMediaEntry | null;
  readonly syncGuestData: () => Promise<GuestSyncRunResult>;
  readonly refreshLibrary: () => Promise<void>;
  readonly trackEvent: (
    input: TrackRecommendationEventInput,
  ) => Promise<TrackEventResult>;
  readonly trackEventsBatch: (
    events: readonly TrackRecommendationEventInput[],
  ) => Promise<TrackEventResult>;
  readonly clearError: () => void;
}

function compositeMediaKey(mediaType: MediaType, tmdbId: number): string {
  return `${mediaType}:${tmdbId}`;
}

function resolveFetch(explicitFetch?: FetchLike): FetchLike {
  if (explicitFetch) {
    return explicitFetch;
  }
  return (...args) => globalThis.fetch(...args);
}

interface ItemMutationQueueEntry {
  readonly generation: number;
  readonly latestOpKind: "add" | "del";
  readonly latestFingerprint: string;
  readonly latestOpPromise: Promise<unknown>;
  readonly tailPromise: Promise<unknown>;
}

function findEntryByKey<T extends MediaItemKey>(
  list: readonly T[],
  tmdbId: number,
  mediaType: MediaType,
): T | null {
  const targetKey = compositeMediaKey(mediaType, tmdbId);
  return (
    list.find(
      (item) => compositeMediaKey(item.mediaType, item.tmdbId) === targetKey,
    ) ?? null
  );
}

function upsertEntryByKey<T extends MediaItemKey>(
  list: readonly T[],
  entry: T,
): T[] {
  const targetKey = compositeMediaKey(entry.mediaType, entry.tmdbId);
  const filtered = list.filter(
    (item) => compositeMediaKey(item.mediaType, item.tmdbId) !== targetKey,
  );
  return [entry, ...filtered];
}

function removeEntryByKey<T extends MediaItemKey>(
  list: readonly T[],
  tmdbId: number,
  mediaType: MediaType,
): T[] {
  const targetKey = compositeMediaKey(mediaType, tmdbId);
  return list.filter(
    (item) => compositeMediaKey(item.mediaType, item.tmdbId) !== targetKey,
  );
}

async function extractSafeApiErrorMessage(
  response: Response,
  fallback: string,
): Promise<string> {
  if (response.status === 401) {
    return "Your session has expired. Please sign in again.";
  }
  try {
    const parsed: unknown = await response.json();
    if (
      typeof parsed === "object" &&
      parsed !== null &&
      "error" in parsed &&
      typeof (parsed as { error?: { message?: unknown } }).error?.message ===
        "string"
    ) {
      return (parsed as { error: { message: string } }).error.message;
    }
  } catch {
    // Non-JSON error bodies fall back to safe generic message.
  }
  return fallback;
}

function mapSyncRunStatus(status: GuestSyncRunResult["status"]): LibrarySyncStatus {
  if (status === "no_pending_data") {
    return "idle";
  }
  return status;
}

function cloneDefaultUserPreferences(): UserPreferences {
  return {
    preferredGenres: [...DEFAULT_USER_PREFERENCES.preferredGenres],
    preferredLanguages: [...DEFAULT_USER_PREFERENCES.preferredLanguages],
    region: DEFAULT_USER_PREFERENCES.region,
    onboardingCompleted: DEFAULT_USER_PREFERENCES.onboardingCompleted,
  };
}

function normalizePreferencesUpdateInput(
  input: UpdatePreferencesInput,
): UpdatePreferencesInput {
  return {
    ...(input.preferredGenres !== undefined
      ? {
          preferredGenres: Array.from(new Set(input.preferredGenres)),
        }
      : {}),
    ...(input.preferredLanguages !== undefined
      ? {
          preferredLanguages: Array.from(
            new Set(
              input.preferredLanguages
                .map((lang) => lang.trim().toLowerCase())
                .filter((lang) => lang.length >= 2 && lang !== "all"),
            ),
          ),
        }
      : {}),
    ...(input.region !== undefined ? { region: input.region } : {}),
    ...(input.onboardingCompleted !== undefined
      ? { onboardingCompleted: input.onboardingCompleted }
      : {}),
  };
}

function mapCloudProfilePreferences(raw: unknown): UserPreferences {
  const parsed = libraryProfileResponseSchema.parse(raw);
  return {
    preferredGenres: Array.from(new Set(parsed.preferences.preferredGenres)),
    preferredLanguages: Array.from(
      new Set(
        parsed.preferences.preferredLanguages
          .map((lang) => lang.trim().toLowerCase())
          .filter((lang) => lang.length >= 2 && lang !== "all"),
      ),
    ),
    region: parsed.preferences.region,
    onboardingCompleted: parsed.preferences.onboardingCompleted,
  };
}

const CLOUD_LIBRARY_FETCH_TIMEOUT_MS = 8_000;

async function fetchWithBoundedTimeout(
  fetchFn: FetchLike,
  input: string,
  init: RequestInit,
  timeoutMs = CLOUD_LIBRARY_FETCH_TIMEOUT_MS,
): Promise<Response> {
  if (init.signal) {
    return fetchFn(input, init);
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetchFn(input, {
      ...init,
      signal: controller.signal,
    });
  } finally {
    clearTimeout(timer);
  }
}

async function fetchPaginatedCloudCollection<T extends MediaItemKey>(
  fetchFn: FetchLike,
  endpoint: "/api/library/watchlist" | "/api/library/seen",
  validatePage: (raw: unknown) => {
    readonly items: readonly T[];
    readonly pagination: {
      readonly page: number;
      readonly totalPages: number;
    };
  },
  pageSize: number,
  maxPages: number,
): Promise<T[]> {
  const collected = new Map<string, T>();
  let page = 1;

  while (page <= maxPages) {
    const res = await fetchWithBoundedTimeout(
      fetchFn,
      `${endpoint}?page=${page}&pageSize=${pageSize}`,
      {
        method: "GET",
        cache: "no-store",
      },
    );

    if (!res.ok) {
      const msg = await extractSafeApiErrorMessage(
        res,
        `Failed to load library data (HTTP ${res.status}).`,
      );
      throw new Error(msg);
    }

    const parsed = validatePage(await res.json());
    for (const item of parsed.items) {
      collected.set(compositeMediaKey(item.mediaType, item.tmdbId), item);
    }

    if (page >= parsed.pagination.totalPages || parsed.items.length === 0) {
      break;
    }
    page += 1;
  }

  return Array.from(collected.values());
}

/**
 * Unified React client hook managing Watchlist, Seen History, Guest-to-Cloud
 * Synchronization, Account Switching Isolation, Optimistic Rollbacks, and
 * Non-Blocking Recommendation Telemetry.
 */
export function useUserLibrary(
  options: UseUserLibraryOptions = {},
): UseUserLibraryResult {
  const { status: authStatus, user, syncResult: authSyncResult } = useAuth();

  const effectiveStorage = useMemo(
    () => resolveBrowserStorage(options.storage),
    [options.storage],
  );
  const fetchFn = useMemo(
    () => resolveFetch(options.fetchFn),
    [options.fetchFn],
  );
  const now = useMemo(() => options.now ?? (() => Date.now()), [options.now]);
  const autoSyncOnAuth = options.autoSyncOnAuth ?? true;
  const includeProfile = options.includeProfile ?? false;
  const pageSize = Math.min(
    MAX_LIBRARY_PAGE_SIZE,
    Math.max(1, Math.trunc(options.pageSize ?? MAX_LIBRARY_PAGE_SIZE)),
  );
  const maxPages = Math.min(
    MAX_LIBRARY_PAGE,
    Math.max(1, Math.trunc(options.maxPages ?? 50)),
  );

  const isAuthenticated = authStatus === "authenticated" && user !== null;
  const activeUserId = isAuthenticated ? user.id : null;

  const [watchlist, setWatchlist] = useState<readonly WatchlistEntry[]>([]);
  const [seenHistory, setSeenHistory] = useState<readonly SeenMediaEntry[]>([]);
  const [preferences, setPreferences] = useState<UserPreferences>(
    cloneDefaultUserPreferences,
  );
  const [preferencesLoaded, setPreferencesLoaded] = useState<boolean>(false);
  const [preferencesLoading, setPreferencesLoading] = useState<boolean>(false);
  const [preferencesError, setPreferencesError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [isSyncing, setIsSyncing] = useState<boolean>(false);
  const [syncStatus, setSyncStatus] = useState<LibrarySyncStatus>("idle");
  const [lastSyncResult, setLastSyncResult] =
    useState<GuestSyncRunResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [authTransitionState, setAuthTransitionState] =
    useState<LibraryAuthTransitionState>("loading_auth");

  const mountedRef = useRef<boolean>(true);
  const watchlistRef = useRef<readonly WatchlistEntry[]>(watchlist);
  const seenHistoryRef = useRef<readonly SeenMediaEntry[]>(seenHistory);
  const preferencesRef = useRef<UserPreferences>(preferences);
  const activeUserIdRef = useRef<string | null>(activeUserId);
  const authStatusRef = useRef(authStatus);
  const requestGenRef = useRef<number>(0);
  const preferencesEpochRef = useRef<number>(0);

  const committedAuthRef = useRef<{
    resolvedOnce: boolean;
    userId: string | null;
  }>({
    resolvedOnce: false,
    userId: null,
  });

  const inflightTransitionRef = useRef<{
    key: string;
    promise: Promise<void>;
  } | null>(null);

  const inflightMutationsRef = useRef<Map<string, ItemMutationQueueEntry>>(
    new Map(),
  );
  const emittedDedupeKeysRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    activeUserIdRef.current = activeUserId;
    authStatusRef.current = authStatus;
  }, [activeUserId, authStatus]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const commitWatchlist = useCallback((next: readonly WatchlistEntry[]) => {
    watchlistRef.current = next;
    if (mountedRef.current) {
      setWatchlist(next);
    }
  }, []);

  const commitSeenHistory = useCallback((next: readonly SeenMediaEntry[]) => {
    seenHistoryRef.current = next;
    if (mountedRef.current) {
      setSeenHistory(next);
    }
  }, []);

  const commitPreferences = useCallback((next: UserPreferences) => {
    preferencesRef.current = next;
    if (mountedRef.current) {
      setPreferences(next);
    }
  }, []);

  const loadGuestSnapshotIntoState = useCallback(() => {
    const snapshot = readGuestLibrarySnapshot(effectiveStorage);
    commitWatchlist(snapshot.envelope.data.watchlist);
    commitSeenHistory(snapshot.envelope.data.seen);
    commitPreferences(snapshot.envelope.data.prefs);
    if (mountedRef.current) {
      setPreferencesLoaded(true);
      setPreferencesLoading(false);
      setPreferencesError(null);
      setIsLoading(false);
    }
  }, [commitPreferences, commitSeenHistory, commitWatchlist, effectiveStorage]);

  const fetchCloudProfilePreferences = useCallback(async (): Promise<UserPreferences> => {
    const res = await fetchWithBoundedTimeout(fetchFn, "/api/library/profile", {
      method: "GET",
      cache: "no-store",
    });

    if (!res.ok) {
      const msg = await extractSafeApiErrorMessage(
        res,
        `Failed to load profile preferences (HTTP ${res.status}).`,
      );
      throw new Error(msg);
    }

    return mapCloudProfilePreferences(await res.json());
  }, [fetchFn]);

  const loadCloudLibrary = useCallback(
    async (targetUserId: string, gen: number): Promise<void> => {
      if (includeProfile && mountedRef.current) {
        setPreferencesLoading(true);
        setPreferencesError(null);
      }

      const [cloudWatchlist, cloudSeen, cloudPreferences] = await Promise.all([
        fetchPaginatedCloudCollection(
          fetchFn,
          "/api/library/watchlist",
          (raw) => watchlistListResponseSchema.parse(raw),
          pageSize,
          maxPages,
        ),
        fetchPaginatedCloudCollection(
          fetchFn,
          "/api/library/seen",
          (raw) => seenListResponseSchema.parse(raw),
          pageSize,
          maxPages,
        ),
        includeProfile ? fetchCloudProfilePreferences() : Promise.resolve(null),
      ]);

      if (
        !mountedRef.current ||
        activeUserIdRef.current !== targetUserId ||
        requestGenRef.current !== gen
      ) {
        return;
      }

      commitWatchlist(cloudWatchlist);
      commitSeenHistory(cloudSeen);
      if (cloudPreferences !== null) {
        commitPreferences(cloudPreferences);
        setPreferencesLoaded(true);
        setPreferencesLoading(false);
        setPreferencesError(null);
      }
    },
    [
      commitPreferences,
      commitSeenHistory,
      commitWatchlist,
      fetchCloudProfilePreferences,
      fetchFn,
      includeProfile,
      maxPages,
      pageSize,
    ],
  );

  // Manage authentication transitions:
  // - Initial guest load
  // - Guest -> Authenticated (automatic single-flight sync + cloud load)
  // - Account switching (userA -> userB: clear userA state, zero cross-account merge)
  // - Authenticated -> Guest sign-out (clear cloud state, load guest localStorage)
  useEffect(() => {
    activeUserIdRef.current = activeUserId;
    authStatusRef.current = authStatus;

    if (authStatus === "loading") {
      if (mountedRef.current) {
        setAuthTransitionState("loading_auth");
        setIsLoading(true);
      }
      return;
    }

    const previousState = committedAuthRef.current;
    const transitionKey = `${previousState.resolvedOnce ? (previousState.userId ?? "guest") : "init"}->${activeUserId ?? "guest"}`;

    if (
      previousState.resolvedOnce &&
      previousState.userId === activeUserId
    ) {
      return;
    }

    // Re-use an identical transition already started during React Strict Mode
    if (inflightTransitionRef.current?.key === transitionKey) {
      return;
    }

    const previousUserId = previousState.resolvedOnce
      ? previousState.userId
      : null;

    committedAuthRef.current = {
      resolvedOnce: true,
      userId: activeUserId,
    };

    const gen = ++requestGenRef.current;
    preferencesEpochRef.current += 1;
    inflightMutationsRef.current.clear();
    emittedDedupeKeysRef.current.clear();

    // Guest mode / signed out
    if (activeUserId === null) {
      if (mountedRef.current) {
        setLastSyncResult(null);
        setSyncStatus("idle");
        setIsSyncing(false);
        setError(null);
        setPreferencesError(null);
        setAuthTransitionState(previousUserId !== null ? "signed_out" : "idle");
      }
      loadGuestSnapshotIntoState();
      return;
    }

    // Authenticated transition (either guest -> userA OR userA -> userB)
    const isAccountSwitch =
      previousUserId !== null && previousUserId !== activeUserId;
    const isGuestToAuth = previousUserId === null;

    // Immediately clear previous user's or guest's in-memory UI state to prevent leakage
    commitWatchlist([]);
    commitSeenHistory([]);
    commitPreferences(cloneDefaultUserPreferences());
    if (mountedRef.current) {
      setPreferencesLoaded(false);
      setPreferencesLoading(includeProfile);
      setPreferencesError(null);
      setError(null);
      setIsLoading(true);
      if (isAccountSwitch) {
        setLastSyncResult(null);
        setSyncStatus("idle");
        setIsSyncing(false);
        setAuthTransitionState("account_switched");
      } else {
        setAuthTransitionState("guest_to_authenticated");
      }
    }

    const runTransition = (async () => {
      try {
        // Only run guest-to-cloud sync when transitioning from unauthenticated/guest,
        // NEVER across authenticated account switches (userA -> userB).
        if (isGuestToAuth && autoSyncOnAuth) {
          if (mountedRef.current && activeUserIdRef.current === activeUserId) {
            setIsSyncing(true);
            setSyncStatus("syncing");
          }

          const transitionSync = await handleGuestToAuthenticatedTransition({
            previousUserId: null,
            nextUserId: activeUserId,
            storage: effectiveStorage,
            fetchFn,
            now,
          });

          if (
            !mountedRef.current ||
            activeUserIdRef.current !== activeUserId ||
            requestGenRef.current !== gen
          ) {
            return;
          }

          const resolvedSync = transitionSync ?? authSyncResult ?? null;
          setIsSyncing(false);
          if (resolvedSync) {
            setLastSyncResult(resolvedSync);
            setSyncStatus(mapSyncRunStatus(resolvedSync.status));
            if (
              resolvedSync.status === "partial" ||
              resolvedSync.status === "failed" ||
              resolvedSync.status === "verification_failed"
            ) {
              setError(
                resolvedSync.errorMessage ??
                  "Guest library sync did not fully complete; local data has been preserved.",
              );
            }
          } else {
            setSyncStatus("idle");
          }
        }

        await loadCloudLibrary(activeUserId, gen);
      } catch (err) {
        if (
          mountedRef.current &&
          activeUserIdRef.current === activeUserId &&
          requestGenRef.current === gen
        ) {
          const message =
            err instanceof Error ? err.message : "Failed to load user library.";
          setError(message);
          if (includeProfile) {
            setPreferencesError(message);
            setPreferencesLoading(false);
          }
        }
      } finally {
        if (inflightTransitionRef.current?.key === transitionKey) {
          inflightTransitionRef.current = null;
        }
        if (
          mountedRef.current &&
          activeUserIdRef.current === activeUserId &&
          requestGenRef.current === gen
        ) {
          setIsSyncing(false);
          setIsLoading(false);
          if (includeProfile) {
            setPreferencesLoading(false);
          }
        }
      }
    })();

    inflightTransitionRef.current = {
      key: transitionKey,
      promise: runTransition,
    };
  }, [
    activeUserId,
    authStatus,
    authSyncResult,
    autoSyncOnAuth,
    commitPreferences,
    commitSeenHistory,
    commitWatchlist,
    effectiveStorage,
    fetchFn,
    includeProfile,
    loadCloudLibrary,
    loadGuestSnapshotIntoState,
    now,
  ]);

  const sendTelemetryPayload = useCallback(
    async (
      events: readonly TrackRecommendationEventInput[],
    ): Promise<TrackEventResult> => {
      if (activeUserIdRef.current === null) {
        return {
          status: "skipped_guest",
          acceptedCount: 0,
          errorMessage: null,
        };
      }

      if (events.length === 0) {
        return {
          status: "deduped",
          acceptedCount: 0,
          errorMessage: null,
        };
      }

      const itemSchema = createRecommendationEventItemSchema(now);
      const userIdSnapshot = activeUserIdRef.current;
      const sanitizedEvents: RecommendationEventInputItem[] = [];

      for (const rawEvent of events) {
        const {
          dedupeKey: explicitDedupeKey,
          allowDuplicateImpression,
          ...candidate
        } = rawEvent;

        const validated = itemSchema.safeParse(candidate);
        if (!validated.success) {
          return {
            status: "failed",
            acceptedCount: 0,
            errorMessage: "Invalid recommendation interaction event payload.",
          };
        }

        const effectiveDedupeKey =
          explicitDedupeKey ??
          (validated.data.eventType === "impression" && !allowDuplicateImpression
            ? `impression:${userIdSnapshot}:${validated.data.mediaType}:${validated.data.tmdbId}:${validated.data.rankPosition ?? "none"}`
            : undefined);

        if (effectiveDedupeKey) {
          if (emittedDedupeKeysRef.current.has(effectiveDedupeKey)) {
            continue;
          }
          emittedDedupeKeysRef.current.add(effectiveDedupeKey);
        }

        sanitizedEvents.push(validated.data);
      }

      if (sanitizedEvents.length === 0) {
        return {
          status: "deduped",
          acceptedCount: 0,
          errorMessage: null,
        };
      }

      try {
        const body =
          sanitizedEvents.length === 1
            ? sanitizedEvents[0]
            : { events: sanitizedEvents.slice(0, MAX_RECOMMENDATION_EVENTS_BATCH) };

        const response = await fetchFn("/api/events", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
          cache: "no-store",
        });

        if (!response.ok) {
          const message = await extractSafeApiErrorMessage(
            response,
            `Telemetry request failed (HTTP ${response.status}).`,
          );
          return {
            status: "failed",
            acceptedCount: 0,
            errorMessage: message,
          };
        }

        const parsed = eventsApiResponseSchema.parse(await response.json());
        return {
          status: "sent",
          acceptedCount: parsed.acceptedCount,
          errorMessage: null,
        };
      } catch (err) {
        return {
          status: "failed",
          acceptedCount: 0,
          errorMessage:
            err instanceof Error
              ? err.message
              : "Failed to submit interaction telemetry.",
        };
      }
    },
    [fetchFn, now],
  );

  const trackEvent = useCallback(
    async (input: TrackRecommendationEventInput): Promise<TrackEventResult> => {
      return sendTelemetryPayload([input]);
    },
    [sendTelemetryPayload],
  );

  const trackEventsBatch = useCallback(
    async (
      events: readonly TrackRecommendationEventInput[],
    ): Promise<TrackEventResult> => {
      return sendTelemetryPayload(events);
    },
    [sendTelemetryPayload],
  );

  const refreshLibrary = useCallback(async (): Promise<void> => {
    const currentUserId = activeUserIdRef.current;
    if (authStatusRef.current === "loading") {
      return;
    }

    if (currentUserId === null) {
      if (mountedRef.current) {
        setError(null);
      }
      loadGuestSnapshotIntoState();
      return;
    }

    const gen = ++requestGenRef.current;
    if (mountedRef.current) {
      setError(null);
      setIsLoading(true);
    }

    try {
      await loadCloudLibrary(currentUserId, gen);
    } catch (err) {
      if (
        mountedRef.current &&
        activeUserIdRef.current === currentUserId &&
        requestGenRef.current === gen
      ) {
        setError(
          err instanceof Error ? err.message : "Failed to refresh library.",
        );
      }
    } finally {
      if (
        mountedRef.current &&
        activeUserIdRef.current === currentUserId &&
        requestGenRef.current === gen
      ) {
        setIsLoading(false);
      }
    }
  }, [loadCloudLibrary, loadGuestSnapshotIntoState]);

  const syncGuestData = useCallback(async (): Promise<GuestSyncRunResult> => {
    const currentUserId = activeUserIdRef.current;
    if (currentUserId === null) {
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
        errorMessage: "Sign in to synchronize guest library data.",
      };
    }

    const gen = ++requestGenRef.current;
    if (mountedRef.current) {
      setIsSyncing(true);
      setSyncStatus("syncing");
      setError(null);
    }

    try {
      const result = await syncGuestLibraryToCloud({
        userId: currentUserId,
        storage: effectiveStorage,
        fetchFn,
        now,
      });

      if (mountedRef.current && activeUserIdRef.current === currentUserId) {
        setLastSyncResult(result);
        setSyncStatus(mapSyncRunStatus(result.status));
        if (
          result.status === "partial" ||
          result.status === "failed" ||
          result.status === "verification_failed"
        ) {
          setError(
            result.errorMessage ??
              "Guest library synchronization did not complete.",
          );
        }
        await loadCloudLibrary(currentUserId, gen);
      }

      return result;
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : "Guest library synchronization failed.";
      if (mountedRef.current && activeUserIdRef.current === currentUserId) {
        setSyncStatus("failed");
        setError(message);
      }
      return {
        status: "failed",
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
        errorMessage: message,
      };
    } finally {
      if (mountedRef.current && activeUserIdRef.current === currentUserId) {
        setIsSyncing(false);
      }
    }
  }, [effectiveStorage, fetchFn, loadCloudLibrary, now]);

  const enqueueAuthenticatedItemMutation = useCallback(
    <TEntry extends MediaItemKey, TResult>(params: {
      readonly queueKey: string;
      readonly opKind: "add" | "del";
      readonly fingerprint: string;
      readonly targetUserId: string;
      readonly tmdbId: number;
      readonly mediaType: MediaType;
      readonly getList: () => readonly TEntry[];
      readonly commitList: (next: readonly TEntry[]) => void;
      readonly optimisticApply: (current: readonly TEntry[]) => readonly TEntry[];
      readonly executeNetwork: () => Promise<{
        readonly committedEntry: TEntry | null;
        readonly result: TResult;
      }>;
      readonly buildFailureResult: (message: string) => TResult;
      readonly fallbackErrorMessage: string;
    }): Promise<TResult> => {
      const {
        queueKey,
        opKind,
        fingerprint,
        targetUserId,
        tmdbId,
        mediaType,
        getList,
        commitList,
        optimisticApply,
        executeNetwork,
        buildFailureResult,
        fallbackErrorMessage,
      } = params;

      const existing = inflightMutationsRef.current.get(queueKey);
      if (
        existing &&
        existing.latestOpKind === opKind &&
        existing.latestFingerprint === fingerprint
      ) {
        return existing.latestOpPromise as Promise<TResult>;
      }

      const generation = (existing?.generation ?? 0) + 1;
      const initialBaseline = existing
        ? null
        : findEntryByKey(getList(), tmdbId, mediaType);

      if (mountedRef.current) {
        setError(null);
      }
      commitList(optimisticApply(getList()));

      const internalPromise = (async (): Promise<{
        readonly result: TResult;
        readonly confirmedEntry: TEntry | null;
      }> => {
        let baselineEntry: TEntry | null = initialBaseline;
        if (existing) {
          try {
            baselineEntry = (await existing.tailPromise) as TEntry | null;
          } catch {
            baselineEntry = null;
          }
        }

        if (activeUserIdRef.current !== targetUserId) {
          return {
            result: buildFailureResult(
              "Active session changed before mutation completed.",
            ),
            confirmedEntry: baselineEntry,
          };
        }

        try {
          const outcome = await executeNetwork();
          const activeQueue = inflightMutationsRef.current.get(queueKey);
          const isLatestForItem = activeQueue?.generation === generation;

          if (
            mountedRef.current &&
            activeUserIdRef.current === targetUserId &&
            isLatestForItem
          ) {
            if (outcome.committedEntry !== null) {
              commitList(upsertEntryByKey(getList(), outcome.committedEntry));
            } else {
              commitList(removeEntryByKey(getList(), tmdbId, mediaType));
            }
          }

          return {
            result: outcome.result,
            confirmedEntry: outcome.committedEntry,
          };
        } catch (err) {
          const message =
            err instanceof Error ? err.message : fallbackErrorMessage;
          const activeQueue = inflightMutationsRef.current.get(queueKey);
          const isLatestForItem = activeQueue?.generation === generation;

          if (activeUserIdRef.current === targetUserId && isLatestForItem) {
            const rolledBack =
              baselineEntry !== null
                ? upsertEntryByKey(getList(), baselineEntry)
                : removeEntryByKey(getList(), tmdbId, mediaType);
            commitList(rolledBack);
            if (mountedRef.current) {
              setError(message);
            }
          }

          return {
            result: buildFailureResult(message),
            confirmedEntry: baselineEntry,
          };
        } finally {
          const activeQueue = inflightMutationsRef.current.get(queueKey);
          if (activeQueue?.generation === generation) {
            inflightMutationsRef.current.delete(queueKey);
          }
        }
      })();

      const opPromise = internalPromise.then((outcome) => outcome.result);
      const tailPromise = internalPromise.then(
        (outcome) => outcome.confirmedEntry,
      );

      inflightMutationsRef.current.set(queueKey, {
        generation,
        latestOpKind: opKind,
        latestFingerprint: fingerprint,
        latestOpPromise: opPromise,
        tailPromise,
      });

      return opPromise;
    },
    [],
  );

  const addToWatchlist = useCallback(
    async (
      input: AddToWatchlistInput,
    ): Promise<LibraryMutationResult<WatchlistEntry>> => {
      const { telemetry, ...rawPayload } = input;
      const validated = watchlistUpsertRequestSchema.safeParse(rawPayload);
      if (!validated.success) {
        const message =
          validated.error.issues[0]?.message ?? "Invalid watchlist entry.";
        if (mountedRef.current) {
          setError(message);
        }
        return { ok: false, item: null, error: message };
      }

      const payload = validated.data;
      const nowIso = new Date(now()).toISOString();
      const optimisticEntry: WatchlistEntry = {
        tmdbId: payload.tmdbId,
        mediaType: payload.mediaType,
        title: payload.title,
        posterPath: payload.posterPath ?? null,
        genreIds: payload.genreIds ?? [],
        addedAt: payload.addedAt
          ? new Date(Date.parse(payload.addedAt)).toISOString()
          : nowIso,
      };

      const targetUserId = activeUserIdRef.current;

      // Guest mode persistence: write before committing state so failed writes roll back cleanly.
      if (targetUserId === null) {
        if (mountedRef.current) {
          setError(null);
        }
        const nextWatchlist = upsertEntryByKey(
          watchlistRef.current,
          optimisticEntry,
        );
        if (effectiveStorage) {
          try {
            const snapshot = readGuestLibrarySnapshot(effectiveStorage);
            writeGuestLibraryData(
              {
                seen: snapshot.envelope.data.seen,
                watchlist: nextWatchlist,
                prefs: snapshot.envelope.data.prefs,
              },
              effectiveStorage,
              nowIso,
            );
          } catch {
            const msg = "Unable to persist watchlist entry to browser storage.";
            if (mountedRef.current) {
              setError(msg);
            }
            return { ok: false, item: null, error: msg };
          }
        }
        commitWatchlist(nextWatchlist);
        return { ok: true, item: optimisticEntry, error: null };
      }

      const queueKey = `watchlist:${targetUserId}:${compositeMediaKey(payload.mediaType, payload.tmdbId)}`;
      return enqueueAuthenticatedItemMutation<
        WatchlistEntry,
        LibraryMutationResult<WatchlistEntry>
      >({
        queueKey,
        opKind: "add",
        fingerprint: "add",
        targetUserId,
        tmdbId: payload.tmdbId,
        mediaType: payload.mediaType,
        getList: () => watchlistRef.current,
        commitList: commitWatchlist,
        optimisticApply: (current) => upsertEntryByKey(current, optimisticEntry),
        executeNetwork: async () => {
          const response = await fetchFn("/api/library/watchlist", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
            cache: "no-store",
          });

          if (!response.ok) {
            throw new Error(
              await extractSafeApiErrorMessage(
                response,
                `Failed to save watchlist entry (HTTP ${response.status}).`,
              ),
            );
          }

          const parsed = watchlistMutationResponseSchema.parse(
            await response.json(),
          );

          if (telemetry) {
            void sendTelemetryPayload([
              {
                ...telemetry,
                tmdbId: parsed.item.tmdbId,
                mediaType: parsed.item.mediaType,
                eventType: "watchlist_add",
              },
            ]);
          }

          return {
            committedEntry: parsed.item,
            result: { ok: true, item: parsed.item, error: null },
          };
        },
        buildFailureResult: (message) => ({
          ok: false,
          item: null,
          error: message,
        }),
        fallbackErrorMessage: "Failed to save watchlist entry.",
      });
    },
    [
      commitWatchlist,
      effectiveStorage,
      enqueueAuthenticatedItemMutation,
      fetchFn,
      now,
      sendTelemetryPayload,
    ],
  );

  const removeFromWatchlist = useCallback(
    async (
      key: MediaItemKey,
      telemetryOptions?: LibraryTelemetryOptions,
    ): Promise<LibraryDeleteResult> => {
      if (!Number.isInteger(key.tmdbId) || key.tmdbId <= 0) {
        const msg = "Invalid TMDB identifier.";
        if (mountedRef.current) {
          setError(msg);
        }
        return { ok: false, deleted: false, error: msg };
      }

      const targetUserId = activeUserIdRef.current;

      // Guest mode removal: persist before committing state so failed writes roll back cleanly.
      if (targetUserId === null) {
        if (mountedRef.current) {
          setError(null);
        }
        const existed = watchlistRef.current.some(
          (item) =>
            item.tmdbId === key.tmdbId && item.mediaType === key.mediaType,
        );
        const nextWatchlist = removeEntryByKey(
          watchlistRef.current,
          key.tmdbId,
          key.mediaType,
        );
        if (effectiveStorage) {
          try {
            const snapshot = readGuestLibrarySnapshot(effectiveStorage);
            writeGuestLibraryData(
              {
                seen: snapshot.envelope.data.seen,
                watchlist: nextWatchlist,
                prefs: snapshot.envelope.data.prefs,
              },
              effectiveStorage,
              new Date(now()).toISOString(),
            );
          } catch {
            const msg = "Unable to update guest watchlist in browser storage.";
            if (mountedRef.current) {
              setError(msg);
            }
            return { ok: false, deleted: false, error: msg };
          }
        }
        commitWatchlist(nextWatchlist);
        return { ok: true, deleted: existed, error: null };
      }

      const queueKey = `watchlist:${targetUserId}:${compositeMediaKey(key.mediaType, key.tmdbId)}`;
      return enqueueAuthenticatedItemMutation<
        WatchlistEntry,
        LibraryDeleteResult
      >({
        queueKey,
        opKind: "del",
        fingerprint: "del",
        targetUserId,
        tmdbId: key.tmdbId,
        mediaType: key.mediaType,
        getList: () => watchlistRef.current,
        commitList: commitWatchlist,
        optimisticApply: (current) =>
          removeEntryByKey(current, key.tmdbId, key.mediaType),
        executeNetwork: async () => {
          const response = await fetchFn(
            `/api/library/watchlist?tmdbId=${key.tmdbId}&mediaType=${key.mediaType}`,
            {
              method: "DELETE",
              cache: "no-store",
            },
          );

          if (!response.ok) {
            throw new Error(
              await extractSafeApiErrorMessage(
                response,
                `Failed to remove watchlist entry (HTTP ${response.status}).`,
              ),
            );
          }

          const parsed = libraryDeleteResponseSchema.parse(
            await response.json(),
          );

          if (telemetryOptions?.telemetry) {
            void sendTelemetryPayload([
              {
                ...telemetryOptions.telemetry,
                tmdbId: key.tmdbId,
                mediaType: key.mediaType,
                eventType: "watchlist_remove",
              },
            ]);
          }

          return {
            committedEntry: null,
            result: { ok: true, deleted: parsed.deleted, error: null },
          };
        },
        buildFailureResult: (message) => ({
          ok: false,
          deleted: false,
          error: message,
        }),
        fallbackErrorMessage: "Failed to remove watchlist entry.",
      });
    },
    [
      commitWatchlist,
      effectiveStorage,
      enqueueAuthenticatedItemMutation,
      fetchFn,
      now,
      sendTelemetryPayload,
    ],
  );

  const markAsSeen = useCallback(
    async (
      input: MarkAsSeenInput,
    ): Promise<LibraryMutationResult<SeenMediaEntry>> => {
      const { telemetry, ...rawPayload } = input;
      const validated = seenUpsertRequestSchema.safeParse(rawPayload);
      if (!validated.success) {
        const message =
          validated.error.issues[0]?.message ?? "Invalid seen-history entry.";
        if (mountedRef.current) {
          setError(message);
        }
        return { ok: false, item: null, error: message };
      }

      const payload = validated.data;
      const nowIso = new Date(now()).toISOString();
      const optimisticEntry: SeenMediaEntry = {
        tmdbId: payload.tmdbId,
        mediaType: payload.mediaType,
        title: payload.title,
        posterPath: payload.posterPath ?? null,
        genreIds: payload.genreIds ?? [],
        overview: payload.overview ?? "",
        originalLanguage: payload.originalLanguage ?? "",
        voteAverage: payload.voteAverage ?? 0,
        // Preserve neutral default consumption semantics (never upgrade mark_seen to like)
        feedback: payload.feedback ?? "neutral",
        watchedAt: payload.watchedAt
          ? new Date(Date.parse(payload.watchedAt)).toISOString()
          : nowIso,
      };

      const targetUserId = activeUserIdRef.current;

      // Guest mode persistence: write before committing state so failed writes roll back cleanly.
      if (targetUserId === null) {
        if (mountedRef.current) {
          setError(null);
        }
        const nextSeen = upsertEntryByKey(seenHistoryRef.current, optimisticEntry);
        if (effectiveStorage) {
          try {
            const snapshot = readGuestLibrarySnapshot(effectiveStorage);
            writeGuestLibraryData(
              {
                seen: nextSeen,
                watchlist: snapshot.envelope.data.watchlist,
                prefs: snapshot.envelope.data.prefs,
              },
              effectiveStorage,
              nowIso,
            );
          } catch {
            const msg = "Unable to persist seen entry to browser storage.";
            if (mountedRef.current) {
              setError(msg);
            }
            return { ok: false, item: null, error: msg };
          }
        }
        commitSeenHistory(nextSeen);
        return { ok: true, item: optimisticEntry, error: null };
      }

      const queueKey = `seen:${targetUserId}:${compositeMediaKey(payload.mediaType, payload.tmdbId)}`;
      return enqueueAuthenticatedItemMutation<
        SeenMediaEntry,
        LibraryMutationResult<SeenMediaEntry>
      >({
        queueKey,
        opKind: "add",
        fingerprint: `add:${optimisticEntry.feedback}`,
        targetUserId,
        tmdbId: payload.tmdbId,
        mediaType: payload.mediaType,
        getList: () => seenHistoryRef.current,
        commitList: commitSeenHistory,
        optimisticApply: (current) => upsertEntryByKey(current, optimisticEntry),
        executeNetwork: async () => {
          const response = await fetchFn("/api/library/seen", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
            cache: "no-store",
          });

          if (!response.ok) {
            throw new Error(
              await extractSafeApiErrorMessage(
                response,
                `Failed to save seen entry (HTTP ${response.status}).`,
              ),
            );
          }

          const parsed = seenMutationResponseSchema.parse(await response.json());

          if (telemetry) {
            const mappedEventType =
              parsed.item.feedback === "like"
                ? "like"
                : parsed.item.feedback === "dislike"
                  ? "dislike"
                  : "mark_seen";

            void sendTelemetryPayload([
              {
                ...telemetry,
                tmdbId: parsed.item.tmdbId,
                mediaType: parsed.item.mediaType,
                eventType: mappedEventType,
              },
            ]);
          }

          return {
            committedEntry: parsed.item,
            result: { ok: true, item: parsed.item, error: null },
          };
        },
        buildFailureResult: (message) => ({
          ok: false,
          item: null,
          error: message,
        }),
        fallbackErrorMessage: "Failed to save seen entry.",
      });
    },
    [
      commitSeenHistory,
      effectiveStorage,
      enqueueAuthenticatedItemMutation,
      fetchFn,
      now,
      sendTelemetryPayload,
    ],
  );

  const removeFromSeen = useCallback(
    async (key: MediaItemKey): Promise<LibraryDeleteResult> => {
      if (!Number.isInteger(key.tmdbId) || key.tmdbId <= 0) {
        const msg = "Invalid TMDB identifier.";
        if (mountedRef.current) {
          setError(msg);
        }
        return { ok: false, deleted: false, error: msg };
      }

      const targetUserId = activeUserIdRef.current;

      // Guest mode removal: persist before committing state so failed writes roll back cleanly.
      if (targetUserId === null) {
        if (mountedRef.current) {
          setError(null);
        }
        const existed = seenHistoryRef.current.some(
          (item) =>
            item.tmdbId === key.tmdbId && item.mediaType === key.mediaType,
        );
        const nextSeen = removeEntryByKey(
          seenHistoryRef.current,
          key.tmdbId,
          key.mediaType,
        );
        if (effectiveStorage) {
          try {
            const snapshot = readGuestLibrarySnapshot(effectiveStorage);
            writeGuestLibraryData(
              {
                seen: nextSeen,
                watchlist: snapshot.envelope.data.watchlist,
                prefs: snapshot.envelope.data.prefs,
              },
              effectiveStorage,
              new Date(now()).toISOString(),
            );
          } catch {
            const msg = "Unable to update guest seen history in browser storage.";
            if (mountedRef.current) {
              setError(msg);
            }
            return { ok: false, deleted: false, error: msg };
          }
        }
        commitSeenHistory(nextSeen);
        return { ok: true, deleted: existed, error: null };
      }

      const queueKey = `seen:${targetUserId}:${compositeMediaKey(key.mediaType, key.tmdbId)}`;
      return enqueueAuthenticatedItemMutation<
        SeenMediaEntry,
        LibraryDeleteResult
      >({
        queueKey,
        opKind: "del",
        fingerprint: "del",
        targetUserId,
        tmdbId: key.tmdbId,
        mediaType: key.mediaType,
        getList: () => seenHistoryRef.current,
        commitList: commitSeenHistory,
        optimisticApply: (current) =>
          removeEntryByKey(current, key.tmdbId, key.mediaType),
        executeNetwork: async () => {
          const response = await fetchFn(
            `/api/library/seen?tmdbId=${key.tmdbId}&mediaType=${key.mediaType}`,
            {
              method: "DELETE",
              cache: "no-store",
            },
          );

          if (!response.ok) {
            throw new Error(
              await extractSafeApiErrorMessage(
                response,
                `Failed to remove seen entry (HTTP ${response.status}).`,
              ),
            );
          }

          const parsed = libraryDeleteResponseSchema.parse(
            await response.json(),
          );
          return {
            committedEntry: null,
            result: { ok: true, deleted: parsed.deleted, error: null },
          };
        },
        buildFailureResult: (message) => ({
          ok: false,
          deleted: false,
          error: message,
        }),
        fallbackErrorMessage: "Failed to remove seen entry.",
      });
    },
    [
      commitSeenHistory,
      effectiveStorage,
      enqueueAuthenticatedItemMutation,
      fetchFn,
      now,
    ],
  );

  const watchlistKeySet = useMemo(() => {
    const set = new Set<string>();
    for (const item of watchlist) {
      set.add(compositeMediaKey(item.mediaType, item.tmdbId));
    }
    return set;
  }, [watchlist]);

  const seenEntryMap = useMemo(() => {
    const map = new Map<string, SeenMediaEntry>();
    for (const item of seenHistory) {
      map.set(compositeMediaKey(item.mediaType, item.tmdbId), item);
    }
    return map;
  }, [seenHistory]);

  const isInWatchlist = useCallback(
    (tmdbId: number, mediaType: MediaType): boolean =>
      watchlistKeySet.has(compositeMediaKey(mediaType, tmdbId)),
    [watchlistKeySet],
  );

  const isSeen = useCallback(
    (tmdbId: number, mediaType: MediaType): boolean =>
      seenEntryMap.has(compositeMediaKey(mediaType, tmdbId)),
    [seenEntryMap],
  );

  const getSeenEntry = useCallback(
    (tmdbId: number, mediaType: MediaType): SeenMediaEntry | null =>
      seenEntryMap.get(compositeMediaKey(mediaType, tmdbId)) ?? null,
    [seenEntryMap],
  );

  const clearError = useCallback(() => {
    setError(null);
    setPreferencesError(null);
  }, []);

  const refreshPreferences = useCallback(async (): Promise<void> => {
    const currentUserId = activeUserIdRef.current;
    if (authStatusRef.current === "loading") {
      return;
    }

    if (currentUserId === null) {
      const snapshot = readGuestLibrarySnapshot(effectiveStorage);
      commitPreferences(snapshot.envelope.data.prefs);
      if (mountedRef.current) {
        setPreferencesLoaded(true);
        setPreferencesLoading(false);
        setPreferencesError(null);
      }
      return;
    }

    const gen = ++requestGenRef.current;
    if (mountedRef.current) {
      setPreferencesLoading(true);
      setPreferencesError(null);
    }

    try {
      const cloudPrefs = await fetchCloudProfilePreferences();
      if (
        mountedRef.current &&
        activeUserIdRef.current === currentUserId &&
        requestGenRef.current === gen
      ) {
        commitPreferences(cloudPrefs);
        setPreferencesLoaded(true);
      }
    } catch (err) {
      if (
        mountedRef.current &&
        activeUserIdRef.current === currentUserId &&
        requestGenRef.current === gen
      ) {
        const message =
          err instanceof Error
            ? err.message
            : "Failed to load profile preferences.";
        setPreferencesError(message);
        setError(message);
      }
    } finally {
      if (
        mountedRef.current &&
        activeUserIdRef.current === currentUserId &&
        requestGenRef.current === gen
      ) {
        setPreferencesLoading(false);
      }
    }
  }, [commitPreferences, effectiveStorage, fetchCloudProfilePreferences]);

  const updatePreferences = useCallback(
    async (
      input: UpdatePreferencesInput,
    ): Promise<PreferencesMutationResult> => {
      const normalized = normalizePreferencesUpdateInput(input);
      const validated = profilePatchRequestSchema.safeParse(normalized);
      if (!validated.success) {
        const message =
          validated.error.issues[0]?.message ?? "Invalid preference values.";
        if (mountedRef.current) {
          setPreferencesError(message);
          setError(message);
        }
        return {
          ok: false,
          preferences: preferencesRef.current,
          error: message,
        };
      }

      const patchPayload = validated.data;
      const previousPrefs = preferencesRef.current;
      const optimisticPrefs: UserPreferences = {
        preferredGenres:
          patchPayload.preferredGenres ?? previousPrefs.preferredGenres,
        preferredLanguages:
          patchPayload.preferredLanguages ?? previousPrefs.preferredLanguages,
        region: patchPayload.region ?? previousPrefs.region,
        onboardingCompleted:
          patchPayload.onboardingCompleted ?? previousPrefs.onboardingCompleted,
      };

      const targetUserId = activeUserIdRef.current;
      const nowIso = new Date(now()).toISOString();

      // Guest mode persistence (preserves seen history and watchlist)
      if (targetUserId === null) {
        if (mountedRef.current) {
          setPreferencesError(null);
          setError(null);
        }
        let persistedPrefs = optimisticPrefs;
        if (effectiveStorage) {
          try {
            const snapshot = readGuestLibrarySnapshot(effectiveStorage);
            const mergedGuestPrefs: UserPreferences = {
              preferredGenres:
                patchPayload.preferredGenres ??
                snapshot.envelope.data.prefs.preferredGenres,
              preferredLanguages:
                patchPayload.preferredLanguages ??
                snapshot.envelope.data.prefs.preferredLanguages,
              region:
                patchPayload.region ?? snapshot.envelope.data.prefs.region,
              onboardingCompleted:
                patchPayload.onboardingCompleted ??
                snapshot.envelope.data.prefs.onboardingCompleted,
            };
            const written = writeGuestLibraryData(
              {
                seen: snapshot.envelope.data.seen,
                watchlist: snapshot.envelope.data.watchlist,
                prefs: mergedGuestPrefs,
              },
              effectiveStorage,
              nowIso,
            );
            persistedPrefs = written?.data.prefs ?? mergedGuestPrefs;
          } catch {
            const msg = "Unable to update guest preferences in browser storage.";
            if (mountedRef.current) {
              setPreferencesError(msg);
              setError(msg);
            }
            return {
              ok: false,
              preferences: previousPrefs,
              error: msg,
            };
          }
        }

        commitPreferences(persistedPrefs);
        if (mountedRef.current) {
          setPreferencesLoaded(true);
        }
        return {
          ok: true,
          preferences: persistedPrefs,
          error: null,
        };
      }

      // Authenticated mode via PATCH /api/library/profile (commit only after server confirmation
      // so failed writes never speculatively dismiss onboarding or skew recommendations)
      const opEpoch = ++preferencesEpochRef.current;
      if (mountedRef.current) {
        setPreferencesError(null);
        setError(null);
      }

      try {
        const res = await fetchFn("/api/library/profile", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(patchPayload),
          cache: "no-store",
        });

        if (!res.ok) {
          const message = await extractSafeApiErrorMessage(
            res,
            `Failed to save preferences (HTTP ${res.status}).`,
          );
          if (
            mountedRef.current &&
            activeUserIdRef.current === targetUserId &&
            preferencesEpochRef.current === opEpoch
          ) {
            setPreferencesError(message);
            setError(message);
          }
          return { ok: false, preferences: previousPrefs, error: message };
        }

        const authoritativePrefs = mapCloudProfilePreferences(await res.json());
        if (
          mountedRef.current &&
          activeUserIdRef.current === targetUserId &&
          preferencesEpochRef.current === opEpoch
        ) {
          commitPreferences(authoritativePrefs);
          setPreferencesLoaded(true);
          setPreferencesError(null);
        }
        return {
          ok: true,
          preferences: authoritativePrefs,
          error: null,
        };
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Failed to save preferences.";
        if (
          mountedRef.current &&
          activeUserIdRef.current === targetUserId &&
          preferencesEpochRef.current === opEpoch
        ) {
          setPreferencesError(message);
          setError(message);
        }
        return { ok: false, preferences: previousPrefs, error: message };
      }
    },
    [commitPreferences, effectiveStorage, fetchFn, now],
  );

  return {
    watchlist,
    seenHistory,
    preferences,
    preferencesLoaded,
    preferencesLoading,
    preferencesError,
    isLoading,
    isSyncing,
    syncStatus,
    lastSyncResult,
    error,
    isAuthenticated: activeUserId !== null,
    userId: activeUserId,
    authTransitionState,
    storageAvailable: effectiveStorage !== null,
    addToWatchlist,
    removeFromWatchlist,
    markAsSeen,
    removeFromSeen,
    updatePreferences,
    refreshPreferences,
    isInWatchlist,
    isSeen,
    getSeenEntry,
    syncGuestData,
    refreshLibrary,
    trackEvent,
    trackEventsBatch,
    clearError,
  };
}
