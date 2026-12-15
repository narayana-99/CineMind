import { act, renderHook, waitFor } from "@testing-library/react";
import fs from "node:fs";
import path from "node:path";
import { StrictMode, type ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AuthProvider } from "@/components/auth/AuthProvider";
import { useUserLibrary } from "@/hooks/use-user-library";
import {
  GUEST_LIBRARY_STORAGE_KEY,
  readGuestLibrarySnapshot,
  type StorageLike,
  writeGuestLibraryData,
} from "@/lib/guest/library-storage";
import type { CineMindBrowserClient } from "@/lib/supabase/client";
import type { SeenMediaEntry, WatchlistEntry } from "@/types/media";

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: vi.fn(),
    refresh: vi.fn(),
  }),
}));

function createMemoryStorage(): StorageLike & {
  dump: () => Record<string, string>;
} {
  const map = new Map<string, string>();
  return {
    getItem: (key) => map.get(key) ?? null,
    setItem: (key, value) => {
      map.set(key, value);
    },
    removeItem: (key) => {
      map.delete(key);
    },
    dump: () => Object.fromEntries(map.entries()),
  };
}

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

interface MockAuthController {
  readonly client: CineMindBrowserClient;
  readonly emitAuthChange: (
    event: "SIGNED_IN" | "SIGNED_OUT" | "USER_UPDATED" | "TOKEN_REFRESHED",
    nextUser: { id: string; email?: string | null } | null,
  ) => Promise<void>;
}

function createMockSupabaseAuthClient(
  initialUser: { id: string; email?: string | null } | null,
): MockAuthController {
  let currentUser = initialUser;
  const listeners = new Set<(event: string, session: unknown) => void>();

  const client = {
    auth: {
      getUser: vi.fn(async () => ({
        data: { user: currentUser },
        error: null,
      })),
      onAuthStateChange: vi.fn(
        (callback: (event: string, session: unknown) => void) => {
          listeners.add(callback);
          return {
            data: {
              subscription: {
                unsubscribe: () => {
                  listeners.delete(callback);
                },
              },
            },
          };
        },
      ),
      signOut: vi.fn(async () => ({ error: null })),
    },
  } as unknown as CineMindBrowserClient;

  return {
    client,
    emitAuthChange: async (event, nextUser) => {
      currentUser = nextUser;
      await act(async () => {
        for (const listener of listeners) {
          listener(event, nextUser ? { user: nextUser } : null);
        }
      });
    },
  };
}

function makeWatchlistEntry(
  tmdbId: number,
  mediaType: "movie" | "tv" = "movie",
  overrides: Partial<WatchlistEntry> = {},
): WatchlistEntry {
  return {
    tmdbId,
    mediaType,
    title: `${mediaType.toUpperCase()} Title ${tmdbId}`,
    posterPath: `/poster_${tmdbId}.jpg`,
    genreIds: [878, 18],
    addedAt: "2026-06-01T10:00:00.000Z",
    ...overrides,
  };
}

function makeSeenEntry(
  tmdbId: number,
  mediaType: "movie" | "tv" = "movie",
  overrides: Partial<SeenMediaEntry> = {},
): SeenMediaEntry {
  return {
    tmdbId,
    mediaType,
    title: `${mediaType.toUpperCase()} Seen ${tmdbId}`,
    posterPath: `/seen_${tmdbId}.jpg`,
    genreIds: [28, 18],
    overview: "Overview text.",
    originalLanguage: "en",
    voteAverage: 8.1,
    feedback: "neutral",
    watchedAt: "2026-06-01T12:00:00.000Z",
    ...overrides,
  };
}

function createWrapper(
  supabaseClient: CineMindBrowserClient | null,
  strict = false,
) {
  return function Wrapper({ children }: { readonly children: ReactNode }) {
    const inner = (
      <AuthProvider supabaseClient={supabaseClient}>{children}</AuthProvider>
    );
    return strict ? <StrictMode>{inner}</StrictMode> : inner;
  };
}

describe("useUserLibrary Hook (Task 11.11.6)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  describe("Guest-mode initialization, mutations & storage safety", () => {
    it("initializes guest watchlist and seen history while preserving movie/TV distinction", async () => {
      const storage = createMemoryStorage();
      writeGuestLibraryData(
        {
          watchlist: [
            makeWatchlistEntry(100, "movie"),
            makeWatchlistEntry(100, "tv"),
          ],
          seen: [
            makeSeenEntry(200, "movie", { feedback: "like" }),
            makeSeenEntry(200, "tv", { feedback: "dislike" }),
          ],
          prefs: {
            preferredGenres: [878],
            preferredLanguages: ["en"],
            region: "IN",
            onboardingCompleted: true,
          },
        },
        storage,
      );

      const { client } = createMockSupabaseAuthClient(null);
      const { result } = renderHook(
        () => useUserLibrary({ storage }),
        { wrapper: createWrapper(client) },
      );

      await waitFor(() => {
        expect(result.current.isLoading).toBe(false);
      });

      expect(result.current.isAuthenticated).toBe(false);
      expect(result.current.storageAvailable).toBe(true);
      expect(result.current.watchlist).toHaveLength(2);
      expect(result.current.seenHistory).toHaveLength(2);
      expect(result.current.isInWatchlist(100, "movie")).toBe(true);
      expect(result.current.isInWatchlist(100, "tv")).toBe(true);
      expect(result.current.isSeen(200, "movie")).toBe(true);
      expect(result.current.getSeenEntry(200, "movie")?.feedback).toBe("like");
      expect(result.current.getSeenEntry(200, "tv")?.feedback).toBe("dislike");
    });

    it("adds, deduplicates, and removes guest watchlist & seen entries while preserving preferences", async () => {
      const storage = createMemoryStorage();
      writeGuestLibraryData(
        {
          watchlist: [],
          seen: [],
          prefs: {
            preferredGenres: [18],
            preferredLanguages: ["hi"],
            region: "US",
            onboardingCompleted: true,
          },
        },
        storage,
      );

      const { client } = createMockSupabaseAuthClient(null);
      const { result } = renderHook(
        () =>
          useUserLibrary({
            storage,
            now: () => Date.parse("2026-07-01T10:00:00.000Z"),
          }),
        { wrapper: createWrapper(client) },
      );

      await waitFor(() => {
        expect(result.current.isLoading).toBe(false);
      });

      // Add movie and TV sharing the same ID -> both preserved cleanly
      await act(async () => {
        await result.current.addToWatchlist({
          tmdbId: 550,
          mediaType: "movie",
          title: "Fight Club",
          genreIds: [18],
        });
        await result.current.addToWatchlist({
          tmdbId: 550,
          mediaType: "tv",
          title: "TV Show 550",
          genreIds: [10765],
        });
        // Re-adding same movie should deduplicate rather than duplicate
        await result.current.addToWatchlist({
          tmdbId: 550,
          mediaType: "movie",
          title: "Fight Club",
          genreIds: [18, 53],
        });
      });

      expect(result.current.watchlist).toHaveLength(2);
      expect(result.current.isInWatchlist(550, "movie")).toBe(true);
      expect(result.current.isInWatchlist(550, "tv")).toBe(true);

      // Mark seen defaults to neutral feedback
      await act(async () => {
        await result.current.markAsSeen({
          tmdbId: 157336,
          mediaType: "movie",
          title: "Interstellar",
          genreIds: [878],
        });
      });
      expect(result.current.isSeen(157336, "movie")).toBe(true);
      expect(result.current.getSeenEntry(157336, "movie")?.feedback).toBe(
        "neutral",
      );

      // Remove movie only; TV entry remains untouched; guest prefs preserved
      await act(async () => {
        await result.current.removeFromWatchlist({
          tmdbId: 550,
          mediaType: "movie",
        });
        await result.current.removeFromSeen({
          tmdbId: 157336,
          mediaType: "movie",
        });
      });

      expect(result.current.isInWatchlist(550, "movie")).toBe(false);
      expect(result.current.isInWatchlist(550, "tv")).toBe(true);
      expect(result.current.isSeen(157336, "movie")).toBe(false);

      const snapshot = readGuestLibrarySnapshot(storage);
      expect(snapshot.envelope.data.prefs.region).toBe("US");
      expect(snapshot.envelope.data.prefs.preferredGenres).toEqual([18]);
      // No credentials or tokens stored in guest storage
      const rawSerialized = storage.getItem(GUEST_LIBRARY_STORAGE_KEY) ?? "";
      expect(rawSerialized).not.toContain("password");
      expect(rawSerialized).not.toContain("token");
    });

    it("handles malformed localStorage data and unavailable storage safely", async () => {
      const corruptedStorage = createMemoryStorage();
      corruptedStorage.setItem(GUEST_LIBRARY_STORAGE_KEY, "{not-valid-json");

      const { client } = createMockSupabaseAuthClient(null);
      const { result: corruptedResult } = renderHook(
        () => useUserLibrary({ storage: corruptedStorage }),
        { wrapper: createWrapper(client) },
      );

      await waitFor(() => {
        expect(corruptedResult.current.isLoading).toBe(false);
      });
      expect(corruptedResult.current.watchlist).toEqual([]);
      expect(corruptedResult.current.seenHistory).toEqual([]);
      expect(corruptedResult.current.error).toBeNull();

      // Unavailable storage (explicit null) still works in-memory cleanly
      const { result: noStorageResult } = renderHook(
        () => useUserLibrary({ storage: null }),
        { wrapper: createWrapper(client) },
      );

      await waitFor(() => {
        expect(noStorageResult.current.isLoading).toBe(false);
      });
      expect(noStorageResult.current.storageAvailable).toBe(false);

      await act(async () => {
        const res = await noStorageResult.current.addToWatchlist({
          tmdbId: 27205,
          mediaType: "movie",
          title: "Inception",
        });
        expect(res.ok).toBe(true);
      });
      expect(noStorageResult.current.isInWatchlist(27205, "movie")).toBe(true);
      // Guest telemetry should skip /api/events cleanly without errors or fetch calls
      let telemetryResStatus = "";
      await act(async () => {
        const res = await noStorageResult.current.trackEvent({
          tmdbId: 27205,
          mediaType: "movie",
          eventType: "click",
        });
        telemetryResStatus = res.status;
      });
      expect(telemetryResStatus).toBe("skipped_guest");
    });

    it("avoids state updates after unmount while cloud requests are still pending", async () => {
      const storage = createMemoryStorage();
      const { client } = createMockSupabaseAuthClient({
        id: "user-unmount",
        email: "unmount@example.com",
      });

      let resolvePendingFetch!: (res: Response) => void;
      const pendingFetchPromise = new Promise<Response>((resolve) => {
        resolvePendingFetch = resolve;
      });

      const fetchMock = vi.fn(() => pendingFetchPromise);
      const { unmount } = renderHook(
        () => useUserLibrary({ storage, fetchFn: fetchMock }),
        { wrapper: createWrapper(client) },
      );

      await waitFor(() => {
        expect(fetchMock).toHaveBeenCalled();
      });

      unmount();

      await act(async () => {
        resolvePendingFetch(
          jsonResponse({
            items: [],
            pagination: { page: 1, pageSize: 50, totalItems: 0, totalPages: 0 },
          }),
        );
        await Promise.resolve();
      });
    });
  });

  describe("Authenticated loading, mutations, deduplication & optimistic rollback", () => {
    it("loads paginated cloud watchlist & seen history and performs optimistic mutations + rollback", async () => {
      const storage = createMemoryStorage();
      const { client } = createMockSupabaseAuthClient({
        id: "user-1",
        email: "user1@example.com",
      });

      const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = init?.method ?? "GET";

        if (method === "GET" && url.startsWith("/api/library/watchlist?page=1")) {
          return jsonResponse({
            items: [makeWatchlistEntry(10, "movie")],
            pagination: { page: 1, pageSize: 1, totalItems: 2, totalPages: 2 },
          });
        }
        if (method === "GET" && url.startsWith("/api/library/watchlist?page=2")) {
          return jsonResponse({
            items: [makeWatchlistEntry(20, "tv")],
            pagination: { page: 2, pageSize: 1, totalItems: 2, totalPages: 2 },
          });
        }
        if (method === "GET" && url.startsWith("/api/library/seen?page=1")) {
          return jsonResponse({
            items: [makeSeenEntry(30, "movie", { feedback: "like" })],
            pagination: { page: 1, pageSize: 1, totalItems: 1, totalPages: 1 },
          });
        }
        if (method === "POST" && url === "/api/library/watchlist") {
          const parsedBody = JSON.parse(String(init?.body));
          if (parsedBody.tmdbId === 999) {
            return jsonResponse(
              { error: { code: "DB_FAIL", message: "Watchlist write failed" } },
              500,
            );
          }
          return jsonResponse({
            item: makeWatchlistEntry(parsedBody.tmdbId, parsedBody.mediaType, {
              title: parsedBody.title,
            }),
          });
        }
        if (method === "DELETE" && url.startsWith("/api/library/watchlist")) {
          return jsonResponse({
            deleted: true,
            tmdbId: 10,
            mediaType: "movie",
          });
        }
        if (method === "POST" && url === "/api/library/seen") {
          const parsedBody = JSON.parse(String(init?.body));
          if (parsedBody.tmdbId === 888) {
            return jsonResponse(
              { error: { code: "UNAUTHORIZED", message: "Session expired" } },
              401,
            );
          }
          return jsonResponse({
            item: makeSeenEntry(parsedBody.tmdbId, parsedBody.mediaType, {
              title: parsedBody.title,
              feedback: parsedBody.feedback ?? "neutral",
            }),
          });
        }
        if (method === "DELETE" && url.startsWith("/api/library/seen")) {
          return jsonResponse(
            { error: { code: "DELETE_FAIL", message: "Delete failed" } },
            500,
          );
        }
        throw new Error(`Unexpected fetch: ${method} ${url}`);
      });

      const { result } = renderHook(
        () =>
          useUserLibrary({
            storage,
            fetchFn: fetchMock,
            pageSize: 1,
          }),
        { wrapper: createWrapper(client) },
      );

      await waitFor(() => {
        expect(result.current.isLoading).toBe(false);
      });

      expect(result.current.isAuthenticated).toBe(true);
      expect(result.current.watchlist.map((w) => w.tmdbId)).toEqual([10, 20]);
      expect(result.current.seenHistory.map((s) => s.tmdbId)).toEqual([30]);

      // Duplicate concurrent add for same item coalesces into 1 network request
      await act(async () => {
        await Promise.all([
          result.current.addToWatchlist({
            tmdbId: 77,
            mediaType: "movie",
            title: "Cloud Movie",
          }),
          result.current.addToWatchlist({
            tmdbId: 77,
            mediaType: "movie",
            title: "Cloud Movie",
          }),
        ]);
      });
      const addCalls = fetchMock.mock.calls.filter(
        ([u, i]) =>
          u === "/api/library/watchlist" && i?.method === "POST",
      );
      expect(addCalls).toHaveLength(1);
      expect(result.current.isInWatchlist(77, "movie")).toBe(true);

      // Failed watchlist POST rolls back ONLY the failed entry
      await act(async () => {
        const failed = await result.current.addToWatchlist({
          tmdbId: 999,
          mediaType: "movie",
          title: "Should Rollback",
        });
        expect(failed.ok).toBe(false);
        expect(failed.error).toBe("Watchlist write failed");
      });
      expect(result.current.isInWatchlist(999, "movie")).toBe(false);
      expect(result.current.isInWatchlist(77, "movie")).toBe(true);
      expect(result.current.error).toBe("Watchlist write failed");

      act(() => {
        result.current.clearError();
      });
      expect(result.current.error).toBeNull();

      // Watchlist DELETE succeeds
      await act(async () => {
        const deleted = await result.current.removeFromWatchlist({
          tmdbId: 10,
          mediaType: "movie",
        });
        expect(deleted.ok).toBe(true);
        expect(deleted.deleted).toBe(true);
      });
      expect(result.current.isInWatchlist(10, "movie")).toBe(false);

      // Seen POST 401 rolls back and reports expired session
      await act(async () => {
        const res = await result.current.markAsSeen({
          tmdbId: 888,
          mediaType: "movie",
          title: "Expired",
        });
        expect(res.ok).toBe(false);
      });
      expect(result.current.isSeen(888, "movie")).toBe(false);
      expect(result.current.error).toContain("session has expired");

      // Failed seen DELETE rolls back removal of entry 30
      await act(async () => {
        const delFail = await result.current.removeFromSeen({
          tmdbId: 30,
          mediaType: "movie",
        });
        expect(delFail.ok).toBe(false);
      });
      expect(result.current.isSeen(30, "movie")).toBe(true);
    });
  });

  describe("Guest-to-cloud synchronization, partial failure & account isolation", () => {
    it("syncs pending guest entries once after authentication, clears verified storage, and avoids repeat sync on re-render", async () => {
      const storage = createMemoryStorage();
      const guestWl = makeWatchlistEntry(501, "movie");
      const guestSeen = makeSeenEntry(601, "tv", { feedback: "like" });

      writeGuestLibraryData(
        {
          watchlist: [guestWl],
          seen: [guestSeen],
          prefs: {
            preferredGenres: [],
            preferredLanguages: [],
            region: "IN",
            onboardingCompleted: false,
          },
        },
        storage,
      );

      let syncedCloud = false;
      const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = init?.method ?? "GET";

        if (method === "POST" && url === "/api/library/sync") {
          syncedCloud = true;
          return jsonResponse({
            batchId: "batch-1",
            overallStatus: "synced",
            profile: { status: "skipped", attempted: false, updated: false },
            seen: {
              status: "synced",
              submittedCount: 1,
              insertedCount: 1,
              updatedCount: 0,
              preservedCloudCount: 0,
              failedEntries: [],
            },
            watchlist: {
              status: "synced",
              submittedCount: 1,
              insertedCount: 1,
              updatedCount: 0,
              preservedCloudCount: 0,
              failedEntries: [],
            },
          });
        }
        if (method === "GET" && url.startsWith("/api/library/watchlist")) {
          return jsonResponse({
            items: syncedCloud ? [guestWl] : [],
            pagination: {
              page: 1,
              pageSize: 50,
              totalItems: syncedCloud ? 1 : 0,
              totalPages: syncedCloud ? 1 : 0,
            },
          });
        }
        if (method === "GET" && url.startsWith("/api/library/seen")) {
          return jsonResponse({
            items: syncedCloud ? [guestSeen] : [],
            pagination: {
              page: 1,
              pageSize: 50,
              totalItems: syncedCloud ? 1 : 0,
              totalPages: syncedCloud ? 1 : 0,
            },
          });
        }
        throw new Error(`Unexpected fetch: ${method} ${url}`);
      });

      const authCtrl = createMockSupabaseAuthClient({
        id: "user-sync-1",
        email: "sync@example.com",
      });

      const { result, rerender } = renderHook(
        () => useUserLibrary({ storage, fetchFn: fetchMock }),
        { wrapper: createWrapper(authCtrl.client) },
      );

      await waitFor(() => {
        expect(result.current.isLoading).toBe(false);
        expect(result.current.syncStatus).toBe("synced");
      });

      expect(result.current.lastSyncResult?.clearedGuestStorage).toBe(true);
      expect(readGuestLibrarySnapshot(storage).exists).toBe(false);
      expect(result.current.isInWatchlist(501, "movie")).toBe(true);
      expect(result.current.isSeen(601, "tv")).toBe(true);

      // Re-rendering or TOKEN_REFRESHED for same user does NOT repeat sync
      rerender();
      await authCtrl.emitAuthChange("TOKEN_REFRESHED", {
        id: "user-sync-1",
        email: "sync@example.com",
      });

      const syncCalls = fetchMock.mock.calls.filter(
        ([u]) => u === "/api/library/sync",
      );
      expect(syncCalls).toHaveLength(1);
    });

    it("preserves guest localStorage on partial sync failure and isolates account switching", async () => {
      const storage = createMemoryStorage();
      const guestEntry = makeWatchlistEntry(701, "movie");
      const guestSeenOk = makeSeenEntry(702, "movie", { feedback: "like" });
      writeGuestLibraryData(
        {
          watchlist: [guestEntry],
          seen: [guestSeenOk],
          prefs: {
            preferredGenres: [],
            preferredLanguages: [],
            region: "IN",
            onboardingCompleted: false,
          },
        },
        storage,
      );

      let currentCloudUser = "user-A";
      const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = init?.method ?? "GET";

        if (method === "POST" && url === "/api/library/sync") {
          return jsonResponse({
            batchId: "batch-partial",
            overallStatus: "partial",
            profile: { status: "skipped", attempted: false, updated: false },
            seen: {
              status: "synced",
              submittedCount: 1,
              insertedCount: 1,
              updatedCount: 0,
              preservedCloudCount: 0,
              failedEntries: [],
            },
            watchlist: {
              status: "failed",
              submittedCount: 1,
              insertedCount: 0,
              updatedCount: 0,
              preservedCloudCount: 0,
              failedEntries: [{ tmdbId: 701, mediaType: "movie" }],
              error: {
                code: "WATCHLIST_PARTIAL",
                message: "Watchlist sync temporarily unavailable",
              },
            },
          });
        }
        if (method === "GET" && url.startsWith("/api/library/watchlist")) {
          const items =
            currentCloudUser === "user-A"
              ? [makeWatchlistEntry(111, "movie")]
              : [makeWatchlistEntry(222, "tv")];
          return jsonResponse({
            items,
            pagination: { page: 1, pageSize: 50, totalItems: 1, totalPages: 1 },
          });
        }
        if (method === "GET" && url.startsWith("/api/library/seen")) {
          return jsonResponse({
            items: [],
            pagination: { page: 1, pageSize: 50, totalItems: 0, totalPages: 0 },
          });
        }
        throw new Error(`Unexpected fetch: ${method} ${url}`);
      });

      const authCtrl = createMockSupabaseAuthClient({
        id: "user-A",
        email: "a@example.com",
      });

      const { result } = renderHook(
        () => useUserLibrary({ storage, fetchFn: fetchMock }),
        { wrapper: createWrapper(authCtrl.client) },
      );

      await waitFor(() => {
        expect(result.current.isLoading).toBe(false);
        expect(result.current.syncStatus).toBe("partial");
      });

      // Guest localStorage preserved after partial sync failure!
      expect(readGuestLibrarySnapshot(storage).envelope.data.watchlist).toHaveLength(1);
      expect(result.current.error).toContain("Watchlist sync temporarily unavailable");
      expect(result.current.isInWatchlist(111, "movie")).toBe(true);

      // Account switch user-A -> user-B clears user-A data, loads user-B data,
      // and NEVER merges pending guest localStorage into user-B
      const syncCountBeforeSwitch = fetchMock.mock.calls.filter(
        ([u]) => u === "/api/library/sync",
      ).length;
      currentCloudUser = "user-B";
      await authCtrl.emitAuthChange("USER_UPDATED", {
        id: "user-B",
        email: "b@example.com",
      });

      await waitFor(() => {
        expect(result.current.userId).toBe("user-B");
        expect(result.current.isLoading).toBe(false);
      });

      expect(result.current.authTransitionState).toBe("account_switched");
      expect(result.current.isInWatchlist(111, "movie")).toBe(false);
      expect(result.current.isInWatchlist(222, "tv")).toBe(true);
      expect(
        fetchMock.mock.calls.filter(([u]) => u === "/api/library/sync").length,
      ).toBe(syncCountBeforeSwitch);
      // Preserved unsynced local entries untouched during account switch
      expect(readGuestLibrarySnapshot(storage).envelope.data.watchlist).toHaveLength(1);

      // Sign-out returns to guest storage cleanly without carrying user-B items
      await authCtrl.emitAuthChange("SIGNED_OUT", null);
      await waitFor(() => {
        expect(result.current.isAuthenticated).toBe(false);
        expect(result.current.isLoading).toBe(false);
      });
      expect(result.current.isInWatchlist(222, "tv")).toBe(false);
      expect(result.current.isInWatchlist(701, "movie")).toBe(true);
    });
  });

  describe("Recommendation telemetry, Strict Mode & client isolation", () => {
    it("submits supported event types, prevents Strict Mode duplicate impressions/loads, and isolates telemetry failures", async () => {
      const storage = createMemoryStorage();
      const { client } = createMockSupabaseAuthClient({
        id: "user-telemetry",
        email: "t@example.com",
      });

      let eventCallCount = 0;
      const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = init?.method ?? "GET";

        if (method === "GET" && url.startsWith("/api/library/watchlist")) {
          return jsonResponse({
            items: [],
            pagination: { page: 1, pageSize: 50, totalItems: 0, totalPages: 0 },
          });
        }
        if (method === "GET" && url.startsWith("/api/library/seen")) {
          return jsonResponse({
            items: [],
            pagination: { page: 1, pageSize: 50, totalItems: 0, totalPages: 0 },
          });
        }
        if (method === "POST" && url === "/api/library/watchlist") {
          const parsed = JSON.parse(String(init?.body));
          return jsonResponse({
            item: makeWatchlistEntry(parsed.tmdbId, parsed.mediaType, {
              title: parsed.title,
            }),
          });
        }
        if (method === "POST" && url === "/api/events") {
          eventCallCount += 1;
          const parsed = JSON.parse(String(init?.body));
          if (parsed.eventType === "dismiss") {
            return jsonResponse(
              { error: { code: "INTERNAL_SERVER_ERROR", message: "Events down" } },
              500,
            );
          }
          const items = "events" in parsed ? parsed.events : [parsed];
          return jsonResponse({
            acceptedCount: items.length,
            atomicBatch: true,
            idempotencyGuarantee: "at_least_once_append_only",
            events: items.map(
              (ev: { tmdbId: number; mediaType: string; eventType: string }, i: number) => ({
                id: `evt-${eventCallCount}-${i}`,
                tmdbId: ev.tmdbId,
                mediaType: ev.mediaType,
                eventType: ev.eventType,
                createdAt: "2026-07-01T10:00:00.000Z",
              }),
            ),
          });
        }
        throw new Error(`Unexpected fetch: ${method} ${url}`);
      });

      const { result } = renderHook(
        () =>
          useUserLibrary({
            storage,
            fetchFn: fetchMock,
            now: () => Date.parse("2026-07-01T10:00:00.000Z"),
          }),
        { wrapper: createWrapper(client, true) },
      );

      await waitFor(() => {
        expect(result.current.isLoading).toBe(false);
      });

      // Even under React StrictMode double mount, initial watchlist/seen load once
      const watchlistGets = fetchMock.mock.calls.filter(
        ([u, i]) =>
          String(u).startsWith("/api/library/watchlist") &&
          (i?.method ?? "GET") === "GET",
      );
      const seenGets = fetchMock.mock.calls.filter(
        ([u, i]) =>
          String(u).startsWith("/api/library/seen") &&
          (i?.method ?? "GET") === "GET",
      );
      expect(watchlistGets).toHaveLength(1);
      expect(seenGets).toHaveLength(1);

      // Duplicate impression from Strict Mode effect deduplicates to 1 POST /api/events
      await act(async () => {
        const r1 = await result.current.trackEvent({
          tmdbId: 157336,
          mediaType: "movie",
          eventType: "impression",
          rankPosition: 1,
        });
        const r2 = await result.current.trackEvent({
          tmdbId: 157336,
          mediaType: "movie",
          eventType: "impression",
          rankPosition: 1,
        });
        expect(r1.status).toBe("sent");
        expect(r2.status).toBe("deduped");
      });

      // Click & trailer_play preserve exact eventType (never downgraded to dislike)
      await act(async () => {
        const batchRes = await result.current.trackEventsBatch([
          { tmdbId: 157336, mediaType: "movie", eventType: "click" },
          { tmdbId: 157336, mediaType: "movie", eventType: "trailer_play" },
          { tmdbId: 157336, mediaType: "movie", eventType: "like" },
        ]);
        expect(batchRes.status).toBe("sent");
        expect(batchRes.acceptedCount).toBe(3);
      });

      const batchCall = fetchMock.mock.calls.find(
        ([u, i]) => u === "/api/events" && String(i?.body).includes("trailer_play"),
      );
      expect(String(batchCall?.[1]?.body)).not.toContain('"dislike"');

      // Telemetry failure does NOT break library actions or set blocking library error
      await act(async () => {
        const failEvt = await result.current.trackEvent({
          tmdbId: 157336,
          mediaType: "movie",
          eventType: "dismiss",
        });
        expect(failEvt.status).toBe("failed");

        const wlRes = await result.current.addToWatchlist({
          tmdbId: 27205,
          mediaType: "movie",
          title: "Inception",
        });
        expect(wlRes.ok).toBe(true);
      });
      expect(result.current.error).toBeNull();
      expect(result.current.isInWatchlist(27205, "movie")).toBe(true);
    });

    it("verifies hook contains no server-only imports or server credentials in client code", () => {
      const hookSource = fs.readFileSync(
        path.resolve(process.cwd(), "hooks/use-user-library.ts"),
        "utf8",
      );

      expect(hookSource.startsWith('"use client";')).toBe(true);
      expect(hookSource).not.toContain('import "server-only"');
      expect(hookSource).not.toContain("@/lib/env.server");
      expect(hookSource).not.toContain("@/lib/supabase/server");
      expect(hookSource).not.toContain("@/lib/supabase/admin");
      expect(hookSource).not.toContain("@/lib/tmdb/");
      expect(hookSource).not.toContain("TMDB_READ_ACCESS_TOKEN");
      expect(hookSource).not.toContain("SUPABASE_SERVICE_ROLE_KEY");
    });
  });

  describe("Taste preferences, profile sync & account isolation (Task 11.11.9)", () => {
    it("persists guest preferences while preserving watchlist, seen history, and recovering safely from malformed stored preferences", async () => {
      const storage = createMemoryStorage();
      // Pre-populate corrupted/mixed preferences alongside valid seen + watchlist entries
      storage.setItem(
        GUEST_LIBRARY_STORAGE_KEY,
        JSON.stringify({
          version: 1,
          revision: 3,
          prefsRevision: 1,
          updatedAt: "2026-07-01T10:00:00.000Z",
          data: {
            watchlist: [makeWatchlistEntry(550, "movie")],
            seen: [makeSeenEntry(1396, "tv", { feedback: "like" })],
            prefs: {
              preferredGenres: [878, -5, "bad", 10765],
              preferredLanguages: ["TE", "all", "", "ml", "KN"],
              region: "INVALID_REGION",
              onboardingCompleted: "yes",
            },
          },
        }),
      );

      const { client } = createMockSupabaseAuthClient(null);
      const { result } = renderHook(() => useUserLibrary({ storage }), {
        wrapper: createWrapper(client),
      });

      await waitFor(() => {
        expect(result.current.isLoading).toBe(false);
        expect(result.current.preferencesLoaded).toBe(true);
      });

      // Invalid entries were sanitized without crashing or wiping watchlist/seen
      expect(result.current.preferences).toEqual({
        preferredGenres: [878, 10765],
        preferredLanguages: ["te", "ml", "kn"],
        region: "IN",
        onboardingCompleted: true,
      });
      expect(result.current.watchlist).toHaveLength(1);
      expect(result.current.seenHistory).toHaveLength(1);

      await act(async () => {
        const res = await result.current.updatePreferences({
          preferredGenres: [878, 10765, 28],
          preferredLanguages: ["te", "hi", "bn"],
          region: "US",
          onboardingCompleted: true,
        });
        expect(res.ok).toBe(true);
      });

      expect(result.current.preferences).toEqual({
        preferredGenres: [878, 10765, 28],
        preferredLanguages: ["te", "hi", "bn"],
        region: "US",
        onboardingCompleted: true,
      });

      // Watchlist & seen history remain intact in guest storage
      const persisted = readGuestLibrarySnapshot(storage);
      expect(persisted.envelope.data.watchlist).toHaveLength(1);
      expect(persisted.envelope.data.seen).toHaveLength(1);
      expect(persisted.envelope.data.prefs.region).toBe("US");
      expect(persisted.envelope.prefsRevision).toBeGreaterThan(1);

      // Invalid/empty patch rejects without mutating preferences
      await act(async () => {
        const badRes = await result.current.updatePreferences({});
        expect(badRes.ok).toBe(false);
      });
      expect(result.current.preferences.region).toBe("US");
    });

    it("loads and updates authenticated preferences via /api/library/profile with rollback on API failure", async () => {
      const storage = createMemoryStorage();
      const { client } = createMockSupabaseAuthClient({
        id: "pref-user-1",
        email: "pref1@example.com",
      });

      let failPatch = false;
      let patchCount = 0;

      const fetchMock = vi.fn(
        async (input: RequestInfo | URL, init?: RequestInit) => {
          const url = String(input);
          const method = init?.method ?? "GET";

          if (method === "GET" && url.startsWith("/api/library/watchlist")) {
            return jsonResponse({
              items: [],
              pagination: { page: 1, pageSize: 50, totalItems: 0, totalPages: 0 },
            });
          }
          if (method === "GET" && url.startsWith("/api/library/seen")) {
            return jsonResponse({
              items: [],
              pagination: { page: 1, pageSize: 50, totalItems: 0, totalPages: 0 },
            });
          }
          if (method === "GET" && url === "/api/library/profile") {
            return jsonResponse({
              profileExists: true,
              username: "pref1",
              preferences: {
                preferredGenres: [18],
                preferredLanguages: ["en"],
                region: "IN",
                onboardingCompleted: false,
              },
            });
          }
          if (method === "PATCH" && url === "/api/library/profile") {
            patchCount += 1;
            if (failPatch) {
              return jsonResponse(
                { error: { code: "UNAUTHORIZED", message: "Expired" } },
                401,
              );
            }
            const parsed = JSON.parse(String(init?.body));
            return jsonResponse({
              profileExists: true,
              username: "pref1",
              preferences: {
                preferredGenres: parsed.preferredGenres ?? [18],
                preferredLanguages: parsed.preferredLanguages ?? ["en"],
                region: parsed.region ?? "IN",
                onboardingCompleted: parsed.onboardingCompleted ?? false,
              },
            });
          }
          throw new Error(`Unexpected fetch: ${method} ${url}`);
        },
      );

      const { result } = renderHook(
        () => useUserLibrary({ storage, fetchFn: fetchMock, includeProfile: true }),
        { wrapper: createWrapper(client) },
      );

      await waitFor(() => {
        expect(result.current.isLoading).toBe(false);
        expect(result.current.preferencesLoaded).toBe(true);
      });
      expect(result.current.preferences.preferredGenres).toEqual([18]);
      expect(result.current.preferences.onboardingCompleted).toBe(false);

      // Failed PATCH (401) rolls back optimistically and surfaces safe error
      failPatch = true;
      await act(async () => {
        const res = await result.current.updatePreferences({
          preferredGenres: [878],
          region: "JP",
          onboardingCompleted: true,
        });
        expect(res.ok).toBe(false);
        expect(res.error).toContain("session has expired");
      });
      expect(result.current.preferences.preferredGenres).toEqual([18]);
      expect(result.current.preferences.region).toBe("IN");

      // Retry succeeds
      failPatch = false;
      await act(async () => {
        const res = await result.current.updatePreferences({
          preferredGenres: [878, 10765],
          preferredLanguages: ["hi", "te"],
          region: "GB",
          onboardingCompleted: true,
        });
        expect(res.ok).toBe(true);
      });
      expect(patchCount).toBe(2);
      expect(result.current.preferences).toEqual({
        preferredGenres: [878, 10765],
        preferredLanguages: ["hi", "te"],
        region: "GB",
        onboardingCompleted: true,
      });
    });

    it("syncs guest preferences to cloud with partial failure recovery and isolates preferences across account switching and sign-out", async () => {
      const storage = createMemoryStorage();
      writeGuestLibraryData(
        {
          seen: [makeSeenEntry(157336, "movie", { feedback: "like" })],
          watchlist: [],
          prefs: {
            preferredGenres: [878, 10765],
            preferredLanguages: ["te", "hi"],
            region: "IN",
            onboardingCompleted: true,
          },
        },
        storage,
      );

      const authController = createMockSupabaseAuthClient(null);
      let failFirstSync = true;
      let userACloudPrefs = {
        preferredGenres: [] as number[],
        preferredLanguages: [] as string[],
        region: "IN",
        onboardingCompleted: false,
      };
      const userBCloudPrefs = {
        preferredGenres: [35],
        preferredLanguages: ["ja"],
        region: "JP",
        onboardingCompleted: true,
      };
      let activeMockUser = "user-a";

      const fetchMock = vi.fn(
        async (input: RequestInfo | URL, init?: RequestInit) => {
          const url = String(input);
          const method = init?.method ?? "GET";

          if (method === "POST" && url === "/api/library/sync") {
            if (failFirstSync) {
              return jsonResponse(
                { error: { code: "SYNC_TEMP_ERR", message: "Temporary failure" } },
                500,
              );
            }
            const body = JSON.parse(String(init?.body));
            if (body.profile) {
              userACloudPrefs = {
                preferredGenres: body.profile.preferredGenres ?? [],
                preferredLanguages: body.profile.preferredLanguages ?? [],
                region: body.profile.region ?? "IN",
                onboardingCompleted: body.profile.onboardingCompleted ?? true,
              };
            }
            return jsonResponse({
              batchId: body.batchId ?? "b1",
              overallStatus: "synced",
              profile: {
                status: body.profile ? "synced" : "skipped",
                attempted: Boolean(body.profile),
                updated: Boolean(body.profile),
                username: "userA",
                preferences: userACloudPrefs,
              },
              seen: {
                status: "synced",
                submittedCount: body.seen?.length ?? 0,
                insertedCount: body.seen?.length ?? 0,
                updatedCount: 0,
                preservedCloudCount: 0,
                failedEntries: [],
              },
              watchlist: {
                status: "skipped",
                submittedCount: 0,
                insertedCount: 0,
                updatedCount: 0,
                preservedCloudCount: 0,
                failedEntries: [],
              },
            });
          }
          if (method === "GET" && url === "/api/library/profile") {
            return jsonResponse({
              profileExists: true,
              username: activeMockUser,
              preferences:
                activeMockUser === "user-a" ? userACloudPrefs : userBCloudPrefs,
            });
          }
          if (method === "GET" && url.startsWith("/api/library/watchlist")) {
            return jsonResponse({
              items: [],
              pagination: { page: 1, pageSize: 50, totalItems: 0, totalPages: 0 },
            });
          }
          if (method === "GET" && url.startsWith("/api/library/seen")) {
            return jsonResponse({
              items:
                activeMockUser === "user-a"
                  ? [makeSeenEntry(157336, "movie", { feedback: "like" })]
                  : [],
              pagination: {
                page: 1,
                pageSize: 50,
                totalItems: activeMockUser === "user-a" ? 1 : 0,
                totalPages: activeMockUser === "user-a" ? 1 : 0,
              },
            });
          }
          throw new Error(`Unexpected fetch: ${method} ${url}`);
        },
      );

      const { result } = renderHook(
        () =>
          useUserLibrary({
            storage,
            fetchFn: fetchMock,
            includeProfile: true,
          }),
        { wrapper: createWrapper(authController.client) },
      );

      await waitFor(() => {
        expect(result.current.preferencesLoaded).toBe(true);
      });
      expect(result.current.preferences.preferredLanguages).toEqual(["te", "hi"]);

      // Sign in as User A with failing sync -> guest prefs MUST remain preserved locally
      await authController.emitAuthChange("SIGNED_IN", {
        id: "user-a",
        email: "a@example.com",
      });
      await waitFor(() => {
        expect(result.current.syncStatus).toBe("failed");
      });
      expect(readGuestLibrarySnapshot(storage).exists).toBe(true);
      expect(readGuestLibrarySnapshot(storage).envelope.data.prefs.preferredLanguages).toEqual([
        "te",
        "hi",
      ]);

      // Retry sync succeeds -> guest prefs verified & cleared
      failFirstSync = false;
      await act(async () => {
        const retryRes = await result.current.syncGuestData();
        expect(retryRes.status).toBe("synced");
        expect(retryRes.clearedGuestStorage).toBe(true);
      });
      expect(result.current.preferences.preferredGenres).toEqual([878, 10765]);
      expect(result.current.preferences.preferredLanguages).toEqual(["te", "hi"]);

      // Switch to User B -> User A preferences must NEVER leak into User B
      activeMockUser = "user-b";
      await authController.emitAuthChange("SIGNED_IN", {
        id: "user-b",
        email: "b@example.com",
      });
      await waitFor(() => {
        expect(result.current.userId).toBe("user-b");
        expect(result.current.preferencesLoaded).toBe(true);
      });
      expect(result.current.preferences).toEqual({
        preferredGenres: [35],
        preferredLanguages: ["ja"],
        region: "JP",
        onboardingCompleted: true,
      });

      // Sign out -> User B cloud prefs are cleared; falls back cleanly to clean guest defaults
      await authController.emitAuthChange("SIGNED_OUT", null);
      await waitFor(() => {
        expect(result.current.isAuthenticated).toBe(false);
        expect(result.current.preferencesLoaded).toBe(true);
      });
      expect(result.current.preferences).toEqual({
        preferredGenres: [],
        preferredLanguages: [],
        region: "IN",
        onboardingCompleted: false,
      });
    });
  });

  describe("Task 11.11.24 (P0): Guest rollback & per-item concurrency safety", () => {
    it("rolls back guest mutations on storage failure, preserves error state, and clears error only on recovery", async () => {
      let throwOnWrite = false;
      const baseStorage = createMemoryStorage();
      const flakyStorage: StorageLike = {
        getItem: (key) => baseStorage.getItem(key),
        setItem: (key, value) => {
          if (throwOnWrite) {
            throw new Error("QuotaExceededError");
          }
          baseStorage.setItem(key, value);
        },
        removeItem: (key) => baseStorage.removeItem(key),
      };

      const existingWatchlist = makeWatchlistEntry(101, "movie");
      const existingSeen = makeSeenEntry(202, "movie", { feedback: "like" });
      writeGuestLibraryData(
        {
          watchlist: [existingWatchlist],
          seen: [existingSeen],
          prefs: {
            preferredGenres: [28],
            preferredLanguages: ["en"],
            region: "IN",
            onboardingCompleted: true,
          },
        },
        baseStorage,
      );

      const authCtrl = createMockSupabaseAuthClient(null);
      const { result } = renderHook(
        () => useUserLibrary({ storage: flakyStorage, includeProfile: true }),
        { wrapper: createWrapper(authCtrl.client) },
      );

      await waitFor(() => {
        expect(result.current.isLoading).toBe(false);
        expect(result.current.preferencesLoaded).toBe(true);
      });

      throwOnWrite = true;

      // 1. Failed guest addToWatchlist preserves old state + retains error
      await act(async () => {
        const res = await result.current.addToWatchlist({
          tmdbId: 303,
          mediaType: "movie",
          title: "Unpersisted Watchlist",
        });
        expect(res.ok).toBe(false);
        expect(res.item).toBeNull();
        expect(res.error).toContain("Unable to persist watchlist");
      });
      expect(result.current.isInWatchlist(303, "movie")).toBe(false);
      expect(result.current.isInWatchlist(101, "movie")).toBe(true);
      expect(result.current.error).toContain("Unable to persist watchlist");

      // 2. Failed guest removeFromWatchlist keeps existing item + retains error
      await act(async () => {
        const res = await result.current.removeFromWatchlist({
          tmdbId: 101,
          mediaType: "movie",
        });
        expect(res.ok).toBe(false);
        expect(res.deleted).toBe(false);
      });
      expect(result.current.isInWatchlist(101, "movie")).toBe(true);
      expect(result.current.error).toContain("Unable to update guest watchlist");

      // 3. Failed guest markAsSeen & removeFromSeen preserve state + error
      await act(async () => {
        const res = await result.current.markAsSeen({
          tmdbId: 404,
          mediaType: "tv",
          title: "Unpersisted Seen",
        });
        expect(res.ok).toBe(false);
      });
      expect(result.current.isSeen(404, "tv")).toBe(false);
      expect(result.current.error).toContain("Unable to persist seen");

      await act(async () => {
        const res = await result.current.removeFromSeen({
          tmdbId: 202,
          mediaType: "movie",
        });
        expect(res.ok).toBe(false);
      });
      expect(result.current.isSeen(202, "movie")).toBe(true);
      expect(result.current.error).toContain("Unable to update guest seen");

      // 4. Failed guest updatePreferences keeps previous prefs + retains error
      await act(async () => {
        const res = await result.current.updatePreferences({
          region: "US",
          preferredGenres: [878],
        });
        expect(res.ok).toBe(false);
        expect(res.preferences.region).toBe("IN");
      });
      expect(result.current.preferences.region).toBe("IN");
      expect(result.current.error).toContain("Unable to update guest preferences");
      expect(result.current.preferencesError).toContain(
        "Unable to update guest preferences",
      );

      // Recovery on subsequent valid operation clears error cleanly
      throwOnWrite = false;
      await act(async () => {
        const okRes = await result.current.addToWatchlist({
          tmdbId: 303,
          mediaType: "movie",
          title: "Persisted Now",
        });
        expect(okRes.ok).toBe(true);
      });
      expect(result.current.isInWatchlist(303, "movie")).toBe(true);
      expect(result.current.error).toBeNull();
    });

    it("serializes same-item add/remove mutations, prevents stale rollbacks, coalesces duplicates, and runs distinct items independently", async () => {
      const storage = createMemoryStorage();
      const { client } = createMockSupabaseAuthClient({
        id: "race-user",
        email: "race@example.com",
      });

      const opsLog: string[] = [];
      let releaseFirstPost!: () => void;
      const firstPostGate = new Promise<void>((resolve) => {
        releaseFirstPost = resolve;
      });
      let failDeleteForId: number | null = null;
      let failPostForId: number | null = null;

      let releaseSlowItem!: () => void;
      const slowItemGate = new Promise<void>((resolve) => {
        releaseSlowItem = resolve;
      });

      const fetchMock = vi.fn(
        async (input: RequestInfo | URL, init?: RequestInit) => {
          const url = String(input);
          const method = init?.method ?? "GET";

          if (method === "GET" && url.startsWith("/api/library/watchlist")) {
            return jsonResponse({
              items: [makeWatchlistEntry(50, "movie")],
              pagination: { page: 1, pageSize: 50, totalItems: 1, totalPages: 1 },
            });
          }
          if (method === "GET" && url.startsWith("/api/library/seen")) {
            return jsonResponse({
              items: [],
              pagination: { page: 1, pageSize: 50, totalItems: 0, totalPages: 0 },
            });
          }

          if (method === "POST" && url === "/api/library/watchlist") {
            const parsed = JSON.parse(String(init?.body)) as {
              tmdbId: number;
              mediaType: "movie" | "tv";
              title: string;
            };
            opsLog.push(`POST:${parsed.tmdbId}`);
            if (parsed.tmdbId === 10) {
              await firstPostGate;
            }
            if (parsed.tmdbId === 700) {
              await slowItemGate;
            }
            if (failPostForId === parsed.tmdbId) {
              return jsonResponse(
                { error: { code: "DB_FAIL", message: "Post failed" } },
                500,
              );
            }
            return jsonResponse({
              item: makeWatchlistEntry(parsed.tmdbId, parsed.mediaType, {
                title: parsed.title,
              }),
            });
          }

          if (method === "DELETE" && url.startsWith("/api/library/watchlist")) {
            const parsedUrl = new URL(url, "http://localhost");
            const id = Number(parsedUrl.searchParams.get("tmdbId"));
            opsLog.push(`DELETE:${id}`);
            if (failDeleteForId === id) {
              return jsonResponse(
                { error: { code: "DB_FAIL", message: "Delete failed" } },
                500,
              );
            }
            return jsonResponse({
              deleted: true,
              tmdbId: id,
              mediaType: "movie",
            });
          }

          throw new Error(`Unexpected fetch: ${method} ${url}`);
        },
      );

      const { result } = renderHook(
        () => useUserLibrary({ storage, fetchFn: fetchMock }),
        { wrapper: createWrapper(client) },
      );

      await waitFor(() => {
        expect(result.current.isLoading).toBe(false);
      });

      // 1. Add followed by Remove on item 10 -> strictly ordered POST then DELETE, final removed
      let pAdd10!: Promise<unknown>;
      let pAdd10Dup!: Promise<unknown>;
      let pDel10!: Promise<unknown>;
      await act(async () => {
        pAdd10 = result.current.addToWatchlist({
          tmdbId: 10,
          mediaType: "movie",
          title: "Movie 10",
        });
        // Duplicate concurrent addition before DELETE coalesces onto first add
        pAdd10Dup = result.current.addToWatchlist({
          tmdbId: 10,
          mediaType: "movie",
          title: "Movie 10",
        });
        pDel10 = result.current.removeFromWatchlist({
          tmdbId: 10,
          mediaType: "movie",
        });
        // DELETE must not have fired yet while POST 10 is gated
        await Promise.resolve();
        expect(opsLog).toEqual(["POST:10"]);
        releaseFirstPost();
        await Promise.all([pAdd10, pAdd10Dup, pDel10]);
      });

      expect(opsLog.filter((x) => x.endsWith(":10"))).toEqual([
        "POST:10",
        "DELETE:10",
      ]);
      expect(result.current.isInWatchlist(10, "movie")).toBe(false);

      // 2. Remove (fails) followed by Add (succeeds) on item 50 -> failed DELETE must NOT overwrite Add
      failDeleteForId = 50;
      await act(async () => {
        const [delRes, addRes] = await Promise.all([
          result.current.removeFromWatchlist({ tmdbId: 50, mediaType: "movie" }),
          result.current.addToWatchlist({
            tmdbId: 50,
            mediaType: "movie",
            title: "Movie 50",
          }),
        ]);
        expect((delRes as { ok: boolean }).ok).toBe(false);
        expect((addRes as { ok: boolean }).ok).toBe(true);
      });
      expect(result.current.isInWatchlist(50, "movie")).toBe(true);

      // 3. Add (succeeds) followed by Remove (fails) on item 60 -> Remove rolls back to confirmed Add
      failDeleteForId = 60;
      await act(async () => {
        const [addRes, delRes] = await Promise.all([
          result.current.addToWatchlist({
            tmdbId: 60,
            mediaType: "movie",
            title: "Movie 60",
          }),
          result.current.removeFromWatchlist({ tmdbId: 60, mediaType: "movie" }),
        ]);
        expect((addRes as { ok: boolean }).ok).toBe(true);
        expect((delRes as { ok: boolean }).ok).toBe(false);
      });
      expect(result.current.isInWatchlist(60, "movie")).toBe(true);

      // 4. Add (fails) followed by Remove (succeeds) on item 65 -> no stale item re-added
      failDeleteForId = null;
      failPostForId = 65;
      await act(async () => {
        const [addRes, delRes] = await Promise.all([
          result.current.addToWatchlist({
            tmdbId: 65,
            mediaType: "movie",
            title: "Movie 65",
          }),
          result.current.removeFromWatchlist({ tmdbId: 65, mediaType: "movie" }),
        ]);
        expect((addRes as { ok: boolean }).ok).toBe(false);
        expect((delRes as { ok: boolean }).ok).toBe(true);
      });
      expect(result.current.isInWatchlist(65, "movie")).toBe(false);

      // 5. Operations on distinct items (700 blocked vs 701 fast) proceed independently without blocking
      failPostForId = null;
      let pSlow!: ReturnType<typeof result.current.addToWatchlist>;
      await act(async () => {
        pSlow = result.current.addToWatchlist({
          tmdbId: 700,
          mediaType: "movie",
          title: "Slow 700",
        });
        const fastRes = await result.current.addToWatchlist({
          tmdbId: 701,
          mediaType: "movie",
          title: "Fast 701",
        });
        expect(fastRes.ok).toBe(true);
      });
      expect(result.current.isInWatchlist(701, "movie")).toBe(true);

      await act(async () => {
        releaseSlowItem();
        const slowRes = await pSlow;
        expect(slowRes.ok).toBe(true);
      });
      expect(result.current.isInWatchlist(700, "movie")).toBe(true);
    });
  });
});
