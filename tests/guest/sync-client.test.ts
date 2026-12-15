import { describe, expect, it, vi } from "vitest";
import { MAX_JSON_BODY_BYTES } from "@/lib/api/body-reader";
import {
  GUEST_LIBRARY_STORAGE_KEY,
  GUEST_SYNC_CHECKPOINT_STORAGE_KEY,
  readGuestLibrarySnapshot,
  readGuestSyncCheckpoint,
  type StorageLike,
  writeGuestLibraryData,
} from "@/lib/guest/library-storage";
import {
  buildBoundedSyncChunks,
  handleGuestToAuthenticatedTransition,
  syncGuestLibraryToCloud,
} from "@/lib/guest/sync-client";
import type {
  GuestLibraryStorage,
  SeenMediaEntry,
  UserPreferences,
  WatchlistEntry,
} from "@/types/media";

function createMemoryStorage(): StorageLike & {
  dump: () => Record<string, string>;
} {
  const store = new Map<string, string>();
  return {
    getItem: (key) => store.get(key) ?? null,
    setItem: (key, value) => {
      store.set(key, value);
    },
    removeItem: (key) => {
      store.delete(key);
    },
    dump: () => Object.fromEntries(store.entries()),
  };
}

function makeSeen(index: number, overview = "Overview text"): SeenMediaEntry {
  return {
    tmdbId: 1000 + index,
    mediaType: index % 5 === 0 ? "tv" : "movie",
    title: `Title ${index}`,
    posterPath: `/poster_${index}.jpg`,
    genreIds: [18, 878],
    overview,
    originalLanguage: "en",
    voteAverage: 7.5,
    feedback: index % 2 === 0 ? "like" : "neutral",
    watchedAt: `2026-04-10T10:${String(index % 60).padStart(2, "0")}:00.000Z`,
  };
}

function makeWatchlist(index: number): WatchlistEntry {
  return {
    tmdbId: 5000 + index,
    mediaType: index % 3 === 0 ? "tv" : "movie",
    title: `Watchlist ${index}`,
    posterPath: `/wl_${index}.jpg`,
    genreIds: [28, 53],
    addedAt: `2026-04-11T12:${String(index % 60).padStart(2, "0")}:00.000Z`,
  };
}

function createSampleGuestLibrary(
  seenCount: number,
  watchlistCount: number,
): GuestLibraryStorage {
  return {
    prefs: {
      preferredGenres: [28, 878],
      preferredLanguages: ["en", "hi"],
      region: "IN",
      onboardingCompleted: true,
    },
    seen: Array.from({ length: seenCount }, (_, i) => makeSeen(i + 1)),
    watchlist: Array.from({ length: watchlistCount }, (_, i) =>
      makeWatchlist(i + 1),
    ),
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

interface CloudStore {
  profileExists: boolean;
  username: string | null;
  preferences: UserPreferences;
  seen: SeenMediaEntry[];
  watchlist: WatchlistEntry[];
}

function createMockCloudFetch(
  cloud: CloudStore,
  options: {
    readonly onSyncPost?: (body: Record<string, unknown>) => void;
    readonly onGet?: (url: string) => Response | Promise<Response> | void;
  } = {},
) {
  return async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);

    if (url === "/api/library/sync") {
      const body = JSON.parse(String(init?.body)) as {
        batchId?: string;
        profile?: Partial<UserPreferences>;
        seen?: SeenMediaEntry[];
        watchlist?: WatchlistEntry[];
      };
      options.onSyncPost?.(body as Record<string, unknown>);

      if (body.profile) {
        cloud.profileExists = true;
        const genres = Array.from(
          new Set([
            ...cloud.preferences.preferredGenres,
            ...(body.profile.preferredGenres ?? []),
          ]),
        );
        const langs = Array.from(
          new Set([
            ...cloud.preferences.preferredLanguages,
            ...(body.profile.preferredLanguages ?? []).map((l) =>
              l.toLowerCase(),
            ),
          ]),
        );
        cloud.preferences = {
          preferredGenres: genres,
          preferredLanguages: langs,
          region: cloud.preferences.onboardingCompleted
            ? cloud.preferences.region
            : (body.profile.region ?? cloud.preferences.region),
          onboardingCompleted:
            cloud.preferences.onboardingCompleted ||
            Boolean(body.profile.onboardingCompleted),
        };
      }

      if (body.seen) {
        for (const item of body.seen) {
          const idx = cloud.seen.findIndex(
            (c) => c.tmdbId === item.tmdbId && c.mediaType === item.mediaType,
          );
          if (idx === -1) {
            cloud.seen.push(item);
          } else {
            const existing = cloud.seen[idx]!;
            const existingMs = Date.parse(existing.watchedAt);
            const guestMs = Date.parse(item.watchedAt);
            if (guestMs > existingMs) {
              cloud.seen[idx] = {
                ...existing,
                ...item,
                feedback:
                  item.feedback === "neutral" && existing.feedback !== "neutral"
                    ? existing.feedback
                    : item.feedback,
              };
            } else if (
              guestMs === existingMs &&
              existing.feedback === "neutral" &&
              item.feedback !== "neutral"
            ) {
              cloud.seen[idx] = { ...existing, feedback: item.feedback };
            }
          }
        }
      }

      if (body.watchlist) {
        for (const item of body.watchlist) {
          const idx = cloud.watchlist.findIndex(
            (c) => c.tmdbId === item.tmdbId && c.mediaType === item.mediaType,
          );
          if (idx === -1) {
            cloud.watchlist.push(item);
          } else {
            const existing = cloud.watchlist[idx]!;
            if (Date.parse(item.addedAt) > Date.parse(existing.addedAt)) {
              cloud.watchlist[idx] = {
                ...existing,
                ...item,
                genreIds: Array.from(
                  new Set([...existing.genreIds, ...item.genreIds]),
                ),
              };
            }
          }
        }
      }

      return jsonResponse({
        batchId: body.batchId ?? null,
        overallStatus: "synced",
        profile: {
          status: body.profile ? "synced" : "skipped",
          attempted: Boolean(body.profile),
          updated: Boolean(body.profile),
          username: cloud.username,
          preferences: cloud.preferences,
        },
        seen: {
          status: body.seen?.length ? "synced" : "skipped",
          submittedCount: body.seen?.length ?? 0,
          insertedCount: body.seen?.length ?? 0,
          updatedCount: 0,
          preservedCloudCount: 0,
          failedEntries: [],
        },
        watchlist: {
          status: body.watchlist?.length ? "synced" : "skipped",
          submittedCount: body.watchlist?.length ?? 0,
          insertedCount: body.watchlist?.length ?? 0,
          updatedCount: 0,
          preservedCloudCount: 0,
          failedEntries: [],
        },
      });
    }

    const intercepted = await options.onGet?.(url);
    if (intercepted) {
      return intercepted;
    }

    if (url === "/api/library/profile") {
      return jsonResponse({
        profileExists: cloud.profileExists,
        username: cloud.username,
        preferences: cloud.preferences,
      });
    }

    const parsedUrl = new URL(url, "https://cinemind.local");
    const page = Number(parsedUrl.searchParams.get("page") ?? "1");
    const pageSize = Number(parsedUrl.searchParams.get("pageSize") ?? "50");

    if (parsedUrl.pathname === "/api/library/seen") {
      const start = (page - 1) * pageSize;
      const slice = cloud.seen.slice(start, start + pageSize);
      return jsonResponse({
        items: slice,
        pagination: {
          page,
          pageSize,
          totalItems: cloud.seen.length,
          totalPages: Math.ceil(cloud.seen.length / pageSize),
        },
      });
    }

    if (parsedUrl.pathname === "/api/library/watchlist") {
      const start = (page - 1) * pageSize;
      const slice = cloud.watchlist.slice(start, start + pageSize);
      return jsonResponse({
        items: slice,
        pagination: {
          page,
          pageSize,
          totalItems: cloud.watchlist.length,
          totalPages: Math.ceil(cloud.watchlist.length / pageSize),
        },
      });
    }

    throw new Error(`Unexpected URL: ${url}`);
  };
}

describe("Guest library storage & strengthened multi-page verification sync", () => {
  it("handles corrupted JSON safely and splits large libraries within both item and byte bounds", () => {
    const storage = createMemoryStorage();
    storage.setItem(GUEST_LIBRARY_STORAGE_KEY, "{not valid json");
    const corrupted = readGuestLibrarySnapshot(storage);
    expect(corrupted.exists).toBe(true);
    expect(corrupted.corrupted).toBe(true);
    expect(corrupted.envelope.data.seen).toEqual([]);

    const largeSeen = Array.from({ length: 120 }, (_, i) =>
      makeSeen(i + 1, "Long plot overview ".repeat(80)),
    );
    const largeWatchlist = Array.from({ length: 65 }, (_, i) =>
      makeWatchlist(i + 1),
    );
    const prefs = createSampleGuestLibrary(0, 0).prefs;

    const chunks = buildBoundedSyncChunks(prefs, largeSeen, largeWatchlist, {
      maxItemsPerChunk: 50,
      maxChunkBytes: 40_000,
    });

    expect(chunks.length).toBeGreaterThan(3);
    let totalSeen = 0;
    let totalWatchlist = 0;
    let profileChunks = 0;
    const encoder = new TextEncoder();

    for (const chunk of chunks) {
      const byteSize = encoder.encode(JSON.stringify(chunk.payload)).byteLength;
      expect(byteSize).toBeLessThan(MAX_JSON_BODY_BYTES);
      expect(chunk.seen.length).toBeLessThanOrEqual(50);
      expect(chunk.watchlist.length).toBeLessThanOrEqual(50);
      if (chunk.profile) profileChunks += 1;
      totalSeen += chunk.seen.length;
      totalWatchlist += chunk.watchlist.length;
    }

    expect(profileChunks).toBe(1);
    expect(totalSeen).toBe(120);
    expect(totalWatchlist).toBe(65);
  });

  it("verifies multiple pages of seen history and watchlist (including untouched cloud-only entries) before clearing", async () => {
    const storage = createMemoryStorage();
    const guest = createSampleGuestLibrary(5, 4);
    writeGuestLibraryData(guest, storage);

    const cloud: CloudStore = {
      profileExists: true,
      username: "cinephile",
      preferences: {
        preferredGenres: [35],
        preferredLanguages: ["ja"],
        region: "US",
        onboardingCompleted: true,
      },
      // Existing cloud-only entries should remain untouched and sit on early pages
      seen: [makeSeen(901), makeSeen(902), makeSeen(903)],
      watchlist: [makeWatchlist(901), makeWatchlist(902)],
    };

    const getUrls: string[] = [];
    const fetchMock = createMockCloudFetch(cloud, {
      onGet: (url) => {
        getUrls.push(url);
      },
    });

    const result = await syncGuestLibraryToCloud({
      userId: "user-1",
      storage,
      fetchFn: fetchMock,
      maxItemsPerChunk: 4,
      verificationPageSize: 2,
    });

    expect(result.status).toBe("synced");
    expect(result.verificationPassed).toBe(true);
    expect(result.clearedGuestStorage).toBe(true);
    expect(storage.getItem(GUEST_LIBRARY_STORAGE_KEY)).toBeNull();
    expect(storage.getItem(GUEST_SYNC_CHECKPOINT_STORAGE_KEY)).toBeNull();

    // Must have paginated past page=1 for both seen (8 items @ pageSize=2 -> 4 pages)
    // and watchlist (6 items @ pageSize=2 -> 3 pages)
    expect(getUrls).toContain("/api/library/seen?page=1&pageSize=2");
    expect(getUrls).toContain("/api/library/seen?page=4&pageSize=2");
    expect(getUrls).toContain("/api/library/watchlist?page=1&pageSize=2");
    expect(getUrls).toContain("/api/library/watchlist?page=3&pageSize=2");
    expect(cloud.seen.some((s) => s.tmdbId === 1901)).toBe(true);
    expect(cloud.watchlist.some((w) => w.tmdbId === 5901)).toBe(true);
  });

  it("fails verification and retains guest storage when an entry is missing on a later page", async () => {
    const storage = createMemoryStorage();
    writeGuestLibraryData(createSampleGuestLibrary(3, 2), storage);

    const cloud: CloudStore = {
      profileExists: false,
      username: null,
      preferences: {
        preferredGenres: [],
        preferredLanguages: [],
        region: "IN",
        onboardingCompleted: false,
      },
      seen: [],
      watchlist: [],
    };

    const fetchMock = createMockCloudFetch(cloud, {
      onGet: (url) => {
        // Simulate last watchlist item silently missing on page 2!
        if (url === "/api/library/watchlist?page=2&pageSize=1") {
          return jsonResponse({
            items: [],
            pagination: {
              page: 2,
              pageSize: 1,
              totalItems: 1,
              totalPages: 1,
            },
          });
        }
      },
    });

    const result = await syncGuestLibraryToCloud({
      userId: "user-1",
      storage,
      fetchFn: fetchMock,
      verificationPageSize: 1,
    });

    expect(result.status).toBe("verification_failed");
    expect(result.verificationPassed).toBe(false);
    expect(result.clearedGuestStorage).toBe(false);
    expect(storage.getItem(GUEST_LIBRARY_STORAGE_KEY)).not.toBeNull();
    const checkpoint = readGuestSyncCheckpoint(storage);
    expect(checkpoint?.verification.profileVerified).toBe(true);
    expect(checkpoint?.verification.seenVerified).toBe(true);
    expect(checkpoint?.verification.watchlistVerified).toBe(false);
  });

  it("fails verification when cloud profile preferences are missing or mismatched", async () => {
    // Case A: profileExists === false
    const storageA = createMemoryStorage();
    writeGuestLibraryData(createSampleGuestLibrary(1, 0), storageA);
    const cloudA: CloudStore = {
      profileExists: true,
      username: null,
      preferences: {
        preferredGenres: [],
        preferredLanguages: [],
        region: "IN",
        onboardingCompleted: false,
      },
      seen: [],
      watchlist: [],
    };

    const resA = await syncGuestLibraryToCloud({
      userId: "user-1",
      storage: storageA,
      fetchFn: createMockCloudFetch(cloudA, {
        onGet: (url) => {
          if (url === "/api/library/profile") {
            return jsonResponse({
              profileExists: false,
              username: null,
              preferences: {
                preferredGenres: [],
                preferredLanguages: [],
                region: "IN",
                onboardingCompleted: false,
              },
            });
          }
        },
      }),
    });
    expect(resA.status).toBe("verification_failed");
    expect(resA.clearedGuestStorage).toBe(false);
    expect(storageA.getItem(GUEST_LIBRARY_STORAGE_KEY)).not.toBeNull();

    // Case B: profile exists, but expected guest genres were dropped on GET /api/library/profile
    const storageB = createMemoryStorage();
    writeGuestLibraryData(createSampleGuestLibrary(1, 0), storageB);
    const cloudB: CloudStore = {
      profileExists: true,
      username: null,
      preferences: {
        preferredGenres: [],
        preferredLanguages: [],
        region: "IN",
        onboardingCompleted: false,
      },
      seen: [],
      watchlist: [],
    };

    const resB = await syncGuestLibraryToCloud({
      userId: "user-1",
      storage: storageB,
      fetchFn: createMockCloudFetch(cloudB, {
        onGet: (url) => {
          if (url === "/api/library/profile") {
            return jsonResponse({
              profileExists: true,
              username: null,
              preferences: {
                preferredGenres: [28], // missing genre 878!
                preferredLanguages: ["en", "hi"],
                region: "IN",
                onboardingCompleted: true,
              },
            });
          }
        },
      }),
    });
    expect(resB.status).toBe("verification_failed");
    expect(resB.clearedGuestStorage).toBe(false);
    expect(storageB.getItem(GUEST_LIBRARY_STORAGE_KEY)).not.toBeNull();
  });

  it("passes verification when newer cloud timestamps and explicit cloud feedback are legitimately preserved, and rejects silent feedback downgrades", async () => {
    const storage = createMemoryStorage();
    const olderGuestLike: SeenMediaEntry = {
      ...makeSeen(1),
      feedback: "neutral",
      watchedAt: "2026-04-01T00:00:00.000Z",
    };
    const equalTsGuestLike: SeenMediaEntry = {
      ...makeSeen(2),
      feedback: "like",
      watchedAt: "2026-04-12T10:00:00.000Z",
    };
    const olderWatchlist: WatchlistEntry = {
      ...makeWatchlist(1),
      addedAt: "2026-04-01T00:00:00.000Z",
    };
    writeGuestLibraryData(
      {
        prefs: createSampleGuestLibrary(0, 0).prefs,
        seen: [olderGuestLike, equalTsGuestLike],
        watchlist: [olderWatchlist],
      },
      storage,
    );

    const cloud: CloudStore = {
      profileExists: true,
      username: "cinephile",
      preferences: {
        preferredGenres: [35],
        preferredLanguages: ["ja"],
        region: "US",
        onboardingCompleted: true,
      },
      seen: [
        // Newer cloud entry with explicit "dislike" must be retained and accepted!
        {
          ...makeSeen(1),
          feedback: "dislike",
          watchedAt: "2026-04-14T12:00:00.000Z",
        },
        // Equal timestamp upgraded from neutral -> explicit "like"
        {
          ...makeSeen(2),
          feedback: "neutral",
          watchedAt: "2026-04-12T10:00:00.000Z",
        },
      ],
      watchlist: [
        // Newer cloud watchlist timestamp retained
        {
          ...makeWatchlist(1),
          addedAt: "2026-04-14T12:00:00.000Z",
        },
      ],
    };

    const result = await syncGuestLibraryToCloud({
      userId: "user-1",
      storage,
      fetchFn: createMockCloudFetch(cloud),
    });

    expect(result.status).toBe("synced");
    expect(result.verificationPassed).toBe(true);
    expect(result.clearedGuestStorage).toBe(true);
    expect(cloud.seen.find((s) => s.tmdbId === 1001)?.feedback).toBe("dislike");
    expect(cloud.seen.find((s) => s.tmdbId === 1002)?.feedback).toBe("like");

    // Negative check: if cloud silently downgraded an equal-timestamp guest "like" to "neutral", reject!
    const downgradeStorage = createMemoryStorage();
    writeGuestLibraryData(
      {
        prefs: createSampleGuestLibrary(0, 0).prefs,
        seen: [equalTsGuestLike],
        watchlist: [],
      },
      downgradeStorage,
    );
    const downgradeCloud: CloudStore = {
      profileExists: true,
      username: null,
      preferences: createSampleGuestLibrary(0, 0).prefs,
      seen: [{ ...equalTsGuestLike, feedback: "neutral" }],
      watchlist: [],
    };
    const downgradeRes = await syncGuestLibraryToCloud({
      userId: "user-1",
      storage: downgradeStorage,
      fetchFn: async (input) => {
        const url = String(input);
        if (url === "/api/library/sync") {
          return jsonResponse({
            batchId: null,
            overallStatus: "synced",
            profile: {
              status: "synced",
              attempted: true,
              updated: false,
              preferences: downgradeCloud.preferences,
            },
            seen: {
              status: "synced",
              submittedCount: 1,
              insertedCount: 0,
              updatedCount: 1,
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
        if (url === "/api/library/profile") {
          return jsonResponse({
            profileExists: true,
            username: null,
            preferences: downgradeCloud.preferences,
          });
        }
        return jsonResponse({
          items: downgradeCloud.seen,
          pagination: { page: 1, pageSize: 50, totalItems: 1, totalPages: 1 },
        });
      },
    });
    expect(downgradeRes.status).toBe("verification_failed");
    expect(downgradeRes.clearedGuestStorage).toBe(false);
    expect(downgradeStorage.getItem(GUEST_LIBRARY_STORAGE_KEY)).not.toBeNull();
  });

  it("resumes interrupted verification without re-posting sync chunks or duplicating library records", async () => {
    const storage = createMemoryStorage();
    writeGuestLibraryData(createSampleGuestLibrary(2, 2), storage);

    const cloud: CloudStore = {
      profileExists: false,
      username: null,
      preferences: {
        preferredGenres: [],
        preferredLanguages: [],
        region: "IN",
        onboardingCompleted: false,
      },
      seen: [],
      watchlist: [],
    };

    let postCount = 0;
    let failWatchlistVerify = true;
    const requestedUrls: string[] = [];

    const fetchMock = createMockCloudFetch(cloud, {
      onSyncPost: () => {
        postCount += 1;
      },
      onGet: (url) => {
        requestedUrls.push(url);
        if (failWatchlistVerify && url.startsWith("/api/library/watchlist")) {
          return jsonResponse({ error: { code: "INTERNAL_ERROR" } }, 500);
        }
      },
    });

    // Run 1: Sync POST succeeds, profile + seen verify succeed, watchlist verify fails with 500
    const first = await syncGuestLibraryToCloud({
      userId: "user-1",
      storage,
      fetchFn: fetchMock,
      verificationPageSize: 10,
    });

    expect(first.status).toBe("verification_failed");
    expect(first.clearedGuestStorage).toBe(false);
    expect(postCount).toBe(1);
    const checkpointAfterFail = readGuestSyncCheckpoint(storage);
    expect(checkpointAfterFail?.verification.profileVerified).toBe(true);
    expect(checkpointAfterFail?.verification.seenVerified).toBe(true);
    expect(checkpointAfterFail?.verification.watchlistVerified).toBe(false);

    // Run 2: Transient failure clears; resume verifies ONLY watchlist without re-POSTing chunks!
    failWatchlistVerify = false;
    requestedUrls.length = 0;

    const resumed = await syncGuestLibraryToCloud({
      userId: "user-1",
      storage,
      fetchFn: fetchMock,
      verificationPageSize: 10,
    });

    expect(resumed.status).toBe("synced");
    expect(resumed.verificationPassed).toBe(true);
    expect(resumed.clearedGuestStorage).toBe(true);
    expect(postCount).toBe(1); // Zero extra POSTs!
    expect(resumed.chunksAttempted).toBe(0);
    expect(requestedUrls).toEqual(["/api/library/watchlist?page=1&pageSize=10"]);
    expect(storage.getItem(GUEST_LIBRARY_STORAGE_KEY)).toBeNull();
  });

  it("resumes interrupted multi-chunk sync from checkpoint without re-sending completed chunks", async () => {
    const storage = createMemoryStorage();
    writeGuestLibraryData(createSampleGuestLibrary(4, 0), storage);

    const cloud: CloudStore = {
      profileExists: false,
      username: null,
      preferences: {
        preferredGenres: [],
        preferredLanguages: [],
        region: "IN",
        onboardingCompleted: false,
      },
      seen: [],
      watchlist: [],
    };

    const sentSeenBatches: number[][] = [];
    let attempt = 0;
    const baseFetch = createMockCloudFetch(cloud);

    const fetchMock = async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/library/sync") {
        attempt += 1;
        const body = JSON.parse(String(init?.body));
        const ids = (body.seen ?? []).map(
          (s: { tmdbId: number }) => s.tmdbId,
        );
        sentSeenBatches.push(ids);

        if (attempt === 2) {
          return jsonResponse({ error: { code: "SYNC_FAILED" } }, 500);
        }
      }
      return baseFetch(input, init);
    };

    const firstRun = await syncGuestLibraryToCloud({
      userId: "user-1",
      storage,
      fetchFn: fetchMock,
      maxItemsPerChunk: 2,
    });
    expect(firstRun.status).toBe("partial");
    expect(firstRun.clearedGuestStorage).toBe(false);
    expect(firstRun.remainingSeenCount).toBe(2);
    expect(storage.getItem(GUEST_LIBRARY_STORAGE_KEY)).not.toBeNull();

    const resumeRun = await syncGuestLibraryToCloud({
      userId: "user-1",
      storage,
      fetchFn: fetchMock,
      maxItemsPerChunk: 2,
    });
    expect(resumeRun.status).toBe("synced");
    expect(resumeRun.clearedGuestStorage).toBe(true);
    expect(sentSeenBatches).toEqual([
      [1001, 1002],
      [1003, 1004],
      [1003, 1004],
    ]);
    expect(storage.getItem(GUEST_LIBRARY_STORAGE_KEY)).toBeNull();
  });

  it("coalesces concurrent sync invocations and preserves guest edits made during sync or verification", async () => {
    const storage = createMemoryStorage();
    const initial = createSampleGuestLibrary(1, 0);
    writeGuestLibraryData(initial, storage);

    const cloud: CloudStore = {
      profileExists: false,
      username: null,
      preferences: {
        preferredGenres: [],
        preferredLanguages: [],
        region: "IN",
        onboardingCompleted: false,
      },
      seen: [],
      watchlist: [],
    };

    let postCalls = 0;
    let addedDuringVerification = false;
    const midSyncEntry = makeSeen(77);
    const verifyStageEntry = makeSeen(88);

    const baseFetch = createMockCloudFetch(cloud, {
      onSyncPost: () => {
        postCalls += 1;
      },
      onGet: (url) => {
        // Simulate a user modifying guest storage DURING final verification GET!
        if (!addedDuringVerification && url.startsWith("/api/library/seen")) {
          addedDuringVerification = true;
          const current = readGuestLibrarySnapshot(storage).envelope.data;
          writeGuestLibraryData(
            {
              ...current,
              seen: [...current.seen, verifyStageEntry],
            },
            storage,
          );
        }
      },
    });

    let releaseSync!: () => void;
    const gate = new Promise<void>((resolve) => {
      releaseSync = resolve;
    });

    const gatedFetch = async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input) === "/api/library/sync") {
        await gate;
      }
      return baseFetch(input, init);
    };

    const p1 = syncGuestLibraryToCloud({
      userId: "user-1",
      storage,
      fetchFn: gatedFetch,
    });
    const p2 = syncGuestLibraryToCloud({
      userId: "user-1",
      storage,
      fetchFn: gatedFetch,
    });

    // Write entry 77 while POST is in flight
    writeGuestLibraryData(
      {
        ...initial,
        seen: [...initial.seen, midSyncEntry],
      },
      storage,
    );

    releaseSync();
    const [r1, r2] = await Promise.all([p1, p2]);

    expect(postCalls).toBe(1);
    expect(r1).toEqual(r2);
    expect(r1.status).toBe("synced");
    expect(r1.verificationPassed).toBe(true);
    expect(r1.preservedMidSyncChanges).toBe(true);
    expect(r1.clearedGuestStorage).toBe(false);

    // Synced entry 1001 removed; BOTH mid-sync (77) and mid-verification (88) entries preserved!
    const afterRead = readGuestLibrarySnapshot(storage);
    expect(afterRead.envelope.data.seen.map((s) => s.tmdbId)).toEqual([
      midSyncEntry.tmdbId,
      verifyStageEntry.tmdbId,
    ]);
  });

  it("triggers sync only on unauthenticated-to-authenticated transition when guest data exists", async () => {
    const storage = createMemoryStorage();

    const noDataResult = await handleGuestToAuthenticatedTransition({
      previousUserId: null,
      nextUserId: "user-1",
      storage,
      fetchFn: async () => {
        throw new Error("Should not fetch");
      },
    });
    expect(noDataResult).toBeNull();

    writeGuestLibraryData(createSampleGuestLibrary(1, 0), storage);
    const nonGuestTransition = await handleGuestToAuthenticatedTransition({
      previousUserId: "user-0",
      nextUserId: "user-1",
      storage,
      fetchFn: async () => {
        throw new Error("Should not fetch");
      },
    });
    // Preserved unsynced local entries untouched during account switch
    expect(nonGuestTransition).toBeNull();
  });

  it("handles empty-delta mid-sync revert cleanup, interrupted sync resume, retry, and repeated idempotent sync safely", async () => {
    const storage = createMemoryStorage();
    const emptyCloud: CloudStore = {
      profileExists: true,
      username: null,
      preferences: {
        preferredGenres: [],
        preferredLanguages: [],
        region: "IN",
        onboardingCompleted: false,
      },
      seen: [],
      watchlist: [],
    };

    // 1. Empty delta with no pending data -> no HTTP requests, preserves empty state
    writeGuestLibraryData(
      {
        seen: [],
        watchlist: [],
        prefs: {
          preferredGenres: [],
          preferredLanguages: [],
          region: "IN",
          onboardingCompleted: false,
        },
      },
      storage,
    );
    const noPendingFetch = vi.fn(async () => {
      throw new Error("Unexpected fetch on no_pending_data");
    });
    const emptyRes = await syncGuestLibraryToCloud({
      userId: "user-empty-delta",
      storage,
      fetchFn: noPendingFetch,
    });
    expect(emptyRes.status).toBe("no_pending_data");
    expect(emptyRes.chunksAttempted).toBe(0);
    expect(noPendingFetch).not.toHaveBeenCalled();

    // 2. Empty delta with pending data (synced entry verified; mid-sync add+revert leaves net empty delta)
    const initialSeen = makeSeen(501);
    const initialData = {
      seen: [initialSeen],
      watchlist: [],
      prefs: {
        preferredGenres: [],
        preferredLanguages: [],
        region: "IN" as const,
        onboardingCompleted: false,
      },
    };
    writeGuestLibraryData(initialData, storage);

    let releaseSync!: () => void;
    const syncGate = new Promise<void>((resolve) => {
      releaseSync = resolve;
    });

    const baseFetch = createMockCloudFetch(emptyCloud);
    const gatedFetch = async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input) === "/api/library/sync") {
        await syncGate;
      }
      return baseFetch(input, init);
    };

    const syncPromise = syncGuestLibraryToCloud({
      userId: "user-empty-delta",
      storage,
      fetchFn: gatedFetch,
    });

    // Mid-sync: add temporary item then remove it before sync resolves -> revision bumps, net unsynced delta = 0
    const tempEntry = makeSeen(9999);
    writeGuestLibraryData({ ...initialData, seen: [initialSeen, tempEntry] }, storage);
    writeGuestLibraryData(initialData, storage);

    releaseSync();
    const cleanedRes = await syncPromise;
    expect(cleanedRes.status).toBe("synced");
    expect(cleanedRes.verificationPassed).toBe(true);
    expect(cleanedRes.clearedGuestStorage).toBe(true);
    expect(cleanedRes.preservedMidSyncChanges).toBe(false);
    expect(readGuestLibrarySnapshot(storage).exists).toBe(false);
    expect(readGuestSyncCheckpoint(storage)).toBeNull();
    expect(emptyCloud.seen.map((s) => s.tmdbId)).toEqual([initialSeen.tmdbId]);

    // 3. Repeated synchronization after cleanup -> no_pending_data, zero duplicate cloud writes
    const repeatRes = await syncGuestLibraryToCloud({
      userId: "user-empty-delta",
      storage,
      fetchFn: noPendingFetch,
    });
    expect(repeatRes.status).toBe("no_pending_data");
    expect(emptyCloud.seen).toHaveLength(1);

    // 4. Interrupted verification / failure preserves guest data & checkpoint, retries safely
    const retryCloud: CloudStore = {
      profileExists: true,
      username: null,
      preferences: {
        preferredGenres: [],
        preferredLanguages: [],
        region: "IN",
        onboardingCompleted: false,
      },
      seen: [],
      watchlist: [],
    };
    const retryEntry = makeSeen(602);
    writeGuestLibraryData(
      {
        seen: [retryEntry],
        watchlist: [],
        prefs: retryCloud.preferences,
      },
      storage,
    );

    let failVerificationGet = true;
    let retryPostCalls = 0;
    const retryBaseFetch = createMockCloudFetch(retryCloud, {
      onSyncPost: () => {
        retryPostCalls += 1;
      },
    });
    const interruptedFetch = async (
      input: RequestInfo | URL,
      init?: RequestInit,
    ) => {
      if (
        failVerificationGet &&
        String(input).startsWith("/api/library/seen") &&
        (init?.method ?? "GET") === "GET"
      ) {
        return new Response("gateway timeout", { status: 504 });
      }
      return retryBaseFetch(input, init);
    };

    const interruptedRes = await syncGuestLibraryToCloud({
      userId: "user-retry",
      storage,
      fetchFn: interruptedFetch,
    });
    expect(interruptedRes.status).toBe("verification_failed");
    expect(interruptedRes.clearedGuestStorage).toBe(false);
    expect(readGuestLibrarySnapshot(storage).exists).toBe(true);
    expect(readGuestSyncCheckpoint(storage)).not.toBeNull();

    // Retry resumes from checkpoint without re-posting already-synced chunk, then cleans up
    failVerificationGet = false;
    const recoveredRes = await syncGuestLibraryToCloud({
      userId: "user-retry",
      storage,
      fetchFn: interruptedFetch,
    });
    expect(retryPostCalls).toBe(1);
    expect(recoveredRes.status).toBe("synced");
    expect(recoveredRes.clearedGuestStorage).toBe(true);
    expect(readGuestLibrarySnapshot(storage).exists).toBe(false);
    expect(readGuestSyncCheckpoint(storage)).toBeNull();
  });
});
