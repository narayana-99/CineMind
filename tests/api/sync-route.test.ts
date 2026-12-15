import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { POST as postSyncRoute } from "@/app/api/library/sync/route";
import { MAX_JSON_BODY_BYTES } from "@/lib/api/body-reader";
import { SlidingWindowRateLimiter } from "@/lib/api/rate-limiter";
import { handleLibrarySyncPost } from "@/lib/api/sync-service";
import { SupabaseAuthServiceError } from "@/lib/supabase/server";

const mockGetAuthenticatedUser = vi.fn();
const mockCreateSupabaseServerClient = vi.fn();
const mockCreateSupabaseAdminClient = vi.fn();

const mockFetchUserProfile = vi.fn();
const mockUpdateUserProfile = vi.fn();
const mockFetchSeenMoviesForTmdbIds = vi.fn();
const mockUpsertSeenMovies = vi.fn();
const mockFetchWatchlistForTmdbIds = vi.fn();
const mockUpsertWatchlistItems = vi.fn();
const mockRecordRecommendationEvent = vi.fn();
const mockRecordRecommendationEvents = vi.fn();

vi.mock("@/lib/supabase/server", async () => {
  const actual = await vi.importActual<typeof import("@/lib/supabase/server")>(
    "@/lib/supabase/server",
  );
  return {
    ...actual,
    getAuthenticatedUser: () => mockGetAuthenticatedUser(),
    createSupabaseServerClient: () => mockCreateSupabaseServerClient(),
  };
});

vi.mock("@/lib/supabase/admin", () => ({
  createSupabaseAdminClient: () => mockCreateSupabaseAdminClient(),
}));

vi.mock("@/lib/supabase/queries", async () => {
  const actual = await vi.importActual<typeof import("@/lib/supabase/queries")>(
    "@/lib/supabase/queries",
  );
  return {
    ...actual,
    fetchUserProfile: (...args: unknown[]) => mockFetchUserProfile(...args),
    updateUserProfile: (...args: unknown[]) => mockUpdateUserProfile(...args),
    fetchSeenMoviesForTmdbIds: (...args: unknown[]) =>
      mockFetchSeenMoviesForTmdbIds(...args),
    upsertSeenMovies: (...args: unknown[]) => mockUpsertSeenMovies(...args),
    fetchWatchlistForTmdbIds: (...args: unknown[]) =>
      mockFetchWatchlistForTmdbIds(...args),
    upsertWatchlistItems: (...args: unknown[]) =>
      mockUpsertWatchlistItems(...args),
    recordRecommendationEvent: (...args: unknown[]) =>
      mockRecordRecommendationEvent(...args),
    recordRecommendationEvents: (...args: unknown[]) =>
      mockRecordRecommendationEvents(...args),
  };
});

function buildJsonRequest(
  body: unknown,
  headers: Record<string, string> = {},
): Request {
  return new Request("https://cinemind.local/api/library/sync", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...headers,
    },
    body: typeof body === "string" ? body : JSON.stringify(body),
  });
}

const AUTH_USER = {
  id: "11111111-1111-4111-8111-111111111111",
  email: "viewer@cinemind.test",
};

const FAKE_SUPABASE = { kind: "rls-cookie-client" };

function freshLimiter(maxRequests = 30) {
  return new SlidingWindowRateLimiter({
    authenticated: { maxRequests, windowMs: 60_000 },
  });
}

describe("POST /api/library/sync", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockGetAuthenticatedUser.mockResolvedValue(AUTH_USER);
    mockCreateSupabaseServerClient.mockResolvedValue(FAKE_SUPABASE);
    mockFetchUserProfile.mockResolvedValue(null);
    mockUpdateUserProfile.mockImplementation(
      async (_supabase: unknown, userId: string, updates: Record<string, unknown>) => ({
        id: userId,
        username: (updates.username as string | null | undefined) ?? null,
        preferred_genres: (updates.preferred_genres as number[] | undefined) ?? [],
        preferred_languages:
          (updates.preferred_languages as string[] | undefined) ?? [],
        region: (updates.region as string | undefined) ?? "IN",
        onboarding_completed: Boolean(updates.onboarding_completed),
        updated_at:
          (updates.updated_at as string | undefined) ??
          "2026-04-12T10:00:00.000Z",
      }),
    );
    mockFetchSeenMoviesForTmdbIds.mockResolvedValue([]);
    mockUpsertSeenMovies.mockImplementation(
      async (_supabase: unknown, rows: Array<Record<string, unknown>>) =>
        rows.map((r, i) => ({
          id: `seen-row-${i}`,
          ...r,
        })),
    );
    mockFetchWatchlistForTmdbIds.mockResolvedValue([]);
    mockUpsertWatchlistItems.mockImplementation(
      async (_supabase: unknown, rows: Array<Record<string, unknown>>) =>
        rows.map((r, i) => ({
          id: `wl-row-${i}`,
          ...r,
        })),
    );
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("rejects unauthenticated requests with 401 and never touches Supabase writes or service_role", async () => {
    mockGetAuthenticatedUser.mockResolvedValue(null);

    const response = await handleLibrarySyncPost(
      buildJsonRequest({
        seen: [{ tmdbId: 550, mediaType: "movie", title: "Fight Club" }],
      }),
      { rateLimiter: freshLimiter() },
    );

    expect(response.status).toBe(401);
    const json = await response.json();
    expect(json.error.code).toBe("UNAUTHORIZED");
    expect(response.headers.get("Cache-Control")).toBe("private, no-store");
    expect(response.headers.get("Vary")).toBe("Cookie");
    expect(mockCreateSupabaseAdminClient).not.toHaveBeenCalled();
    expect(mockUpsertSeenMovies).not.toHaveBeenCalled();
    expect(mockRecordRecommendationEvent).not.toHaveBeenCalled();
    expect(mockRecordRecommendationEvents).not.toHaveBeenCalled();
  });

  it("returns 503 when Supabase auth service fails", async () => {
    mockGetAuthenticatedUser.mockRejectedValue(
      new SupabaseAuthServiceError("Auth upstream unavailable"),
    );

    const response = await postSyncRoute(
      buildJsonRequest({
        watchlist: [{ tmdbId: 603, mediaType: "movie", title: "The Matrix" }],
      }),
    );

    expect(response.status).toBe(503);
    const json = await response.json();
    expect(json.error.code).toBe("SUPABASE_AUTH_UNAVAILABLE");
  });

  it("validates strict payload contracts: rejects client userId, duplicate composite items, empty payload, and > 128 KiB", async () => {
    // 1. Client-supplied userId rejected
    const rUserId = await handleLibrarySyncPost(
      buildJsonRequest({
        userId: "evil-user",
        watchlist: [{ tmdbId: 603, mediaType: "movie", title: "The Matrix" }],
      }),
      { rateLimiter: freshLimiter() },
    );
    expect(rUserId.status).toBe(400);

    // 2. Empty no-op batch rejected
    const rEmpty = await handleLibrarySyncPost(
      buildJsonRequest({ seen: [], watchlist: [] }),
      { rateLimiter: freshLimiter() },
    );
    expect(rEmpty.status).toBe(400);

    // 3. Duplicate (tmdbId, mediaType) within seen batch rejected
    const rDup = await handleLibrarySyncPost(
      buildJsonRequest({
        seen: [
          { tmdbId: 550, mediaType: "movie", title: "Fight Club" },
          { tmdbId: 550, mediaType: "movie", title: "Fight Club Duplicate" },
        ],
      }),
      { rateLimiter: freshLimiter() },
    );
    expect(rDup.status).toBe(400);

    // 4. Oversized body (> 128 KiB) rejected with 413
    const hugePadding = "x".repeat(MAX_JSON_BODY_BYTES + 2048);
    const rBig = await handleLibrarySyncPost(
      new Request("https://cinemind.local/api/library/sync", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ hugePadding }),
      }),
      { rateLimiter: freshLimiter() },
    );
    expect(rBig.status).toBe(413);
  });

  it("keeps Movie and TV items with the same tmdbId separate within the same sync batch", async () => {
    const response = await handleLibrarySyncPost(
      buildJsonRequest({
        seen: [
          {
            tmdbId: 100,
            mediaType: "movie",
            title: "Movie #100",
            feedback: "like",
            watchedAt: "2026-04-10T10:00:00.000Z",
          },
          {
            tmdbId: 100,
            mediaType: "tv",
            title: "Series #100",
            feedback: "neutral",
            watchedAt: "2026-04-11T10:00:00.000Z",
          },
        ],
      }),
      { rateLimiter: freshLimiter() },
    );

    expect(response.status).toBe(200);
    const json = await response.json();
    expect(json.overallStatus).toBe("synced");
    expect(json.seen.insertedCount).toBe(2);
    expect(mockUpsertSeenMovies).toHaveBeenCalledTimes(1);
    const insertedRows = mockUpsertSeenMovies.mock.calls[0]?.[1] as Array<
      Record<string, unknown>
    >;
    expect(insertedRows).toHaveLength(2);
    expect(insertedRows.map((r) => `${r.media_type}:${r.tmdb_id}`)).toEqual([
      "movie:100",
      "tv:100",
    ]);
    // Neutral seen history must never emit positive recommendation events
    expect(mockRecordRecommendationEvent).not.toHaveBeenCalled();
    expect(mockRecordRecommendationEvents).not.toHaveBeenCalled();
  });

  it("merges profile non-destructively without downgrading cloud region or onboarding", async () => {
    mockFetchUserProfile.mockResolvedValue({
      id: AUTH_USER.id,
      username: "cloud_cinephile",
      preferred_genres: [18, 878],
      preferred_languages: ["en"],
      region: "US",
      onboarding_completed: true,
      updated_at: "2026-04-01T00:00:00.000Z",
    });

    const response = await handleLibrarySyncPost(
      buildJsonRequest({
        profile: {
          username: "guest_alias",
          preferredGenres: [878, 53, 12],
          preferredLanguages: ["HI", "en", "ta"],
          region: "IN",
          onboardingCompleted: false,
        },
      }),
      { rateLimiter: freshLimiter(), now: () => Date.parse("2026-04-12T12:00:00.000Z") },
    );

    expect(response.status).toBe(200);
    const json = await response.json();
    expect(json.profile.status).toBe("synced");
    expect(json.profile.updated).toBe(true);
    expect(json.profile.username).toBe("cloud_cinephile");
    expect(json.profile.preferences).toEqual({
      preferredGenres: [18, 878, 53, 12],
      preferredLanguages: ["en", "hi", "ta"],
      region: "US",
      onboardingCompleted: true,
    });
  });

  it("resolves seen and watchlist conflicts deterministically and preserves newer cloud preferences", async () => {
    mockFetchSeenMoviesForTmdbIds.mockResolvedValue([
      {
        id: "cloud-1",
        user_id: AUTH_USER.id,
        tmdb_id: 550,
        media_type: "movie",
        title: "Fight Club",
        poster_path: "/p1.jpg",
        genre_ids: [18],
        overview: "Cloud overview",
        original_language: "en",
        vote_average: 8.4,
        feedback: "like",
        watched_at: "2026-04-12T08:00:00.000Z",
      },
      {
        id: "cloud-2",
        user_id: AUTH_USER.id,
        tmdb_id: 603,
        media_type: "movie",
        title: "The Matrix",
        poster_path: null,
        genre_ids: [28],
        overview: "",
        original_language: "en",
        vote_average: 8.7,
        feedback: "dislike",
        watched_at: "2026-04-01T08:00:00.000Z",
      },
    ]);

    mockFetchWatchlistForTmdbIds.mockResolvedValue([
      {
        id: "wl-cloud-1",
        user_id: AUTH_USER.id,
        tmdb_id: 999,
        media_type: "tv",
        title: "Cloud Newer Show",
        poster_path: "/show.jpg",
        genre_ids: [10765],
        added_at: "2026-04-12T10:00:00.000Z",
      },
    ]);

    const response = await handleLibrarySyncPost(
      buildJsonRequest({
        seen: [
          // Older guest entry -> preserved cloud (not sent to upsert!)
          {
            tmdbId: 550,
            mediaType: "movie",
            title: "Fight Club",
            feedback: "dislike",
            watchedAt: "2026-04-05T08:00:00.000Z",
          },
          // Newer guest neutral -> keeps stronger cloud "dislike" while backfilling overview/poster and updating timestamp
          {
            tmdbId: 603,
            mediaType: "movie",
            title: "The Matrix",
            posterPath: "/matrix.jpg",
            overview: "Red pill or blue pill",
            feedback: "neutral",
            watchedAt: "2026-04-12T09:00:00.000Z",
          },
          // Brand new guest entry -> inserted
          {
            tmdbId: 155,
            mediaType: "movie",
            title: "The Dark Knight",
            feedback: "like",
            watchedAt: "2026-04-12T09:30:00.000Z",
          },
        ],
        watchlist: [
          // Identical older guest watchlist item -> preserved cloud
          {
            tmdbId: 999,
            mediaType: "tv",
            title: "Cloud Newer Show",
            genreIds: [10765],
            addedAt: "2026-04-02T00:00:00.000Z",
          },
          // Brand new guest watchlist item -> inserted
          {
            tmdbId: 27205,
            mediaType: "movie",
            title: "Inception",
            genreIds: [28, 878],
            addedAt: "2026-04-12T09:45:00.000Z",
          },
        ],
      }),
      { rateLimiter: freshLimiter() },
    );

    expect(response.status).toBe(200);
    const json = await response.json();
    expect(json.seen).toEqual({
      status: "synced",
      submittedCount: 3,
      insertedCount: 1,
      updatedCount: 1,
      preservedCloudCount: 1,
      failedEntries: [],
    });
    expect(json.watchlist).toEqual({
      status: "synced",
      submittedCount: 2,
      insertedCount: 1,
      updatedCount: 0,
      preservedCloudCount: 1,
      failedEntries: [],
    });

    const savedSeen = mockUpsertSeenMovies.mock.calls[0]?.[1] as Array<
      Record<string, unknown>
    >;
    expect(savedSeen).toHaveLength(2);
    const matrixRow = savedSeen.find((r) => r.tmdb_id === 603);
    expect(matrixRow?.feedback).toBe("dislike");
    expect(matrixRow?.poster_path).toBe("/matrix.jpg");
    expect(matrixRow?.overview).toBe("Red pill or blue pill");

    // Re-sending identical older entries preserves cloud with zero writes
    mockFetchSeenMoviesForTmdbIds.mockResolvedValue([
      {
        id: "cloud-1",
        user_id: AUTH_USER.id,
        tmdb_id: 550,
        media_type: "movie",
        title: "Fight Club",
        poster_path: "/p1.jpg",
        genre_ids: [18],
        overview: "Cloud overview",
        original_language: "en",
        vote_average: 8.4,
        feedback: "like",
        watched_at: "2026-04-12T08:00:00.000Z",
      },
    ]);
    mockUpsertSeenMovies.mockClear();

    const retryRes = await handleLibrarySyncPost(
      buildJsonRequest({
        seen: [
          {
            tmdbId: 550,
            mediaType: "movie",
            title: "Fight Club",
            feedback: "like",
            watchedAt: "2026-04-12T08:00:00.000Z",
          },
        ],
      }),
      { rateLimiter: freshLimiter() },
    );
    expect(retryRes.status).toBe(200);
    const retryJson = await retryRes.json();
    expect(retryJson.seen.preservedCloudCount).toBe(1);
    expect(mockUpsertSeenMovies).not.toHaveBeenCalled();
  });

  it("reports HTTP 207 partial success cleanly with failed entry identifiers and never leaks raw DB errors", async () => {
    mockUpsertSeenMovies.mockRejectedValue(
      new Error('duplicate key value violates unique constraint "raw_pg_secret"'),
    );

    const response = await handleLibrarySyncPost(
      buildJsonRequest({
        batchId: "chunk-partial-1",
        profile: { region: "IN", onboardingCompleted: true },
        seen: [
          { tmdbId: 550, mediaType: "movie", title: "Fight Club" },
          { tmdbId: 603, mediaType: "movie", title: "The Matrix" },
        ],
        watchlist: [
          { tmdbId: 27205, mediaType: "movie", title: "Inception" },
        ],
      }),
      { rateLimiter: freshLimiter() },
    );

    expect(response.status).toBe(207);
    const json = await response.json();
    expect(json.batchId).toBe("chunk-partial-1");
    expect(json.overallStatus).toBe("partial");
    expect(json.profile.status).toBe("synced");
    expect(json.watchlist.status).toBe("synced");
    expect(json.seen.status).toBe("failed");
    expect(json.seen.failedEntries).toEqual([
      { tmdbId: 550, mediaType: "movie" },
      { tmdbId: 603, mediaType: "movie" },
    ]);
    expect(JSON.stringify(json)).not.toContain("raw_pg_secret");
  });

  it("treats returned-row count mismatch as category failure and never returns 2xx when all attempted categories fail", async () => {
    // Watchlist mismatch only alongside succeeding profile -> 207
    mockUpsertWatchlistItems.mockResolvedValue([]);
    const partialRes = await handleLibrarySyncPost(
      buildJsonRequest({
        profile: { region: "GB", onboardingCompleted: true },
        watchlist: [{ tmdbId: 101, mediaType: "tv", title: "Test Show" }],
      }),
      { rateLimiter: freshLimiter() },
    );
    expect(partialRes.status).toBe(207);
    const partialJson = await partialRes.json();
    expect(partialJson.watchlist.status).toBe("failed");
    expect(partialJson.watchlist.failedEntries).toEqual([
      { tmdbId: 101, mediaType: "tv" },
    ]);

    // All attempted categories fail -> HTTP 500 (never 2xx!)
    mockFetchUserProfile.mockRejectedValue(new Error("internal db timeout"));
    mockUpsertSeenMovies.mockRejectedValue(new Error("internal pg error"));
    const allFailRes = await handleLibrarySyncPost(
      buildJsonRequest({
        profile: { region: "US", onboardingCompleted: true },
        seen: [{ tmdbId: 550, mediaType: "movie", title: "Fight Club" }],
      }),
      { rateLimiter: freshLimiter() },
    );
    expect(allFailRes.status).toBe(500);
    const allFailJson = await allFailRes.json();
    expect(allFailJson.error.code).toBe("SYNC_FAILED");
    expect(allFailJson.error.retryable).toBe(true);
    expect(JSON.stringify(allFailJson)).not.toContain("internal db timeout");
    expect(JSON.stringify(allFailJson)).not.toContain("internal pg error");
  });

  it("enforces dedicated authenticated rate limits with 429 and Retry-After", async () => {
    const limiter = freshLimiter(2);
    const req = () =>
      handleLibrarySyncPost(
        buildJsonRequest({
          watchlist: [{ tmdbId: 603, mediaType: "movie", title: "The Matrix" }],
        }),
        { rateLimiter: limiter, now: () => 1_700_000_000_000 },
      );

    expect((await req()).status).toBe(200);
    expect((await req()).status).toBe(200);

    const limited = await req();
    expect(limited.status).toBe(429);
    expect(limited.headers.get("Retry-After")).toBe("60");
    const json = await limited.json();
    expect(json.error.code).toBe("RATE_LIMITED");
  });
});
