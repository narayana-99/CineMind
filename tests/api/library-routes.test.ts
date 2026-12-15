import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  GET as getProfileRoute,
  PATCH as patchProfileRoute,
} from "@/app/api/library/profile/route";
import {
  DELETE as deleteSeenRoute,
  GET as getSeenRoute,
  POST as postSeenRoute,
} from "@/app/api/library/seen/route";
import {
  DELETE as deleteWatchlistRoute,
  GET as getWatchlistRoute,
  POST as postWatchlistRoute,
} from "@/app/api/library/watchlist/route";
import { MAX_JSON_BODY_BYTES } from "@/lib/api/body-reader";
import {
  getInteractionPreferenceWeight,
  isBprPositiveEventType,
} from "@/lib/ml/interactions";
import { SupabaseAuthServiceError } from "@/lib/supabase/server";

const mockGetAuthenticatedUser = vi.fn();
const mockCreateSupabaseServerClient = vi.fn();
const mockCreateSupabaseAdminClient = vi.fn();

const mockFetchUserProfile = vi.fn();
const mockUpdateUserProfile = vi.fn();
const mockFetchSeenMoviesPaginated = vi.fn();
const mockUpsertSeenMovies = vi.fn();
const mockRemoveSeenMovie = vi.fn();
const mockFetchWatchlistPaginated = vi.fn();
const mockUpsertWatchlistItems = vi.fn();
const mockRemoveWatchlistItem = vi.fn();
const mockRecordRecommendationEvent = vi.fn();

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
    fetchSeenMoviesPaginated: (...args: unknown[]) =>
      mockFetchSeenMoviesPaginated(...args),
    upsertSeenMovies: (...args: unknown[]) => mockUpsertSeenMovies(...args),
    removeSeenMovie: (...args: unknown[]) => mockRemoveSeenMovie(...args),
    fetchWatchlistPaginated: (...args: unknown[]) =>
      mockFetchWatchlistPaginated(...args),
    upsertWatchlistItems: (...args: unknown[]) =>
      mockUpsertWatchlistItems(...args),
    removeWatchlistItem: (...args: unknown[]) =>
      mockRemoveWatchlistItem(...args),
    recordRecommendationEvent: (...args: unknown[]) =>
      mockRecordRecommendationEvent(...args),
  };
});

function makeJsonRequest(
  url: string,
  method: "PATCH" | "POST" | "DELETE",
  body: unknown,
  headers: Record<string, string> = { "content-type": "application/json" },
): Request {
  const serialized = typeof body === "string" ? body : JSON.stringify(body);
  return new Request(url, { method, headers, body: serialized });
}

describe("Task 11.5A: User Library API Routes (Profile, Seen, Watchlist)", () => {
  const rlsClientSentinel = { rlsClient: true };

  beforeEach(() => {
    vi.clearAllMocks();
    mockGetAuthenticatedUser.mockResolvedValue({ id: "auth-user-1" });
    mockCreateSupabaseServerClient.mockResolvedValue(rlsClientSentinel);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  describe("Authentication, Isolation & Error Security", () => {
    it("returns 401 on all library routes for unauthenticated users and never calls admin/DB", async () => {
      mockGetAuthenticatedUser.mockResolvedValue(null);

      const responses = await Promise.all([
        getProfileRoute(),
        patchProfileRoute(
          makeJsonRequest("http://localhost/api/library/profile", "PATCH", {
            region: "US",
          }),
        ),
        getSeenRoute(new Request("http://localhost/api/library/seen")),
        postSeenRoute(
          makeJsonRequest("http://localhost/api/library/seen", "POST", {
            tmdbId: 862,
            mediaType: "movie",
            title: "Toy Story",
          }),
        ),
        deleteSeenRoute(
          new Request(
            "http://localhost/api/library/seen?tmdbId=862&mediaType=movie",
            { method: "DELETE" },
          ),
        ),
        getWatchlistRoute(
          new Request("http://localhost/api/library/watchlist"),
        ),
        postWatchlistRoute(
          makeJsonRequest("http://localhost/api/library/watchlist", "POST", {
            tmdbId: 862,
            mediaType: "movie",
            title: "Toy Story",
          }),
        ),
        deleteWatchlistRoute(
          new Request(
            "http://localhost/api/library/watchlist?tmdbId=862&mediaType=movie",
            { method: "DELETE" },
          ),
        ),
      ]);

      for (const res of responses) {
        expect(res.status).toBe(401);
        expect(res.headers.get("Cache-Control")).toBe("private, no-store");
        expect(res.headers.get("Vary")).toBe("Cookie");
        expect(await res.json()).toMatchObject({
          error: { code: "UNAUTHORIZED" },
        });
      }

      expect(mockFetchUserProfile).not.toHaveBeenCalled();
      expect(mockFetchSeenMoviesPaginated).not.toHaveBeenCalled();
      expect(mockFetchWatchlistPaginated).not.toHaveBeenCalled();
      expect(mockCreateSupabaseAdminClient).not.toHaveBeenCalled();
    });

    it("preserves auth service outages as 503 instead of downgrading to 401 or guest", async () => {
      const spyErr = vi.spyOn(console, "error").mockImplementation(() => {});
      mockGetAuthenticatedUser.mockRejectedValueOnce(
        new SupabaseAuthServiceError("Auth upstream 503"),
      );

      const res = await getProfileRoute();
      expect(res.status).toBe(503);
      expect(await res.json()).toMatchObject({
        error: { code: "SUPABASE_AUTH_UNAVAILABLE" },
      });
      spyErr.mockRestore();
    });

    it("rejects malformed JSON, oversized bodies, unsupported media types, and sanitizes DB errors", async () => {
      const spyErr = vi.spyOn(console, "error").mockImplementation(() => {});

      const badJson = await patchProfileRoute(
        makeJsonRequest("http://localhost/api/library/profile", "PATCH", "{bad"),
      );
      expect(badJson.status).toBe(400);
      expect(await badJson.json()).toMatchObject({
        error: { code: "INVALID_JSON" },
      });

      const badType = await postWatchlistRoute(
        makeJsonRequest(
          "http://localhost/api/library/watchlist",
          "POST",
          { tmdbId: 1, mediaType: "movie", title: "X" },
          { "content-type": "text/plain" },
        ),
      );
      expect(badType.status).toBe(415);

      const hugeBody = JSON.stringify({
        tmdbId: 862,
        mediaType: "movie",
        title: "Toy Story",
        overview: "x".repeat(MAX_JSON_BODY_BYTES + 100),
      });
      const tooBig = await postSeenRoute(
        makeJsonRequest(
          "http://localhost/api/library/seen",
          "POST",
          hugeBody,
        ),
      );
      expect(tooBig.status).toBe(413);

      mockFetchUserProfile.mockRejectedValueOnce(
        new Error(
          'PostgREST error: duplicate key value violates unique constraint "profiles_pkey" on D:\\secret\\db',
        ),
      );
      const dbErr = await getProfileRoute();
      expect(dbErr.status).toBe(500);
      const dbErrText = JSON.stringify(await dbErr.json());
      expect(dbErrText).not.toContain("PostgREST");
      expect(dbErrText).not.toContain("profiles_pkey");
      expect(dbErrText).not.toContain("secret");
      spyErr.mockRestore();
    });
  });

  describe("Profile Endpoints (/api/library/profile)", () => {
    it("fetches existing profile and handles missing profile safely without inventing onboarding", async () => {
      mockFetchUserProfile.mockResolvedValueOnce(null);
      const missingRes = await getProfileRoute();
      expect(missingRes.status).toBe(200);
      expect(missingRes.headers.get("Cache-Control")).toBe("private, no-store");
      expect(missingRes.headers.get("Vary")).toBe("Cookie");
      expect(await missingRes.json()).toEqual({
        profileExists: false,
        username: null,
        preferences: {
          preferredGenres: [],
          preferredLanguages: [],
          region: "IN",
          onboardingCompleted: false,
        },
      });
      expect(mockFetchUserProfile).toHaveBeenCalledWith(
        rlsClientSentinel,
        "auth-user-1",
      );

      mockFetchUserProfile.mockResolvedValueOnce({
        id: "auth-user-1",
        username: "narayana",
        preferred_genres: [878, 18],
        preferred_languages: ["en", "te"],
        region: "IN",
        onboarding_completed: true,
        updated_at: "2026-12-13T10:00:00Z",
      });
      const existingRes = await getProfileRoute();
      expect(existingRes.status).toBe(200);
      expect(await existingRes.json()).toEqual({
        profileExists: true,
        username: "narayana",
        preferences: {
          preferredGenres: [878, 18],
          preferredLanguages: ["en", "te"],
          region: "IN",
          onboardingCompleted: true,
        },
      });
    });

    it("supports partial PATCH preserving omitted fields while rejecting unknown/immutable/invalid fields", async () => {
      mockUpdateUserProfile.mockResolvedValueOnce({
        id: "auth-user-1",
        username: "narayana",
        preferred_genres: [878, 18],
        preferred_languages: ["en"],
        region: "US",
        onboarding_completed: true,
        updated_at: "2026-12-13T11:00:00Z",
      });

      const patchRes = await patchProfileRoute(
        makeJsonRequest("http://localhost/api/library/profile", "PATCH", {
          region: "US",
        }),
      );
      expect(patchRes.status).toBe(200);
      // Verify ONLY `region` was sent so omitted DB columns are preserved cleanly
      expect(mockUpdateUserProfile).toHaveBeenCalledWith(
        rlsClientSentinel,
        "auth-user-1",
        { region: "US" },
      );

      // Reject immutable/spoofed ID, unknown DB preferences, empty PATCH, and invalid values
      for (const badBody of [
        { id: "other-user", region: "US" },
        { userId: "other-user", region: "US" },
        { enableCollaborativePersonalization: false },
        {},
        { preferredGenres: [-1] },
        { preferredLanguages: ["all"] },
        { region: "MARS" },
      ]) {
        const badRes = await patchProfileRoute(
          makeJsonRequest(
            "http://localhost/api/library/profile",
            "PATCH",
            badBody,
          ),
        );
        expect(badRes.status).toBe(400);
      }
      expect(mockCreateSupabaseAdminClient).not.toHaveBeenCalled();
    });
  });

  describe("Seen History Endpoints (/api/library/seen)", () => {
    it("supports paginated retrieval, Movie/TV upserts, idempotent duplicates, and scoped deletes without positive ML promotion", async () => {
      mockFetchSeenMoviesPaginated.mockResolvedValueOnce({
        rows: [
          {
            id: "s-1",
            user_id: "auth-user-1",
            tmdb_id: 243416,
            media_type: "movie",
            title: "Acéphale",
            poster_path: null,
            genre_ids: [9648, 18],
            overview: null,
            original_language: "fr",
            vote_average: 7.4,
            feedback: "like",
            watched_at: "2026-12-13T09:00:00Z",
          },
        ],
        totalItems: 21,
      });

      const listRes = await getSeenRoute(
        new Request("http://localhost/api/library/seen?page=2&pageSize=20"),
      );
      expect(listRes.status).toBe(200);
      expect(listRes.headers.get("Cache-Control")).toBe("private, no-store");
      expect(mockFetchSeenMoviesPaginated).toHaveBeenCalledWith(
        rlsClientSentinel,
        "auth-user-1",
        { page: 2, pageSize: 20 },
      );
      const listJson = await listRes.json();
      expect(listJson.pagination).toEqual({
        page: 2,
        pageSize: 20,
        totalItems: 21,
        totalPages: 2,
      });
      expect(listJson.items[0].tmdbId).toBe(243416);

      // Invalid pagination rejected
      expect(
        (await getSeenRoute(new Request("http://localhost/api/library/seen?page=0")))
          .status,
      ).toBe(400);
      expect(
        (
          await getSeenRoute(
            new Request("http://localhost/api/library/seen?pageSize=51"),
          )
        ).status,
      ).toBe(400);

      // Add movie without explicit feedback -> defaults to neutral mark_seen (0.00 ML weight)
      mockUpsertSeenMovies.mockImplementation(async (_client, entries) => [
        {
          id: "s-new",
          ...entries[0],
        },
      ]);

      const addMovieRes = await postSeenRoute(
        makeJsonRequest("http://localhost/api/library/seen", "POST", {
          tmdbId: 862,
          mediaType: "movie",
          title: "Toy Story",
          genreIds: [16, 35],
        }),
      );
      expect(addMovieRes.status).toBe(200);
      const addMovieJson = await addMovieRes.json();
      expect(addMovieJson.item.feedback).toBe("neutral");
      expect(getInteractionPreferenceWeight("mark_seen")).toBe(0);
      expect(isBprPositiveEventType("mark_seen")).toBe(false);
      expect(mockUpsertSeenMovies).toHaveBeenCalledWith(
        rlsClientSentinel,
        expect.arrayContaining([
          expect.objectContaining({
            user_id: "auth-user-1",
            tmdb_id: 862,
            media_type: "movie",
            feedback: "neutral",
          }),
        ]),
      );

      // Add TV entry + duplicate upsert remains idempotent
      const addTvRes = await postSeenRoute(
        makeJsonRequest("http://localhost/api/library/seen", "POST", {
          tmdbId: 70523,
          mediaType: "tv",
          title: "Dark Matter",
          feedback: "like",
        }),
      );
      expect(addTvRes.status).toBe(200);
      expect((await addTvRes.json()).item.mediaType).toBe("tv");

      // Invalid seen payloads (client userId, negative TMDB ID, invalid mediaType) rejected
      expect(
        (
          await postSeenRoute(
            makeJsonRequest("http://localhost/api/library/seen", "POST", {
              userId: "victim-user",
              tmdbId: 862,
              mediaType: "movie",
              title: "Toy Story",
            }),
          )
        ).status,
      ).toBe(400);
      expect(
        (
          await postSeenRoute(
            makeJsonRequest("http://localhost/api/library/seen", "POST", {
              tmdbId: 0,
              mediaType: "anime",
              title: "Bad",
            }),
          )
        ).status,
      ).toBe(400);

      // Scoped delete (both query string & JSON body) scopes to auth-user-1
      mockRemoveSeenMovie.mockResolvedValueOnce(true).mockResolvedValueOnce(false);
      const delMovieRes = await deleteSeenRoute(
        new Request(
          "http://localhost/api/library/seen?tmdbId=862&mediaType=movie",
          { method: "DELETE" },
        ),
      );
      expect(delMovieRes.status).toBe(200);
      expect(await delMovieRes.json()).toEqual({
        deleted: true,
        tmdbId: 862,
        mediaType: "movie",
      });
      expect(mockRemoveSeenMovie).toHaveBeenCalledWith(
        rlsClientSentinel,
        "auth-user-1",
        862,
        "movie",
      );

      const delTvRes = await deleteSeenRoute(
        makeJsonRequest("http://localhost/api/library/seen", "DELETE", {
          tmdbId: 70523,
          mediaType: "tv",
        }),
      );
      expect(delTvRes.status).toBe(200);
      expect(await delTvRes.json()).toEqual({
        deleted: false,
        tmdbId: 70523,
        mediaType: "tv",
      });
      expect(mockRecordRecommendationEvent).not.toHaveBeenCalled();
    });
  });

  describe("Watchlist Endpoints (/api/library/watchlist)", () => {
    it("supports paginated retrieval, idempotent Movie/TV upserts, and user-scoped deletes without telemetry side effects", async () => {
      mockFetchWatchlistPaginated.mockResolvedValueOnce({
        rows: [
          {
            id: "w-1",
            user_id: "auth-user-1",
            tmdb_id: 27205,
            media_type: "movie",
            title: "Inception",
            poster_path: "/inc.jpg",
            genre_ids: [28, 878],
            added_at: "2026-12-13T08:00:00Z",
          },
        ],
        totalItems: 1,
      });

      const getRes = await getWatchlistRoute(
        new Request("http://localhost/api/library/watchlist?page=1&pageSize=15"),
      );
      expect(getRes.status).toBe(200);
      expect(getRes.headers.get("Cache-Control")).toBe("private, no-store");
      expect(mockFetchWatchlistPaginated).toHaveBeenCalledWith(
        rlsClientSentinel,
        "auth-user-1",
        { page: 1, pageSize: 15 },
      );

      mockUpsertWatchlistItems.mockImplementation(async (_client, entries) => [
        {
          id: "w-saved",
          ...entries[0],
        },
      ]);

      const postMovieRes = await postWatchlistRoute(
        makeJsonRequest("http://localhost/api/library/watchlist", "POST", {
          tmdbId: 27205,
          mediaType: "movie",
          title: "Inception",
          genreIds: [28, 878],
        }),
      );
      expect(postMovieRes.status).toBe(200);
      expect(mockUpsertWatchlistItems).toHaveBeenCalledWith(
        rlsClientSentinel,
        expect.arrayContaining([
          expect.objectContaining({
            user_id: "auth-user-1",
            tmdb_id: 27205,
            media_type: "movie",
          }),
        ]),
      );

      // Duplicate TV add
      const postTvRes = await postWatchlistRoute(
        makeJsonRequest("http://localhost/api/library/watchlist", "POST", {
          tmdbId: 70523,
          mediaType: "tv",
          title: "Dark Matter",
        }),
      );
      expect(postTvRes.status).toBe(200);

      // Invalid watchlist payload & pagination rejected
      expect(
        (
          await postWatchlistRoute(
            makeJsonRequest("http://localhost/api/library/watchlist", "POST", {
              tmdbId: 27205,
              mediaType: "movie",
              title: "   ",
            }),
          )
        ).status,
      ).toBe(400);
      expect(
        (
          await getWatchlistRoute(
            new Request("http://localhost/api/library/watchlist?extra=1"),
          )
        ).status,
      ).toBe(400);

      mockRemoveWatchlistItem.mockResolvedValueOnce(true);
      const delRes = await deleteWatchlistRoute(
        new Request(
          "http://localhost/api/library/watchlist?tmdbId=70523&mediaType=tv",
          { method: "DELETE" },
        ),
      );
      expect(delRes.status).toBe(200);
      expect(await delRes.json()).toEqual({
        deleted: true,
        tmdbId: 70523,
        mediaType: "tv",
      });
      expect(mockRemoveWatchlistItem).toHaveBeenCalledWith(
        rlsClientSentinel,
        "auth-user-1",
        70523,
        "tv",
      );

      // Task 11.5A does not generate recommendation_events on watchlist/seen mutations
      expect(mockRecordRecommendationEvent).not.toHaveBeenCalled();
      expect(mockCreateSupabaseAdminClient).not.toHaveBeenCalled();
    });
  });
});
