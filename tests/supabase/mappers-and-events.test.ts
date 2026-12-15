import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  buildVectorizableItemLookup,
  mapProfileRowToRecommendationPreferences,
  mapProfileRowToUserPreferences,
  mapRecommendationEventRowsToSignals,
  mapRecommendationEventRowToSignal,
  mapSeenMovieRowsToEntries,
  mapSeenMovieRowToEntry,
  mapWatchlistRowsToEntries,
  mapWatchlistRowToEntry,
} from "@/lib/supabase/mappers";
import { fetchRecentRecommendationEvents } from "@/lib/supabase/queries";
import { getAuthenticatedRecentRecommendationEvents } from "@/lib/supabase/server";
import type {
  ProfileTableRow,
  RecommendationEventTableRow,
  SeenMovieTableRow,
  WatchlistTableRow,
} from "@/lib/supabase/types";

const mockCookieStore = {
  getAll: vi.fn(() => []),
  set: vi.fn(),
};
const mockCreateServerClient = vi.fn();
const mockCreateJsClient = vi.fn();

vi.mock("next/headers", () => ({
  cookies: vi.fn(async () => mockCookieStore),
}));

vi.mock("@supabase/ssr", () => ({
  createBrowserClient: vi.fn(),
  createServerClient: (...args: unknown[]) => mockCreateServerClient(...args),
}));

vi.mock("@supabase/supabase-js", () => ({
  createClient: (...args: unknown[]) => mockCreateJsClient(...args),
}));

describe("Task 11.2: Supabase Mappers & Persisted Event Query", () => {
  const originalEnv = { ...process.env };

  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    process.env = { ...originalEnv };
  });

  describe("Pure Database-Row-to-Domain Mappers", () => {
    it("maps valid ProfileTableRow cleanly and preserves default non-persisted ML preferences", () => {
      expect(mapProfileRowToUserPreferences(null)).toEqual({
        preferredGenres: [],
        preferredLanguages: [],
        region: "IN",
        onboardingCompleted: false,
      });

      const row: ProfileTableRow = {
        id: "u-1",
        username: "cinephile",
        preferred_genres: [878, 878, -5, 18],
        preferred_languages: [" EN ", "hi", "all", "HI"],
        region: "us",
        onboarding_completed: true,
        updated_at: "2026-12-12T10:00:00Z",
      };

      expect(mapProfileRowToUserPreferences(row)).toEqual({
        preferredGenres: [878, 18],
        preferredLanguages: ["en", "hi"],
        region: "US",
        onboardingCompleted: true,
      });

      expect(mapProfileRowToRecommendationPreferences(row)).toEqual({
        preferredGenres: [878, 18],
        preferredLanguages: ["en", "hi"],
        region: "US",
        onboardingCompleted: true,
        enableCollaborativePersonalization: true,
        discoveryBlendRatio: 0.35,
      });

      expect(
        mapProfileRowToRecommendationPreferences(row, {
          enableCollaborativePersonalization: false,
          discoveryBlendRatio: 0.5,
        }),
      ).toMatchObject({
        enableCollaborativePersonalization: false,
        discoveryBlendRatio: 0.5,
      });

      // Unknown region falls back safely to "IN"
      expect(
        mapProfileRowToUserPreferences({ ...row, region: "XX" }).region,
      ).toBe("IN");
    });

    it("maps SeenMovieTableRow and WatchlistTableRow safely, rejecting malformed rows without inventing data", () => {
      const validSeen: SeenMovieTableRow = {
        id: "s-1",
        user_id: "u-1",
        tmdb_id: 243416,
        media_type: "movie",
        title: "Acéphale",
        poster_path: null,
        genre_ids: [9648, 18],
        overview: null,
        original_language: null,
        vote_average: null,
        feedback: "like",
        watched_at: "2026-12-12T08:00:00+00:00",
      };

      expect(mapSeenMovieRowToEntry(validSeen)).toEqual({
        tmdbId: 243416,
        mediaType: "movie",
        title: "Acéphale",
        posterPath: null,
        genreIds: [9648, 18],
        overview: "",
        originalLanguage: "",
        voteAverage: 0,
        feedback: "like",
        watchedAt: "2026-12-12T08:00:00.000Z",
      });

      // Malformed rows rejected cleanly
      expect(
        mapSeenMovieRowsToEntries([
          validSeen,
          { ...validSeen, tmdb_id: -1 },
          { ...validSeen, title: "   " },
          { ...validSeen, watched_at: "not-a-date" },
          { ...validSeen, feedback: "invalid" as never },
        ]),
      ).toHaveLength(1);

      const validWatchlist: WatchlistTableRow = {
        id: "w-1",
        user_id: "u-1",
        tmdb_id: 70523,
        media_type: "tv",
        title: "Dark Matter",
        poster_path: "/dm.jpg",
        genre_ids: [10765, 18],
        added_at: "2026-12-11T15:30:00Z",
      };

      expect(mapWatchlistRowToEntry(validWatchlist)).toEqual({
        tmdbId: 70523,
        mediaType: "tv",
        title: "Dark Matter",
        posterPath: "/dm.jpg",
        genreIds: [10765, 18],
        addedAt: "2026-12-11T15:30:00.000Z",
      });

      expect(
        mapWatchlistRowsToEntries([
          validWatchlist,
          { ...validWatchlist, added_at: "" },
        ]),
      ).toHaveLength(1);
    });

    it("maps recommendation_events rows without fabricating metadata when itemLookup lacks entry", () => {
      const seen = mapSeenMovieRowsToEntries([
        {
          id: "s-1",
          user_id: "u-1",
          tmdb_id: 862,
          media_type: "movie",
          title: "Toy Story",
          poster_path: null,
          genre_ids: [16, 35],
          overview: "Woody and Buzz adventure.",
          original_language: "en",
          vote_average: 8.0,
          feedback: "like",
          watched_at: "2026-12-10T10:00:00Z",
        },
      ]);
      const lookup = buildVectorizableItemLookup(seen, []);

      const linkedEvent: RecommendationEventTableRow = {
        id: "e-1",
        user_id: "u-1",
        model_version_id: null,
        tmdb_id: 862,
        media_type: "movie",
        event_type: "like",
        rank_position: 1,
        content_similarity_score: null,
        collaborative_score: null,
        quality_score: null,
        hybrid_score: null,
        match_percentage: null,
        scoring_mode: "hybrid_cf_cb",
        context_filters: {},
        created_at: "2026-12-10T10:00:00Z",
      };
      const unlinkedDismiss: RecommendationEventTableRow = {
        ...linkedEvent,
        id: "e-2",
        tmdb_id: 999,
        media_type: "tv",
        event_type: "dismiss",
        created_at: "2026-12-12T10:00:00Z",
      };

      const mappedLinked = mapRecommendationEventRowToSignal(linkedEvent, lookup);
      expect(mappedLinked?.item).toEqual({
        tmdbId: 862,
        mediaType: "movie",
        title: "Toy Story",
        overview: "Woody and Buzz adventure.",
        genreIds: [16, 35],
        originalLanguage: "en",
      });

      const mappedDismiss = mapRecommendationEventRowToSignal(
        unlinkedDismiss,
        lookup,
      );
      expect(mappedDismiss).toEqual({
        tmdbId: 999,
        mediaType: "tv",
        eventType: "dismiss",
        timestamp: "2026-12-12T10:00:00.000Z",
      });
      expect(mappedDismiss?.item).toBeUndefined();

      expect(
        mapRecommendationEventRowsToSignals(
          [
            linkedEvent,
            unlinkedDismiss,
            { ...unlinkedDismiss, event_type: "bogus" as never },
          ],
          lookup,
        ),
      ).toHaveLength(2);
    });
  });

  describe("Persisted Event Query Helpers (RLS, Ordering, No Service-Role)", () => {
    it("fetches bounded recent recommendation events in deterministic chronological ASC order", async () => {
      // Simulate DB returning N most recent rows in DESC order (newest first)
      const limitFn = vi.fn().mockResolvedValue({
        data: [
          {
            id: "evt-b",
            user_id: "u-1",
            tmdb_id: 20,
            media_type: "movie",
            event_type: "dismiss",
            created_at: "2026-12-12T12:00:00Z",
          },
          {
            id: "evt-a2",
            user_id: "u-1",
            tmdb_id: 10,
            media_type: "movie",
            event_type: "click",
            created_at: "2026-12-12T10:00:00Z",
          },
          {
            id: "evt-a1",
            user_id: "u-1",
            tmdb_id: 10,
            media_type: "movie",
            event_type: "impression",
            created_at: "2026-12-12T10:00:00Z",
          },
        ],
        error: null,
      });
      const orderById = vi.fn(() => ({ limit: limitFn }));
      const orderByCreated = vi.fn(() => ({ order: orderById }));
      const selectFn = vi.fn(() => ({ order: orderByCreated }));
      const fromFn = vi.fn(() => ({ select: selectFn }));

      const events = await fetchRecentRecommendationEvents({ from: fromFn } as never, {
        limit: 1000, // exceeds MAX -> must clamp to 500
      });

      expect(fromFn).toHaveBeenCalledWith("recommendation_events");
      expect(orderByCreated).toHaveBeenCalledWith("created_at", {
        ascending: false,
      });
      expect(orderById).toHaveBeenCalledWith("id", { ascending: false });
      expect(limitFn).toHaveBeenCalledWith(500);
      expect(events.map((e) => e.id)).toEqual(["evt-a1", "evt-a2", "evt-b"]);

      await expect(
        fetchRecentRecommendationEvents({ from: fromFn } as never, { limit: 0 }),
      ).rejects.toThrow("expected a positive integer");
    });

    it("handles empty results and query errors cleanly without using service-role", async () => {
      const emptyLimit = vi.fn().mockResolvedValue({ data: [], error: null });
      const emptyOrder2 = vi.fn(() => ({ limit: emptyLimit }));
      const emptyOrder1 = vi.fn(() => ({ order: emptyOrder2 }));
      const emptySelect = vi.fn(() => ({ order: emptyOrder1 }));
      const emptyFrom = vi.fn(() => ({ select: emptySelect }));

      expect(
        await fetchRecentRecommendationEvents({ from: emptyFrom } as never),
      ).toEqual([]);

      const errLimit = vi
        .fn()
        .mockResolvedValue({ data: null, error: { message: "RLS denied" } });
      const errFrom = vi.fn(() => ({
        select: () => ({ order: () => ({ order: () => ({ limit: errLimit }) }) }),
      }));

      await expect(
        fetchRecentRecommendationEvents({ from: errFrom } as never),
      ).rejects.toThrow("Failed to load recent recommendation events: RLS denied");
    });

    it("uses cookie-aware RLS client in getAuthenticatedRecentRecommendationEvents and skips DB when unauthenticated", async () => {
      process.env.NEXT_PUBLIC_SUPABASE_URL = "https://demo.supabase.co";
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY = "anon-key";
      delete process.env.SUPABASE_SERVICE_ROLE_KEY;

      const fromFn = vi.fn();
      mockCreateServerClient.mockReturnValue({
        auth: {
          getUser: vi.fn().mockResolvedValue({ data: { user: null }, error: null }),
        },
        from: fromFn,
      });

      const unauthResult = await getAuthenticatedRecentRecommendationEvents();
      expect(unauthResult).toEqual([]);
      expect(fromFn).not.toHaveBeenCalled();
      expect(mockCreateJsClient).not.toHaveBeenCalled();

      // Authenticated session queries recommendation_events via RLS-scoped anon client
      const authedLimit = vi.fn().mockResolvedValue({
        data: [
          {
            id: "evt-1",
            user_id: "auth-u1",
            tmdb_id: 27205,
            media_type: "movie",
            event_type: "dismiss",
            created_at: "2026-12-12T14:00:00Z",
          },
        ],
        error: null,
      });
      const authedFrom = vi.fn(() => ({
        select: () => ({
          order: () => ({ order: () => ({ limit: authedLimit }) }),
        }),
      }));
      mockCreateServerClient.mockReturnValue({
        auth: {
          getUser: vi.fn().mockResolvedValue({
            data: { user: { id: "auth-u1" } },
            error: null,
          }),
        },
        from: authedFrom,
      });

      const authedResult = await getAuthenticatedRecentRecommendationEvents(50);
      expect(authedFrom).toHaveBeenCalledWith("recommendation_events");
      expect(authedLimit).toHaveBeenCalledWith(50);
      expect(authedResult).toHaveLength(1);
      expect(mockCreateJsClient).not.toHaveBeenCalled();
    });
  });
});
