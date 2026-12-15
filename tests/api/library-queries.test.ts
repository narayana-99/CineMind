import { describe, expect, it, vi } from "vitest";
import {
  DEFAULT_SEEN_HISTORY_HYDRATION_LIMIT,
  DEFAULT_WATCHLIST_HYDRATION_LIMIT,
  fetchSeenMovies,
  fetchSeenMoviesPaginated,
  fetchWatchlist,
  fetchWatchlistPaginated,
  InvalidModelVersionReferenceError,
  MAX_SEEN_HISTORY_HYDRATION_LIMIT,
  MAX_WATCHLIST_HYDRATION_LIMIT,
  recordRecommendationEvents,
  removeSeenMovie,
  removeWatchlistItem,
} from "@/lib/supabase/queries";

describe("Task 11.5A: Paginated Library Queries & Scoped Deletes", () => {
  it("fetches paginated seen_movies with deterministic ordering and exact total count", async () => {
    const range = vi.fn().mockResolvedValue({
      data: [
        {
          id: "s-2",
          user_id: "u-1",
          tmdb_id: 27205,
          media_type: "movie",
          title: "Inception",
          poster_path: null,
          genre_ids: [28, 878],
          overview: "Dream heist.",
          original_language: "en",
          vote_average: 8.8,
          feedback: "like",
          watched_at: "2026-12-12T10:00:00Z",
        },
      ],
      error: null,
      count: 25,
    });
    const orderId = vi.fn(() => ({ range }));
    const orderWatched = vi.fn(() => ({ order: orderId }));
    const eqUser = vi.fn(() => ({ order: orderWatched }));
    const select = vi.fn(() => ({ eq: eqUser }));
    const from = vi.fn(() => ({ select }));

    const result = await fetchSeenMoviesPaginated({ from } as never, "u-1", {
      page: 2,
      pageSize: 10,
    });

    expect(from).toHaveBeenCalledWith("seen_movies");
    expect(select).toHaveBeenCalledWith("*", { count: "exact" });
    expect(eqUser).toHaveBeenCalledWith("user_id", "u-1");
    expect(orderWatched).toHaveBeenCalledWith("watched_at", {
      ascending: false,
    });
    expect(orderId).toHaveBeenCalledWith("id", { ascending: false });
    expect(range).toHaveBeenCalledWith(10, 19);
    expect(result.totalItems).toBe(25);
    expect(result.rows).toHaveLength(1);

    await expect(
      fetchSeenMoviesPaginated({ from } as never, "u-1", { page: 0 }),
    ).rejects.toThrow("Invalid page");
    await expect(
      fetchSeenMoviesPaginated({ from } as never, "u-1", { pageSize: 51 }),
    ).rejects.toThrow("Invalid pageSize");
  });

  it("fetches paginated watchlist and rejects query failures cleanly", async () => {
    const range = vi.fn().mockResolvedValue({
      data: [],
      error: null,
      count: 0,
    });
    const orderId = vi.fn(() => ({ range }));
    const orderAdded = vi.fn(() => ({ order: orderId }));
    const eqUser = vi.fn(() => ({ order: orderAdded }));
    const select = vi.fn(() => ({ eq: eqUser }));
    const from = vi.fn(() => ({ select }));

    const empty = await fetchWatchlistPaginated({ from } as never, "u-1", {
      page: 1,
      pageSize: 15,
    });
    expect(from).toHaveBeenCalledWith("watchlist");
    expect(range).toHaveBeenCalledWith(0, 14);
    expect(empty).toEqual({ rows: [], totalItems: 0 });

    range.mockResolvedValueOnce({
      data: null,
      error: { message: "permission denied" },
      count: null,
    });
    await expect(
      fetchWatchlistPaginated({ from } as never, "u-1"),
    ).rejects.toThrow("Failed to load watchlist: permission denied");
  });

  it("scopes seen_movies and watchlist deletes strictly by user_id, tmdb_id, and media_type", async () => {
    const eqMedia = vi.fn().mockResolvedValue({ error: null, count: 1 });
    const eqTmdb = vi.fn(() => ({ eq: eqMedia }));
    const eqUser = vi.fn(() => ({ eq: eqTmdb }));
    const del = vi.fn(() => ({ eq: eqUser }));
    const from = vi.fn(() => ({ delete: del }));

    const seenDeleted = await removeSeenMovie(
      { from } as never,
      "u-owner",
      27205,
      "movie",
    );
    expect(seenDeleted).toBe(true);
    expect(from).toHaveBeenCalledWith("seen_movies");
    expect(del).toHaveBeenCalledWith({ count: "exact" });
    expect(eqUser).toHaveBeenCalledWith("user_id", "u-owner");
    expect(eqTmdb).toHaveBeenCalledWith("tmdb_id", 27205);
    expect(eqMedia).toHaveBeenCalledWith("media_type", "movie");

    eqMedia.mockResolvedValueOnce({ error: null, count: 0 });
    const watchDeleted = await removeWatchlistItem(
      { from } as never,
      "u-owner",
      70523,
      "tv",
    );
    expect(watchDeleted).toBe(false);
    expect(from).toHaveBeenCalledWith("watchlist");
  });

  it("bounds fetchSeenMovies and fetchWatchlist deterministically with configurable caps", async () => {
    const limitMock = vi.fn().mockResolvedValue({ data: [], error: null });
    const orderId = vi.fn(() => ({ limit: limitMock }));
    const orderTs = vi.fn(() => ({ order: orderId }));
    const eqUser = vi.fn(() => ({ order: orderTs }));
    const select = vi.fn(() => ({ eq: eqUser }));
    const from = vi.fn(() => ({ select }));

    await fetchSeenMovies({ from } as never, "u-large");
    expect(from).toHaveBeenCalledWith("seen_movies");
    expect(orderTs).toHaveBeenCalledWith("watched_at", { ascending: false });
    expect(orderId).toHaveBeenCalledWith("id", { ascending: false });
    expect(limitMock).toHaveBeenCalledWith(DEFAULT_SEEN_HISTORY_HYDRATION_LIMIT);

    await fetchSeenMovies({ from } as never, "u-large", { limit: 5_000 });
    expect(limitMock).toHaveBeenLastCalledWith(MAX_SEEN_HISTORY_HYDRATION_LIMIT);

    await fetchWatchlist({ from } as never, "u-large");
    expect(from).toHaveBeenCalledWith("watchlist");
    expect(orderTs).toHaveBeenLastCalledWith("added_at", { ascending: false });
    expect(orderId).toHaveBeenLastCalledWith("id", { ascending: false });
    expect(limitMock).toHaveBeenLastCalledWith(
      DEFAULT_WATCHLIST_HYDRATION_LIMIT,
    );

    await fetchWatchlist({ from } as never, "u-large", { limit: 9_999 });
    expect(limitMock).toHaveBeenLastCalledWith(MAX_WATCHLIST_HYDRATION_LIMIT);

    await expect(
      fetchSeenMovies({ from } as never, "u-large", { limit: 0 }),
    ).rejects.toThrow("Invalid seen movies limit");
    await expect(
      fetchWatchlist({ from } as never, "u-large", { limit: -5 }),
    ).rejects.toThrow("Invalid watchlist limit");
  });

  it("maps model_version_id foreign-key violations to InvalidModelVersionReferenceError without leaking DB details", async () => {
    const select = vi.fn().mockResolvedValueOnce({
      data: null,
      error: {
        code: "23503",
        message:
          'insert or update on table "recommendation_events" violates foreign key constraint "recommendation_events_model_version_id_fkey"',
        details:
          'Key (model_version_id)=(00000000-0000-4000-8000-000000000001) is not present in table "model_versions".',
      },
    });
    const insert = vi.fn(() => ({ select }));
    const from = vi.fn(() => ({ insert }));

    const baseRow = {
      user_id: "u-1",
      model_version_id: "00000000-0000-4000-8000-000000000001",
      tmdb_id: 862,
      media_type: "movie" as const,
      event_type: "click" as const,
    };

    let caughtFk: unknown;
    try {
      await recordRecommendationEvents({ from } as never, [baseRow]);
    } catch (err) {
      caughtFk = err;
    }

    expect(caughtFk).toBeInstanceOf(InvalidModelVersionReferenceError);
    expect((caughtFk as Error).message).not.toContain("model_versions");
    expect((caughtFk as Error).message).not.toContain(
      "recommendation_events_model_version_id_fkey",
    );

    select.mockResolvedValueOnce({
      data: null,
      error: {
        code: "42501",
        message: "permission denied for relation recommendation_events",
      },
    });
    await expect(
      recordRecommendationEvents({ from } as never, [baseRow]),
    ).rejects.toThrow("Failed to record recommendation events");
  });
});
