import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import MyLibraryLoading from "@/app/library/loading";
import MyLibraryPage, { metadata } from "@/app/library/page";
import { AuthProvider } from "@/components/auth/AuthProvider";
import { AuthSessionBar } from "@/components/auth/AuthSessionBar";
import { MyLibraryClient } from "@/components/library/MyLibraryClient";
import {
  GUEST_LIBRARY_STORAGE_KEY,
  readGuestLibrarySnapshot,
  writeGuestLibraryData,
} from "@/lib/guest/library-storage";
import type { CineMindBrowserClient } from "@/lib/supabase/client";
import type { EnvStatus, SeenMediaEntry, WatchlistEntry } from "@/types/media";

const { mockGetEnvStatus, mockGetMovieGenres, mockGetTvGenres } = vi.hoisted(
  () => ({
    mockGetEnvStatus: vi.fn(),
    mockGetMovieGenres: vi.fn(),
    mockGetTvGenres: vi.fn(),
  }),
);

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: vi.fn(),
    refresh: vi.fn(),
  }),
}));

vi.mock("@/lib/env.server", () => ({
  getEnvStatus: mockGetEnvStatus,
}));

vi.mock("@/lib/tmdb/genres", () => ({
  getMovieGenres: mockGetMovieGenres,
  getTvGenres: mockGetTvGenres,
}));

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

interface MockAuthController {
  readonly client: CineMindBrowserClient;
  readonly emitAuthChange: (
    event: "SIGNED_IN" | "SIGNED_OUT",
    nextUser: { readonly id: string; readonly email?: string | null } | null,
  ) => Promise<void>;
}

function createMockSupabaseController(
  initialUser: { readonly id: string; readonly email?: string | null } | null,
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

function makeWatchlist(
  tmdbId: number,
  mediaType: "movie" | "tv",
  overrides: Partial<WatchlistEntry> = {},
): WatchlistEntry {
  return {
    tmdbId,
    mediaType,
    title: `${mediaType === "tv" ? "Series" : "Movie"} ${tmdbId}`,
    posterPath: `/wl-${tmdbId}.jpg`,
    genreIds: [878],
    addedAt: "2026-07-01T10:00:00.000Z",
    ...overrides,
  };
}

function makeSeen(
  tmdbId: number,
  mediaType: "movie" | "tv",
  overrides: Partial<SeenMediaEntry> = {},
): SeenMediaEntry {
  return {
    tmdbId,
    mediaType,
    title: `${mediaType === "tv" ? "Watched Series" : "Watched Movie"} ${tmdbId}`,
    posterPath: `/seen-${tmdbId}.jpg`,
    genreIds: [18],
    overview: "Watched summary.",
    originalLanguage: "en",
    voteAverage: 8.2,
    feedback: "neutral",
    watchedAt: "2026-07-02T10:00:00.000Z",
    ...overrides,
  };
}

const UNCONFIGURED_TMDB_ENV: EnvStatus = {
  tmdbConfigured: false,
  supabaseConfigured: true,
  mlArtifactsConfigured: true,
  missingKeys: ["TMDB_READ_ACCESS_TOKEN"],
};

describe("Task 11.11.10 Dedicated My Library Page (/library)", () => {
  let mockFetch: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    mockGetEnvStatus.mockReturnValue(UNCONFIGURED_TMDB_ENV);
    mockFetch = vi.fn(async (input) => {
      throw new Error(`Unexpected fetch: ${String(input)}`);
    });
    vi.stubGlobal("fetch", mockFetch);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders /library Server Component route, metadata, loading skeleton, and AuthSessionBar navigation link", async () => {
    expect(metadata.title).toBe("My Library — CineMind");

    mockGetEnvStatus.mockReturnValueOnce({
      tmdbConfigured: true,
      supabaseConfigured: true,
      mlArtifactsConfigured: true,
      missingKeys: [],
    });
    mockGetMovieGenres.mockResolvedValueOnce([
      {
        id: 878,
        name: "Science Fiction",
        sourceType: "movie",
        canonicalGroup: "sci_fi_fantasy",
        movieIds: [878],
        tvIds: [10765],
      },
    ]);
    mockGetTvGenres.mockResolvedValueOnce([]);

    const element = await MyLibraryPage();
    render(
      <AuthProvider supabaseClient={createMockSupabaseController(null).client}>
        <AuthSessionBar />
        {element}
      </AuthProvider>,
    );

    expect(
      screen.getByRole("link", { name: "My Library" }),
    ).toHaveAttribute("href", "/library");
    await waitFor(() => {
      expect(
        screen.getByRole("heading", { level: 1, name: "My Library" }),
      ).toBeInTheDocument();
    });

    const { unmount } = render(<MyLibraryLoading />);
    expect(
      screen.getByLabelText("Loading your library"),
    ).toBeInTheDocument();
    unmount();
  });

  it("loads guest library from localStorage, supports independent search, Movie/TV filtering, sorting, removal, and neutral seen actions without losing prefs", async () => {
    writeGuestLibraryData({
      watchlist: [
        makeWatchlist(157336, "movie", {
          title: "Interstellar",
          addedAt: "2026-07-01T10:00:00.000Z",
        }),
        makeWatchlist(1396, "tv", {
          title: "Dark",
          addedAt: "2026-07-05T10:00:00.000Z",
        }),
      ],
      seen: [
        makeSeen(27205, "movie", {
          title: "Inception",
          feedback: "like",
          voteAverage: 8.8,
          watchedAt: "2026-06-20T10:00:00.000Z",
        }),
        makeSeen(60059, "tv", {
          title: "Better Call Saul",
          feedback: "neutral",
          voteAverage: 8.9,
          watchedAt: "2026-07-04T10:00:00.000Z",
        }),
      ],
      prefs: {
        preferredGenres: [878],
        preferredLanguages: ["te", "en"],
        region: "IN",
        onboardingCompleted: true,
      },
    });

    render(
      <AuthProvider supabaseClient={createMockSupabaseController(null).client}>
        <MyLibraryClient
          initialGenreLookup={[
            [878, "Science Fiction"],
            [18, "Drama"],
          ]}
        />
      </AuthProvider>,
    );

    await waitFor(() => {
      expect(
        screen.getByText("Guest Library (Local Storage)"),
      ).toBeInTheDocument();
    });

    const watchlistSection = screen.getByRole("region", { name: "Watchlist" });
    const seenSection = screen.getByRole("region", { name: "Seen History" });

    // Links to existing detail pages
    expect(
      within(watchlistSection).getByRole("link", {
        name: "View details for Interstellar (Movie)",
      }),
    ).toHaveAttribute("href", "/movie/157336");
    expect(
      within(watchlistSection).getByRole("link", {
        name: "View details for Dark (TV Series)",
      }),
    ).toHaveAttribute("href", "/tv/1396");
    expect(
      within(seenSection).getByRole("link", {
        name: "View details for Better Call Saul (TV Series)",
      }),
    ).toHaveAttribute("href", "/tv/60059");

    // Default sort is recent (Dark added July 5 precedes Interstellar added July 1)
    const initialWatchlistHeadings = within(watchlistSection).getAllByRole(
      "heading",
      { level: 3 },
    );
    expect(initialWatchlistHeadings.map((el) => el.textContent)).toEqual([
      "Dark",
      "Interstellar",
    ]);

    // Watchlist sorting: Title (Z-A) -> Interstellar before Dark
    fireEvent.change(screen.getByLabelText("Sort watchlist"), {
      target: { value: "title_desc" },
    });
    expect(
      within(watchlistSection)
        .getAllByRole("heading", { level: 3 })
        .map((el) => el.textContent),
    ).toEqual(["Interstellar", "Dark"]);

    // Independent filter: Movies in Watchlist leaves Seen History intact
    fireEvent.click(
      within(
        screen.getByRole("group", { name: "Filter watchlist media type" }),
      ).getByRole("button", { name: "Movies" }),
    );
    expect(
      within(watchlistSection).queryByText("Dark"),
    ).not.toBeInTheDocument();
    expect(within(seenSection).getByText("Better Call Saul")).toBeInTheDocument();

    // Independent TV filter + search in Seen History
    fireEvent.click(
      within(
        screen.getByRole("group", { name: "Filter seen history media type" }),
      ).getByRole("button", { name: "TV Series" }),
    );
    expect(within(seenSection).queryByText("Inception")).not.toBeInTheDocument();
    expect(within(seenSection).getByText("Better Call Saul")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Search seen history by title"), {
      target: { value: "saul" },
    });
    await waitFor(() => {
      expect(within(seenSection).getByText("Showing 1 of 2")).toBeInTheDocument();
    });

    // Clear seen filters & mark Interstellar as Seen from Watchlist (must default to Neutral, NOT Like!)
    fireEvent.change(screen.getByLabelText("Search seen history by title"), {
      target: { value: "" },
    });
    fireEvent.click(
      within(
        screen.getByRole("group", { name: "Filter seen history media type" }),
      ).getByRole("button", { name: "All" }),
    );

    fireEvent.click(
      within(watchlistSection).getByRole("button", { name: "Mark as Seen" }),
    );
    await waitFor(() => {
      expect(within(seenSection).getByText("Interstellar")).toBeInTheDocument();
    });
    expect(
      within(
        screen.getByRole("group", { name: "Feedback for Interstellar" }),
      ).getByRole("button", { name: "Neutral" }),
    ).toHaveAttribute("aria-pressed", "true");

    // Update supported feedback for Better Call Saul -> Disliked
    fireEvent.click(
      within(
        screen.getByRole("group", { name: "Feedback for Better Call Saul" }),
      ).getByRole("button", { name: "Disliked" }),
    );
    await waitFor(() => {
      expect(
        readGuestLibrarySnapshot().envelope.data.seen.find(
          (entry) => entry.tmdbId === 60059,
        )?.feedback,
      ).toBe("dislike");
    });

    // Remove Interstellar from Watchlist & verify guest prefs untouched
    fireEvent.click(
      within(watchlistSection).getByRole("button", { name: "Remove" }),
    );
    await waitFor(() => {
      expect(within(watchlistSection).getByText(/Showing 0 of 1/i)).toBeInTheDocument();
    });
    expect(readGuestLibrarySnapshot().envelope.data.prefs).toEqual({
      preferredGenres: [878],
      preferredLanguages: ["te", "en"],
      region: "IN",
      onboardingCompleted: true,
    });
  });

  it("displays empty Watchlist and empty Seen History states with links back to discovery and recovers cleanly from corrupted storage", async () => {
    window.localStorage.setItem(GUEST_LIBRARY_STORAGE_KEY, "{broken-json");

    render(
      <AuthProvider supabaseClient={createMockSupabaseController(null).client}>
        <MyLibraryClient />
      </AuthProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText("Your watchlist is empty.")).toBeInTheDocument();
    });
    expect(screen.getByText("No titles marked as seen yet.")).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: "Explore Discovery" }),
    ).toHaveAttribute("href", "/");
    expect(
      screen.getByRole("link", { name: "Discover Titles" }),
    ).toHaveAttribute("href", "/");

    // Tab switching hides inactive section cleanly
    fireEvent.click(screen.getByRole("tab", { name: "Watchlist (0)" }));
    expect(
      screen.queryByRole("region", { name: "Seen History" }),
    ).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: "Seen History (0)" }));
    expect(
      screen.queryByRole("region", { name: "Watchlist" }),
    ).not.toBeInTheDocument();
    expect(screen.getByText("No titles marked as seen yet.")).toBeInTheDocument();
  });

  it("supports authenticated loading, feedback/delete API mutations, error retry, guest-to-cloud sync recovery, and account switching isolation", async () => {
    writeGuestLibraryData({
      watchlist: [makeWatchlist(999, "movie", { title: "Guest Saved Film" })],
      seen: [],
      prefs: {
        preferredGenres: [],
        preferredLanguages: [],
        region: "IN",
        onboardingCompleted: false,
      },
    });

    const authController = createMockSupabaseController({
      id: "user-a",
      email: "usera@example.com",
    });

    let failSyncOnce = true;
    let failInitialWatchlist = true;
    let currentUserKey = "user-a";
    let userAWatchlist = [
      makeWatchlist(101, "movie", { title: "User A Watchlist Film" }),
    ];
    let userASeen = [
      makeSeen(202, "tv", {
        title: "User A Watched Show",
        feedback: "neutral",
      }),
    ];
    const userBWatchlist = [
      makeWatchlist(303, "movie", { title: "User B Exclusive Movie" }),
    ];
    const userBSeen: SeenMediaEntry[] = [];
    const seenPayloads: unknown[] = [];

    mockFetch.mockImplementation(async (input, init) => {
      const url = String(input);
      const method = init?.method ?? "GET";

      if (method === "POST" && url === "/api/library/sync") {
        if (failSyncOnce) {
          return jsonResponse(
            {
              error: {
                code: "SYNC_ERROR",
                message: "Sync gateway temporarily unreachable.",
              },
            },
            503,
          );
        }
        const body = JSON.parse(String(init?.body));
        for (const item of body.watchlist ?? []) {
          userAWatchlist = [...userAWatchlist, item];
        }
        return jsonResponse({
          batchId: body.batchId ?? "sync-1",
          overallStatus: "synced",
          profile: {
            status: "skipped",
            attempted: false,
            updated: false,
          },
          seen: {
            status: "skipped",
            submittedCount: 0,
            insertedCount: 0,
            updatedCount: 0,
            preservedCloudCount: 0,
            failedEntries: [],
          },
          watchlist: {
            status: "synced",
            submittedCount: body.watchlist?.length ?? 0,
            insertedCount: body.watchlist?.length ?? 0,
            updatedCount: 0,
            preservedCloudCount: 0,
            failedEntries: [],
          },
        });
      }

      if (method === "GET" && url.startsWith("/api/library/watchlist")) {
        if (failInitialWatchlist) {
          failInitialWatchlist = false;
          return jsonResponse(
            { error: { code: "DB_ERROR", message: "Watchlist fetch failed." } },
            500,
          );
        }
        const list = currentUserKey === "user-a" ? userAWatchlist : userBWatchlist;
        return jsonResponse({
          items: list,
          pagination: {
            page: 1,
            pageSize: 50,
            totalItems: list.length,
            totalPages: list.length > 0 ? 1 : 0,
          },
        });
      }

      if (method === "GET" && url.startsWith("/api/library/seen")) {
        const list = currentUserKey === "user-a" ? userASeen : userBSeen;
        return jsonResponse({
          items: list,
          pagination: {
            page: 1,
            pageSize: 50,
            totalItems: list.length,
            totalPages: list.length > 0 ? 1 : 0,
          },
        });
      }

      if (method === "POST" && url === "/api/library/seen") {
        const body = JSON.parse(String(init?.body));
        seenPayloads.push(body);
        const updated = makeSeen(body.tmdbId, body.mediaType, {
          title: body.title,
          feedback: body.feedback,
          watchedAt: body.watchedAt,
        });
        userASeen = [updated];
        return jsonResponse({ item: updated });
      }

      if (method === "DELETE" && url.startsWith("/api/library/seen")) {
        userASeen = [];
        return jsonResponse({ deleted: true, tmdbId: 202, mediaType: "tv" });
      }

      if (method === "DELETE" && url.startsWith("/api/library/watchlist")) {
        const parsed = new URL(url, "http://localhost");
        const delId = Number(parsed.searchParams.get("tmdbId"));
        userAWatchlist = userAWatchlist.filter((item) => item.tmdbId !== delId);
        return jsonResponse({
          deleted: true,
          tmdbId: delId,
          mediaType: parsed.searchParams.get("mediaType") ?? "movie",
        });
      }

      if (method === "POST" && url === "/api/events") {
        return jsonResponse({
          acceptedCount: 1,
          atomicBatch: true,
          idempotencyGuarantee: "at_least_once_append_only",
          events: [],
        });
      }

      throw new Error(`Unexpected fetch: ${method} ${url}`);
    });

    render(
      <AuthProvider supabaseClient={authController.client}>
        <MyLibraryClient />
      </AuthProvider>,
    );

    // Loading state renders initially before auth settles
    expect(screen.getByLabelText("Loading your library")).toBeInTheDocument();

    // First sync & initial watchlist fetch fail -> error alert shown, guest data NOT cleared!
    await waitFor(() => {
      expect(screen.getByRole("alert")).toBeInTheDocument();
    });
    expect(readGuestLibrarySnapshot().exists).toBe(true);
    expect(screen.getByRole("button", { name: "Retry Sync" })).toBeInTheDocument();

    // Retry Sync succeeds -> guest item synced to User A cloud & guest localStorage verified+cleared
    failSyncOnce = false;
    fireEvent.click(screen.getByRole("button", { name: "Retry Sync" }));

    await waitFor(() => {
      expect(screen.getByText("User A Watchlist Film")).toBeInTheDocument();
      expect(screen.getByText("Guest Saved Film")).toBeInTheDocument();
      expect(screen.getByText("User A Watched Show")).toBeInTheDocument();
    });
    expect(readGuestLibrarySnapshot().exists).toBe(false);

    // Update feedback -> calls POST /api/library/seen with explicit feedback "like"
    fireEvent.click(
      within(
        screen.getByRole("group", { name: "Feedback for User A Watched Show" }),
      ).getByRole("button", { name: "Liked" }),
    );
    await waitFor(() => {
      expect(seenPayloads).toContainEqual(
        expect.objectContaining({
          tmdbId: 202,
          mediaType: "tv",
          feedback: "like",
        }),
      );
    });

    // Remove from Seen
    fireEvent.click(screen.getByRole("button", { name: "Remove from Seen" }));
    await waitFor(() => {
      expect(screen.getByText("No titles marked as seen yet.")).toBeInTheDocument();
    });

    // Account switching (User A -> User B): User A's items vanish immediately, only User B's items load
    currentUserKey = "user-b";
    await authController.emitAuthChange("SIGNED_IN", {
      id: "user-b",
      email: "userb@example.com",
    });

    await waitFor(() => {
      expect(screen.getByText("User B Exclusive Movie")).toBeInTheDocument();
    });
    expect(
      screen.queryByText("User A Watchlist Film"),
    ).not.toBeInTheDocument();
    expect(screen.queryByText("Guest Saved Film")).not.toBeInTheDocument();
  });
});
