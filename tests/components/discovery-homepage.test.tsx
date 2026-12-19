import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { StrictMode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import HomePage from "@/app/page";
import { AuthProvider } from "@/components/auth/AuthProvider";
import {
  DiscoveryHomeClient,
  type DiscoveryInitialCatalog,
} from "@/components/discovery/DiscoveryHomeClient";
import { GUEST_LIBRARY_STORAGE_KEY } from "@/lib/guest/library-storage";
import type { CineMindBrowserClient } from "@/lib/supabase/client";
import type { EnvStatus, GenreOption, MediaItem } from "@/types/media";

const mockRouterRefresh = vi.fn();

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: vi.fn(),
    refresh: mockRouterRefresh,
  }),
}));

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeMedia(
  tmdbId: number,
  mediaType: "movie" | "tv",
  overrides: Partial<MediaItem> = {},
): MediaItem {
  return {
    tmdbId,
    mediaType,
    title: `${mediaType === "tv" ? "Series" : "Movie"} ${tmdbId}`,
    originalTitle: `${mediaType === "tv" ? "Series" : "Movie"} ${tmdbId}`,
    overview: "Compelling discovery overview.",
    posterPath: `/poster-${tmdbId}.jpg`,
    backdropPath: `/backdrop-${tmdbId}.jpg`,
    releaseDate: "2024-03-10",
    releaseYear: 2024,
    genreIds: [878, 18],
    originalLanguage: "en",
    voteAverage: 8.3,
    voteCount: 4200,
    popularity: 120,
    ...overrides,
  };
}

const SAMPLE_MOVIE_GENRES: readonly GenreOption[] = [
  {
    id: 28,
    name: "Action",
    sourceType: "movie",
    canonicalGroup: "action_adventure",
    movieIds: [28],
    tvIds: [10759],
  },
  {
    id: 878,
    name: "Science Fiction",
    sourceType: "movie",
    canonicalGroup: "sci_fi_fantasy",
    movieIds: [878],
    tvIds: [10765],
  },
];

const SAMPLE_TV_GENRES: readonly GenreOption[] = [
  {
    id: 10765,
    name: "Sci-Fi & Fantasy",
    sourceType: "tv",
    canonicalGroup: "sci_fi_fantasy",
    movieIds: [878, 14],
    tvIds: [10765],
  },
];

const SAMPLE_UNIFIED_GENRES: readonly GenreOption[] = [
  SAMPLE_MOVIE_GENRES[0]!,
  SAMPLE_MOVIE_GENRES[1]!,
  SAMPLE_TV_GENRES[0]!,
];

function makeInitialCatalog(
  overrides: Partial<DiscoveryInitialCatalog> = {},
): DiscoveryInitialCatalog {
  return {
    trending: {
      items: [
        makeMedia(550, "movie", { title: "Hero Movie 550" }),
        makeMedia(550, "tv", { title: "Trending Series 550" }),
      ],
      error: null,
    },
    popularMovies: {
      items: [makeMedia(101, "movie", { title: "Popular Film" })],
      error: null,
    },
    popularTv: {
      items: [makeMedia(202, "tv", { title: "Popular Show" })],
      error: null,
    },
    topRatedMovies: {
      items: [makeMedia(303, "movie", { title: "Top Rated Film" })],
      error: null,
    },
    topRatedTv: {
      items: [makeMedia(404, "tv", { title: "Top Rated Show" })],
      error: null,
    },
    movieGenres: SAMPLE_MOVIE_GENRES,
    tvGenres: SAMPLE_TV_GENRES,
    unifiedGenres: SAMPLE_UNIFIED_GENRES,
    genresError: null,
    ...overrides,
  };
}

function createMockSupabase(
  user: { id: string; email?: string | null } | null,
): CineMindBrowserClient {
  return {
    auth: {
      getUser: vi.fn(async () => ({
        data: { user },
        error: null,
      })),
      onAuthStateChange: vi.fn(() => ({
        data: {
          subscription: {
            unsubscribe: vi.fn(),
          },
        },
      })),
      signOut: vi.fn(async () => ({ error: null })),
    },
  } as unknown as CineMindBrowserClient;
}

const CONFIGURED_ENV: EnvStatus = {
  tmdbConfigured: true,
  supabaseConfigured: true,
  mlArtifactsConfigured: true,
  missingKeys: [],
};

function makeRecommendationPayload(
  overrides: Record<string, unknown> = {},
) {
  return {
    spotlight: null,
    recommendations: [
      {
        ...makeMedia(157336, "movie", { title: "Interstellar" }),
        scores: {
          contentSimilarityScore: 0.85,
          collaborativeScore: 0.72,
          qualityScore: 0.84,
          popularityScore: 0.81,
          hybridScore: 0.82,
          scoringMode: "hybrid_cf_cb",
          matchPercentage: 91,
        },
        explanation: {
          summary: "Matches your Science Fiction interest.",
          breakdown: {
            topGenreIds: [878],
            topGenreNames: ["Science Fiction"],
            topSemanticTerms: ["space"],
            topSeenMatchTitle: null,
            topSeenContribution: 0,
            collaborativeContribution: 0.25,
            primaryDriver: "collaborative_bpr",
          },
        },
      },
    ],
    pagination: { page: 1, pageSize: 12, totalItems: 1, totalPages: 1 },
    totalCandidatesEvaluated: 20,
    excludedSeenCount: 0,
    isColdStart: false,
    coldStartScenario: "established_preferences",
    collaborativeActive: true,
    usedTextVocabulary: true,
    modelVersionTag: "bpr-ml25m-v1.1.0",
    modelTrained: true,
    artifactStatus: "loaded",
    viewerMode: "authenticated",
    ...overrides,
  };
}

describe("Task 11.11.7 Discovery Homepage UI & Integration", () => {
  const originalEnv = { ...process.env };
  const originalFetch = global.fetch;
  const mockFetch = vi.fn<typeof fetch>();

  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    global.fetch = mockFetch;
    window.HTMLElement.prototype.scrollIntoView = vi.fn();
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    global.fetch = originalFetch;
    window.localStorage.clear();
  });

  it("renders SSR HomePage safely when TMDB credentials are missing", async () => {
    delete process.env.TMDB_READ_ACCESS_TOKEN;
    delete process.env.NEXT_PUBLIC_SUPABASE_URL;
    delete process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;

    const ui = await HomePage();
    render(<AuthProvider supabaseClient={null}>{ui}</AuthProvider>);

    await waitFor(() => {
      expect(
        screen.getByRole("heading", { name: "CineMind Discovery" }),
      ).toBeInTheDocument();
    });
    expect(screen.getByText("TMDB Catalog Not Configured")).toBeInTheDocument();
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it("renders hero (handling missing metadata), balanced movie/TV trending without ID collision, popular/top-rated rows, and guest watchlist persistence", async () => {
    mockFetch.mockImplementation(async (input) => {
      const url = String(input);
      if (url === "/api/recommendations") {
        return jsonResponse(
          makeRecommendationPayload({
            isColdStart: true,
            collaborativeActive: false,
            viewerMode: "guest",
            recommendations: [
              {
                ...makeMedia(910, "movie", {
                  title: "Guest Pick",
                  posterPath: null,
                  voteAverage: 0,
                  releaseYear: null,
                }),
                scores: {
                  contentSimilarityScore: 0,
                  collaborativeScore: null,
                  qualityScore: 0.7,
                  popularityScore: 0.6,
                  hybridScore: 0.65,
                  scoringMode: "cold_start_bayesian",
                  matchPercentage: 0,
                },
                explanation: {
                  summary: "Highly rated global discovery title.",
                  breakdown: {
                    topGenreIds: [18],
                    topGenreNames: ["Drama"],
                    topSemanticTerms: [],
                    topSeenMatchTitle: null,
                    topSeenContribution: 0,
                    collaborativeContribution: null,
                    primaryDriver: "cold_start_quality",
                  },
                },
              },
            ],
          }),
        );
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const missingMetaCatalog = makeInitialCatalog({
      trending: {
        items: [
          makeMedia(550, "movie", {
            title: "Hero Zero Image",
            backdropPath: null,
            posterPath: null,
            overview: "",
            voteAverage: 0,
            releaseYear: null,
          }),
          makeMedia(550, "tv", {
            title: "TV Show 550",
            backdropPath: null,
          }),
        ],
        error: null,
      },
    });

    render(
      <AuthProvider supabaseClient={createMockSupabase(null)}>
        <DiscoveryHomeClient
          envStatus={CONFIGURED_ENV}
          initialCatalog={missingMetaCatalog}
        />
      </AuthProvider>,
    );

    // Hero handles missing backdrop, missing overview, and NR rating safely
    expect(
      screen.getByRole("heading", { level: 1, name: "Hero Zero Image" }),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Explore cast, synopsis, trailers/i),
    ).toBeInTheDocument();

    // Navigation includes visible My Library link alongside Taste Preferences
    expect(
      screen.getByRole("link", { name: "My Library" }),
    ).toHaveAttribute("href", "/library");

    // Overlapping TMDB ID 550 across movie & TV both render distinctly and link directly
    expect(screen.getByRole("link", { name: "View Details" })).toHaveAttribute(
      "href",
      "/movie/550",
    );
    expect(
      screen.getByRole("link", {
        name: "View details for TV Show 550 (TV Series)",
      }),
    ).toHaveAttribute("href", "/tv/550");
    expect(screen.getByText("TV Show 550")).toBeInTheDocument();
    expect(screen.getByText("Popular Film")).toBeInTheDocument();
    expect(screen.getByText("Popular Show")).toBeInTheDocument();
    expect(screen.getByText("Top Rated Film")).toBeInTheDocument();
    expect(screen.getByText("Top Rated Show")).toBeInTheDocument();

    // Guest cold-start recommendations render cleanly without sending impression events
    await waitFor(() => {
      expect(
        screen.getByRole("heading", { name: "Guest Pick" }),
      ).toBeInTheDocument();
    });
    expect(
      mockFetch.mock.calls.some(([u]) => u === "/api/events"),
    ).toBe(false);

    // Guest watchlist toggle persists into localStorage and updates navbar count
    const addButton = screen.getByRole("button", {
      name: "Add TV Show 550 to watchlist",
    });
    fireEvent.click(addButton);

    await waitFor(() => {
      expect(screen.getByText("Watchlist (1)")).toBeInTheDocument();
    });
    expect(window.localStorage.getItem(GUEST_LIBRARY_STORAGE_KEY)).toContain(
      "TV Show 550",
    );

    // Toggle removal
    fireEvent.click(
      screen.getByRole("button", {
        name: "Remove TV Show 550 from watchlist",
      }),
    );
    await waitFor(() => {
      expect(screen.getByText("Watchlist (0)")).toBeInTheDocument();
    });
  });

  it("integrates debounced TMDB search, media-type selection, empty state, and error retry", async () => {
    let failSearch = true;
    mockFetch.mockImplementation(async (input) => {
      const url = String(input);
      if (url === "/api/recommendations") {
        return jsonResponse(makeRecommendationPayload({ recommendations: [] }));
      }
      if (url.startsWith("/api/tmdb/search")) {
        if (failSearch) {
          return jsonResponse(
            { error: { code: "TMDB_UPSTREAM_ERROR", message: "Search unavailable" } },
            502,
          );
        }
        if (url.includes("type=movie")) {
          return jsonResponse({
            query: "Dune",
            type: "movie",
            page: 1,
            totalPages: 0,
            totalResults: 0,
            results: [],
          });
        }
        return jsonResponse({
          query: "Dune",
          type: "multi",
          page: 1,
          totalPages: 1,
          totalResults: 1,
          results: [
            {
              id: 438631,
              resultType: "movie",
              title: "Dune",
              subtitle: "Paul Atreides journeys to Arrakis.",
              posterOrProfilePath: "/dune.jpg",
              releaseYear: 2021,
              voteAverage: 7.8,
            },
          ],
        });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    render(
      <AuthProvider supabaseClient={createMockSupabase(null)}>
        <DiscoveryHomeClient
          envStatus={CONFIGURED_ENV}
          initialCatalog={makeInitialCatalog()}
        />
      </AuthProvider>,
    );

    const searchInput = screen.getByRole("searchbox");

    // Single character should NOT call /api/tmdb/search
    fireEvent.change(searchInput, { target: { value: "D" } });
    expect(
      screen.getByText("Enter at least 2 characters to search TMDB."),
    ).toBeInTheDocument();

    // Valid query triggers debounced search and surfaces retryable error
    fireEvent.change(searchInput, { target: { value: "Dune" } });
    await waitFor(
      () => {
        expect(screen.getByText("Search unavailable")).toBeInTheDocument();
      },
      { timeout: 1500 },
    );

    // Retry succeeds and renders Dune card
    failSearch = false;
    fireEvent.click(screen.getByRole("button", { name: "Retry Search" }));
    await waitFor(() => {
      expect(screen.getByText("Dune")).toBeInTheDocument();
    });

    // Switch search type to movie -> returns empty state cleanly
    fireEvent.click(
      screen
        .getByRole("group", { name: "Search type" })
        .querySelector('button:nth-child(2)')!,
    );
    await waitFor(
      () => {
        expect(
          screen.getByText(/No matching titles found for/i),
        ).toBeInTheDocument();
      },
      { timeout: 1500 },
    );

    // Clear search resets search panel
    fireEvent.click(screen.getByRole("button", { name: "Clear search" }));
    expect(searchInput).toHaveValue("");
  });

  it("integrates authenticated personalized recommendations, Strict Mode single impression emission, filters, watchlist API, and direct details navigation", async () => {
    const fetchCalls: string[] = [];
    const trackedEvents: unknown[] = [];
    mockFetch.mockImplementation(async (input, init) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      fetchCalls.push(`${method} ${url}`);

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
          username: "ui",
          preferences: {
            preferredGenres: [],
            preferredLanguages: [],
            region: "IN",
            onboardingCompleted: true,
          },
        });
      }
      if (method === "POST" && url === "/api/recommendations") {
        const body = JSON.parse(String(init?.body));
        if (body.filters.genreIds.includes(878)) {
          return jsonResponse(
            makeRecommendationPayload({
              recommendations: [
                {
                  ...makeMedia(27205, "movie", { title: "Inception Filtered" }),
                  scores: {
                    contentSimilarityScore: 0.9,
                    collaborativeScore: 0.8,
                    qualityScore: 0.84,
                    popularityScore: 0.8,
                    hybridScore: 0.85,
                    scoringMode: "hybrid_cf_cb",
                    matchPercentage: 95,
                  },
                  explanation: {
                    summary: "Matched Science Fiction filter.",
                    breakdown: {
                      topGenreIds: [878],
                      topGenreNames: ["Science Fiction"],
                      topSemanticTerms: ["dream"],
                      topSeenMatchTitle: null,
                      topSeenContribution: 0,
                      collaborativeContribution: 0.3,
                      primaryDriver: "history_and_genre",
                    },
                  },
                },
              ],
            }),
          );
        }
        return jsonResponse(makeRecommendationPayload());
      }
      if (method === "POST" && url === "/api/events") {
        if (init?.body) {
          trackedEvents.push(JSON.parse(String(init.body)));
        }
        return jsonResponse({
          acceptedCount: 1,
          atomicBatch: true,
          idempotencyGuarantee: "at_least_once_append_only",
          events: [
            {
              id: "evt-1",
              tmdbId: 157336,
              mediaType: "movie",
              eventType: "impression",
              createdAt: "2026-07-01T10:00:00.000Z",
            },
          ],
        });
      }
      if (method === "POST" && url === "/api/library/watchlist") {
        const body = JSON.parse(String(init?.body));
        return jsonResponse({
          item: {
            tmdbId: body.tmdbId,
            mediaType: body.mediaType,
            title: body.title,
            posterPath: body.posterPath ?? null,
            genreIds: body.genreIds ?? [],
            addedAt: "2026-07-01T10:00:00.000Z",
          },
        });
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    });

    const partialErrorCatalog = makeInitialCatalog({
      popularMovies: {
        items: [],
        error: "Unable to load popular movies right now.",
      },
    });

    render(
      <StrictMode>
        <AuthProvider
          supabaseClient={createMockSupabase({
            id: "auth-ui-user",
            email: "ui@example.com",
          })}
        >
          <DiscoveryHomeClient
            envStatus={CONFIGURED_ENV}
            initialCatalog={partialErrorCatalog}
          />
        </AuthProvider>
      </StrictMode>,
    );

    // Wait for personalized recommendations and real 91% fit badge
    await waitFor(() => {
      expect(screen.getByText("Interstellar")).toBeInTheDocument();
      expect(screen.getByText("91% Fit")).toBeInTheDocument();
    });

    // Strict Mode emitted impression only ONCE for the initial batch
    await waitFor(() => {
      const impressionCalls = fetchCalls.filter((c) => c === "POST /api/events");
      expect(impressionCalls).toHaveLength(1);
    });

    // Row error displays cleanly alongside Retry button without crashing rest of page
    expect(
      screen.getByText("Unable to load popular movies right now."),
    ).toBeInTheDocument();

    // Recommendation cards navigate directly to dedicated details pages (no modal) and track click telemetry
    const interstellarLink = screen.getByRole("link", {
      name: "View details for Interstellar (Movie)",
    });
    expect(interstellarLink).toHaveAttribute("href", "/movie/157336");
    fireEvent.click(interstellarLink);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    await waitFor(() => {
      expect(trackedEvents).toContainEqual(
        expect.objectContaining({
          tmdbId: 157336,
          mediaType: "movie",
          eventType: "click",
        }),
      );
    });

    // Selecting genre chip triggers filtered POST /api/recommendations
    fireEvent.click(
      screen.getByRole("button", { name: "Science Fiction" }),
    );
    await waitFor(() => {
      expect(screen.getByText("Inception Filtered")).toBeInTheDocument();
      expect(screen.getByText("95% Fit")).toBeInTheDocument();
    });
  });

  it("supports country, minimum rating, sort order, and pagination for discovery and search", async () => {
    const recommendationRequests: Array<{
      filters: {
        originCountry?: string | null;
        minRating: number | null;
        genreMode: string;
      };
      sortBy?: string;
      page: number;
    }> = [];
    const searchUrls: string[] = [];

    global.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();

      if (url.startsWith("/api/tmdb/search")) {
        searchUrls.push(url);
        const parsed = new URL(url, "http://localhost");
        const page = Number(parsed.searchParams.get("page") ?? "1");
        return jsonResponse({
          query: "RRR",
          type: "multi",
          page,
          totalPages: 2,
          totalResults: 24,
          results: [
            {
              id: page === 1 ? 579974 : 579975,
              resultType: "movie",
              title: page === 1 ? "RRR Page 1" : "RRR Page 2",
              subtitle: "Epic action drama",
              posterOrProfilePath: "/rrr.jpg",
              releaseYear: 2022,
              voteAverage: 7.9,
            },
          ],
        });
      }

      if (url === "/api/recommendations") {
        const body = JSON.parse(String(init?.body ?? "{}")) as {
          filters: {
            originCountry?: string | null;
            minRating: number | null;
            genreMode: string;
          };
          sortBy?: string;
          page: number;
        };
        recommendationRequests.push(body);
        return jsonResponse({
          viewerMode: "guest",
          collaborativeActive: false,
          isColdStart: true,
          coldStartScenario: "pure_cold_start",
          modelVersionTag: null,
          spotlight: null,
          recommendations: [
            {
              ...makeMedia(body.page === 2 ? 999 : 888, "movie", {
                title:
                  body.page === 2
                    ? "Global Page 2 Pick"
                    : "Global Page 1 Pick",
              }),
              scores: {
                contentSimilarityScore: 0.7,
                collaborativeScore: null,
                qualityScore: 0.85,
                hybridScore: 0.76,
                matchPercentage: 76,
                scoringMode: "cold_start_bayesian",
                contentBreakdown: {
                  genreSimilarity: 0.7,
                  tfidfSimilarity: 0,
                  languageMatch: 0.8,
                  combinedContentSimilarity: 0.7,
                },
                collaborative: {
                  rawBprScore: null,
                  normalizedScore: null,
                  isEligible: false,
                },
              },
              explanation: {
                summary: "Matches selected country & rating filters",
                breakdown: {
                  topGenreIds: [878],
                  topGenreNames: ["Science Fiction"],
                  topSemanticTerms: [],
                  topSeenMatchTitle: null,
                  topSeenContribution: 0,
                  collaborativeContribution: null,
                  primaryDriver: "cold_start_quality",
                },
              },
            },
          ],
          totalCandidatesEvaluated: 24,
          excludedSeenCount: 0,
          pagination: {
            page: body.page,
            pageSize: 12,
            totalItems: 24,
            totalPages: 2,
          },
        });
      }

      return jsonResponse({}, 404);
    }) as typeof fetch;

    render(
      <AuthProvider>
        <DiscoveryHomeClient
          envStatus={CONFIGURED_ENV}
          initialCatalog={makeInitialCatalog()}
        />
      </AuthProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText("Global Page 1 Pick")).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText("Filter by country and region"), {
      target: { value: "IN" },
    });
    fireEvent.change(screen.getByLabelText("Filter by minimum rating"), {
      target: { value: "7" },
    });
    fireEvent.change(screen.getByLabelText("Sort discovery results"), {
      target: { value: "rating" },
    });

    await waitFor(() => {
      const latest = recommendationRequests.at(-1);
      expect(latest?.filters.originCountry).toBe("IN");
      expect(latest?.filters.minRating).toBe(7);
      expect(latest?.sortBy).toBe("rating");
      expect(latest?.page).toBe(1);
    });

    fireEvent.click(screen.getByRole("button", { name: "Next Page" }));
    await waitFor(() => {
      expect(screen.getByText("Global Page 2 Pick")).toBeInTheDocument();
      expect(recommendationRequests.at(-1)?.page).toBe(2);
    });

    const searchInput = screen.getByPlaceholderText(
      /Search movies, series, or people/i,
    );
    fireEvent.change(searchInput, { target: { value: "RRR" } });

    await waitFor(() => {
      expect(screen.getByText("RRR Page 1")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    await waitFor(() => {
      expect(screen.getByText("RRR Page 2")).toBeInTheDocument();
      expect(searchUrls.some((url) => url.includes("page=2"))).toBe(true);
    });

    // Year range swap guard & /10 rating labels
    expect(screen.getByRole("option", { name: "7.0+ / 10" })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /Stars/i })).not.toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Filter to release year"), {
      target: { value: "2020" },
    });
    fireEvent.change(screen.getByLabelText("Filter from release year"), {
      target: { value: "2024" },
    });
    expect(screen.getByLabelText("Filter from release year")).toHaveValue("2020");
    expect(screen.getByLabelText("Filter to release year")).toHaveValue("2024");
  });

  it("displays Coming soon only for future valid dates, hides NR with Not rated, and shows card language", async () => {
    global.fetch = vi.fn(async () =>
      jsonResponse({
        viewerMode: "guest",
        collaborativeActive: false,
        isColdStart: true,
        coldStartScenario: "no_history_no_prefs",
        modelVersionTag: null,
        spotlight: null,
        recommendations: [],
        totalCandidatesEvaluated: 0,
        excludedSeenCount: 0,
        pagination: { page: 1, pageSize: 12, totalItems: 0, totalPages: 0 },
      }),
    ) as typeof fetch;

    const catalog = makeInitialCatalog({
      trending: {
        items: [
          makeMedia(701, "movie", {
            title: "Future Release Film",
            releaseDate: "2099-06-15",
            releaseYear: 2099,
            voteAverage: 0,
            originalLanguage: "ja",
          }),
          makeMedia(702, "tv", {
            title: "Unknown Date Series",
            releaseDate: null,
            releaseYear: null,
            voteAverage: 0,
            originalLanguage: "ko",
          }),
        ],
        error: null,
      },
    });

    render(
      <AuthProvider>
        <DiscoveryHomeClient envStatus={CONFIGURED_ENV} initialCatalog={catalog} />
      </AuthProvider>,
    );

    expect(screen.getAllByText("Coming soon")).toHaveLength(1);
    expect(screen.queryByText("NR")).not.toBeInTheDocument();
    // Unreleased title suppresses "Not rated"; only the unknown-date unrated title shows it
    expect(screen.getAllByText("Not rated")).toHaveLength(1);
    expect(screen.getByText("JA")).toBeInTheDocument();
    expect(screen.getByText("KO")).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "Malayalam" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "Kannada" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "Bengali" })).toBeInTheDocument();
  });
});
