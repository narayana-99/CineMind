import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AuthProvider } from "@/components/auth/AuthProvider";
import {
  DiscoveryHomeClient,
  type DiscoveryInitialCatalog,
} from "@/components/discovery/DiscoveryHomeClient";
import { OnboardingModal } from "@/components/onboarding/OnboardingModal";
import {
  GUEST_LIBRARY_STORAGE_KEY,
  readGuestLibrarySnapshot,
  writeGuestLibraryData,
} from "@/lib/guest/library-storage";
import type { CineMindBrowserClient } from "@/lib/supabase/client";
import type {
  CanonicalGenreMapping,
  EnvStatus,
  GenreOption,
  MediaItem,
} from "@/types/media";

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: vi.fn(),
    refresh: vi.fn(),
  }),
}));

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function createMockSupabase(
  user: { readonly id: string; readonly email?: string | null } | null,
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
    id: 878,
    name: "Science Fiction",
    sourceType: "movie",
    canonicalGroup: "sci_fi_fantasy",
    movieIds: [878],
    tvIds: [10765],
  },
  {
    id: 14,
    name: "Fantasy",
    sourceType: "movie",
    canonicalGroup: "sci_fi_fantasy",
    movieIds: [14],
    tvIds: [10765],
  },
  {
    id: 28,
    name: "Action",
    sourceType: "movie",
    canonicalGroup: "action_adventure",
    movieIds: [28],
    tvIds: [10759],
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
  {
    id: 10759,
    name: "Action & Adventure",
    sourceType: "tv",
    canonicalGroup: "action_adventure",
    movieIds: [28, 12],
    tvIds: [10759],
  },
];

const SAMPLE_CANONICAL_MAPPINGS: readonly CanonicalGenreMapping[] = [
  {
    canonicalGroup: "sci_fi_fantasy",
    label: "Sci-Fi & Fantasy",
    movieIds: [878, 14],
    tvIds: [10765],
  },
  {
    canonicalGroup: "action_adventure",
    label: "Action & Adventure",
    movieIds: [28, 12],
    tvIds: [10759],
  },
];

function makeInitialCatalog(
  overrides: Partial<DiscoveryInitialCatalog> = {},
): DiscoveryInitialCatalog {
  return {
    trending: {
      items: [makeMedia(550, "movie", { title: "Hero Movie" })],
      error: null,
    },
    popularMovies: { items: [], error: null },
    popularTv: { items: [], error: null },
    topRatedMovies: { items: [], error: null },
    topRatedTv: { items: [], error: null },
    movieGenres: SAMPLE_MOVIE_GENRES,
    tvGenres: SAMPLE_TV_GENRES,
    unifiedGenres: [...SAMPLE_MOVIE_GENRES, ...SAMPLE_TV_GENRES],
    genresError: null,
    ...overrides,
  };
}

function makeRecommendationResponse(title = "Personalized Pick") {
  return {
    spotlight: null,
    recommendations: [
      {
        ...makeMedia(157336, "movie", { title }),
        scores: {
          contentSimilarityScore: 0.85,
          collaborativeScore: null,
          qualityScore: 0.82,
          popularityScore: 0.78,
          hybridScore: 0.84,
          scoringMode: "content_only_fallback",
          matchPercentage: 90,
        },
        explanation: {
          summary: "Aligned with your preferred languages and genres.",
          breakdown: {
            topGenreIds: [878],
            topGenreNames: ["Science Fiction"],
            topSemanticTerms: ["space"],
            topSeenMatchTitle: null,
            topSeenContribution: 0,
            collaborativeContribution: null,
            primaryDriver: "explicit_preferences",
          },
        },
      },
    ],
    totalCandidatesEvaluated: 10,
    excludedSeenCount: 0,
    isColdStart: false,
    collaborativeActive: false,
    modelVersionTag: null,
    pagination: {
      page: 1,
      pageSize: 12,
      totalItems: 1,
      totalPages: 1,
    },
  };
}

describe("Task 11.11.9 User Onboarding & Taste Preferences (Zero-Schema-Change Mode)", () => {
  let mockFetch: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    mockFetch = vi.fn(async (input) => {
      throw new Error(`Unexpected fetch: ${String(input)}`);
    });
    vi.stubGlobal("fetch", mockFetch);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("supports full guest onboarding, preserves distinct Movie & TV genre IDs, updates guest localStorage without dropping library items, and sends prefs to POST /api/recommendations", async () => {
    writeGuestLibraryData({
      watchlist: [
        {
          tmdbId: 27205,
          mediaType: "movie",
          title: "Inception",
          posterPath: "/inception.jpg",
          genreIds: [28, 878],
          addedAt: "2026-07-01T10:00:00.000Z",
        },
      ],
      seen: [
        {
          tmdbId: 1396,
          mediaType: "tv",
          title: "Breaking Bad",
          posterPath: "/bb.jpg",
          genreIds: [18, 80],
          overview: "Chemistry teacher",
          originalLanguage: "en",
          voteAverage: 8.9,
          feedback: "like",
          watchedAt: "2026-07-01T10:00:00.000Z",
        },
      ],
      prefs: {
        preferredGenres: [],
        preferredLanguages: [],
        region: "IN",
        onboardingCompleted: false,
      },
    });

    const recommendationPayloads: Record<string, unknown>[] = [];
    mockFetch.mockImplementation(async (input, init) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (method === "GET" && url === "/api/tmdb/genres?type=both") {
        return jsonResponse({
          type: "both",
          language: "en-US",
          movieGenres: SAMPLE_MOVIE_GENRES,
          tvGenres: SAMPLE_TV_GENRES,
          unifiedGenres: [...SAMPLE_MOVIE_GENRES, ...SAMPLE_TV_GENRES],
          canonicalMappings: SAMPLE_CANONICAL_MAPPINGS,
          dimensionWeights: { exact: 0.7, canonicalBridge: 0.3 },
        });
      }
      if (method === "POST" && url === "/api/recommendations") {
        const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
        recommendationPayloads.push(body);
        return jsonResponse(
          makeRecommendationResponse(
            recommendationPayloads.length > 1
              ? "Telugu & Sci-Fi Pick"
              : "Initial Guest Pick",
          ),
        );
      }
      throw new Error(`Unexpected fetch: ${method} ${url}`);
    });

    render(
      <AuthProvider supabaseClient={createMockSupabase(null)}>
        <DiscoveryHomeClient
          envStatus={CONFIGURED_ENV}
          initialCatalog={makeInitialCatalog()}
        />
      </AuthProvider>,
    );

    // Non-intrusive first-run prompt appears when onboardingCompleted is false
    await waitFor(() => {
      expect(
        screen.getByRole("region", { name: "Personalize your CineMind feed" }),
      ).toBeInTheDocument();
    });

    // Does NOT render deferred unsupported controls
    expect(screen.queryByText(/favorite movies/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/minimum rating preference/i)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Start Onboarding" }));

    // Step 1: Welcome
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(screen.getByText("Step 1 of 4")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Continue" }));

    // Step 2: Language multi-selection (Indian + International ISO codes)
    expect(screen.getByText("Step 2 of 4")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Telugu/i }));
    fireEvent.click(screen.getByRole("button", { name: /Hindi/i }));
    fireEvent.click(screen.getByRole("button", { name: /Malayalam/i }));
    fireEvent.click(screen.getByRole("button", { name: /Kannada/i }));
    fireEvent.click(screen.getByRole("button", { name: /Bengali/i }));
    fireEvent.click(screen.getByRole("button", { name: /English/i }));
    fireEvent.click(screen.getByRole("button", { name: "Continue" }));

    // Step 3: Movie & TV Genres via GET /api/tmdb/genres with canonical bridge intact
    await waitFor(() => {
      expect(
        screen.getByText(/70\/30 Cross-Media Canonical Bridge/i),
      ).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("tab", { name: "Movie Genres" }));
    fireEvent.click(
      screen.getByRole("button", { name: /Science Fiction \(Movie • #878\)/i }),
    );
    fireEvent.click(screen.getByRole("tab", { name: "TV Series Genres" }));
    fireEvent.click(
      screen.getByRole("button", { name: /Sci-Fi & Fantasy \(TV • #10765\)/i }),
    );
    fireEvent.click(screen.getByRole("button", { name: "Continue" }));

    // Step 4: Region selection (default IN -> switch to US) & Review
    expect(screen.getByText("Step 4 of 4")).toBeInTheDocument();
    const inRadio = screen.getByRole("radio", { name: /India \(IN\)/i });
    expect(inRadio).toHaveAttribute("aria-checked", "true");
    fireEvent.click(screen.getByRole("radio", { name: /United States \(US\)/i }));

    fireEvent.click(screen.getByRole("button", { name: "Save Preferences" }));

    // Persisted cleanly to guest envelope while preserving watchlist & seen history
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    expect(
      screen.getByText(/Taste preferences saved locally/i),
    ).toBeInTheDocument();

    const snapshot = readGuestLibrarySnapshot();
    expect(snapshot.envelope.data.prefs).toEqual({
      preferredGenres: [878, 10765],
      preferredLanguages: ["te", "hi", "ml", "kn", "bn", "en"],
      region: "US",
      onboardingCompleted: true,
    });
    expect(snapshot.envelope.data.watchlist).toHaveLength(1);
    expect(snapshot.envelope.data.seen).toHaveLength(1);
    expect(window.localStorage.getItem(GUEST_LIBRARY_STORAGE_KEY)).not.toContain(
      "token",
    );

    // Recommendation pipeline re-ran with saved guest preferences
    await waitFor(() => {
      expect(screen.getByText("Telugu & Sci-Fi Pick")).toBeInTheDocument();
    });
    const lastRecPayload =
      recommendationPayloads[recommendationPayloads.length - 1]!;
    expect(lastRecPayload.guestContext).toMatchObject({
      preferences: {
        preferredGenres: [878, 10765],
        preferredLanguages: ["te", "hi", "ml", "kn", "bn", "en"],
        region: "US",
        onboardingCompleted: true,
      },
    });
    // Strict zero-schema check: no unsupported preference fields
    expect(
      Object.keys(
        (lastRecPayload.guestContext as { preferences: Record<string, unknown> })
          .preferences,
      ).sort(),
    ).toEqual([
      "onboardingCompleted",
      "preferredGenres",
      "preferredLanguages",
      "region",
    ]);
  });

  it("handles Skip Onboarding for guest users and allows reopening and editing saved preferences", async () => {
    mockFetch.mockImplementation(async (input) => {
      const url = String(input);
      if (url === "/api/tmdb/genres?type=both") {
        return jsonResponse({
          type: "both",
          language: "en-US",
          movieGenres: SAMPLE_MOVIE_GENRES,
          tvGenres: SAMPLE_TV_GENRES,
          unifiedGenres: [...SAMPLE_MOVIE_GENRES, ...SAMPLE_TV_GENRES],
          canonicalMappings: SAMPLE_CANONICAL_MAPPINGS,
          dimensionWeights: { exact: 0.7, canonicalBridge: 0.3 },
        });
      }
      if (url === "/api/recommendations") {
        return jsonResponse(makeRecommendationResponse());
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

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Skip for Now" })).toBeInTheDocument();
    });

    // Skip hides prompt and sets onboardingCompleted: true
    fireEvent.click(screen.getByRole("button", { name: "Skip for Now" }));
    await waitFor(() => {
      expect(
        screen.queryByRole("region", { name: "Personalize your CineMind feed" }),
      ).not.toBeInTheDocument();
    });
    expect(readGuestLibrarySnapshot().envelope.data.prefs.onboardingCompleted).toBe(
      true,
    );

    // Reopen via "Taste Preferences" navigation entry point in edit mode
    fireEvent.click(
      screen.getByRole("button", { name: "Open taste preferences" }),
    );
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(screen.getByText("Edit Taste Preferences")).toBeInTheDocument();
    expect(screen.getByText("Step 2 of 4")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Korean/i }));
    fireEvent.click(screen.getByRole("button", { name: "4. Region & Save" }));
    fireEvent.click(screen.getByRole("radio", { name: /South Korea \(KR\)/i }));
    fireEvent.click(screen.getByRole("button", { name: "Save Preferences" }));

    await waitFor(() => {
      expect(readGuestLibrarySnapshot().envelope.data.prefs.region).toBe("KR");
      expect(
        readGuestLibrarySnapshot().envelope.data.prefs.preferredLanguages,
      ).toEqual(["ko"]);
    });
    expect(screen.getByLabelText("Filter by country and region")).toContainHTML(
      "Region: KR",
    );
  });

  it("supports authenticated onboarding via GET/PATCH /api/library/profile, suppresses repeat prompt once completed, and handles PATCH failures safely", async () => {
    let serverPrefs = {
      preferredGenres: [28],
      preferredLanguages: ["en"],
      region: "IN" as const,
      onboardingCompleted: false,
    };
    let failNextPatch = true;
    const recCalls: unknown[] = [];

    mockFetch.mockImplementation(async (input, init) => {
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
          username: "authuser",
          preferences: serverPrefs,
        });
      }
      if (method === "PATCH" && url === "/api/library/profile") {
        if (failNextPatch) {
          return jsonResponse(
            {
              error: {
                code: "PROFILE_WRITE_FAILED",
                message: "Database temporarily unavailable.",
              },
            },
            503,
          );
        }
        const body = JSON.parse(String(init?.body));
        serverPrefs = {
          preferredGenres: body.preferredGenres ?? serverPrefs.preferredGenres,
          preferredLanguages:
            body.preferredLanguages ?? serverPrefs.preferredLanguages,
          region: body.region ?? serverPrefs.region,
          onboardingCompleted:
            body.onboardingCompleted ?? serverPrefs.onboardingCompleted,
        };
        return jsonResponse({
          profileExists: true,
          username: "authuser",
          preferences: serverPrefs,
        });
      }
      if (method === "GET" && url === "/api/tmdb/genres?type=both") {
        return jsonResponse({
          type: "both",
          language: "en-US",
          movieGenres: SAMPLE_MOVIE_GENRES,
          tvGenres: SAMPLE_TV_GENRES,
          unifiedGenres: [...SAMPLE_MOVIE_GENRES, ...SAMPLE_TV_GENRES],
          canonicalMappings: SAMPLE_CANONICAL_MAPPINGS,
          dimensionWeights: { exact: 0.7, canonicalBridge: 0.3 },
        });
      }
      if (method === "POST" && url === "/api/recommendations") {
        recCalls.push(JSON.parse(String(init?.body)));
        return jsonResponse(makeRecommendationResponse("Cloud Personalized"));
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
      <AuthProvider
        supabaseClient={createMockSupabase({
          id: "auth-onboard-user",
          email: "onboard@example.com",
        })}
      >
        <DiscoveryHomeClient
          envStatus={CONFIGURED_ENV}
          initialCatalog={makeInitialCatalog()}
        />
      </AuthProvider>,
    );

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Start Onboarding" })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Start Onboarding" }));
    fireEvent.click(screen.getByRole("button", { name: "2. Languages" }));
    fireEvent.click(screen.getByRole("button", { name: /Telugu/i }));
    fireEvent.click(screen.getByRole("button", { name: "4. Region & Save" }));

    // First PATCH fails -> dialog stays open, selections preserved, error surfaced inside dialog
    fireEvent.click(screen.getByRole("button", { name: "Save Preferences" }));
    await waitFor(() => {
      expect(
        within(screen.getByRole("dialog")).getByText(
          "Database temporarily unavailable.",
        ),
      ).toBeInTheDocument();
    });
    expect(screen.getByRole("dialog")).toBeInTheDocument();

    // Retry PATCH -> succeeds, closes dialog, hides prompt, refreshes recommendations
    failNextPatch = false;
    const countBeforeSave = recCalls.length;
    fireEvent.click(screen.getByRole("button", { name: "Save Preferences" }));

    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    expect(serverPrefs).toEqual({
      preferredGenres: [28],
      preferredLanguages: ["en", "te"],
      region: "IN",
      onboardingCompleted: true,
    });
    await waitFor(() => {
      expect(recCalls.length).toBeGreaterThan(countBeforeSave);
    });
    expect(
      screen.queryByRole("region", { name: "Personalize your CineMind feed" }),
    ).not.toBeInTheDocument();
  });

  it("handles /api/tmdb/genres API failure and Retry recovery inside OnboardingModal", async () => {
    let failGenres = true;
    mockFetch.mockImplementation(async (input) => {
      if (String(input) === "/api/tmdb/genres?type=both") {
        if (failGenres) {
          return jsonResponse(
            {
              error: {
                code: "TMDB_UPSTREAM_ERROR",
                message: "TMDB genres endpoint unreachable.",
              },
            },
            502,
          );
        }
        return jsonResponse({
          type: "both",
          language: "en-US",
          movieGenres: SAMPLE_MOVIE_GENRES,
          tvGenres: SAMPLE_TV_GENRES,
          unifiedGenres: [...SAMPLE_MOVIE_GENRES, ...SAMPLE_TV_GENRES],
          canonicalMappings: SAMPLE_CANONICAL_MAPPINGS,
          dimensionWeights: { exact: 0.7, canonicalBridge: 0.3 },
        });
      }
      throw new Error(`Unexpected fetch: ${String(input)}`);
    });

    render(
      <OnboardingModal
        isOpen
        mode="edit"
        isAuthenticated={false}
        initialPreferences={{
          preferredGenres: [],
          preferredLanguages: [],
          region: "IN",
          onboardingCompleted: true,
        }}
        onSave={vi.fn(async () => ({
          ok: true,
          preferences: {
            preferredGenres: [],
            preferredLanguages: [],
            region: "IN" as const,
            onboardingCompleted: true,
          },
          error: null,
        }))}
        onSkip={vi.fn(async () => ({
          ok: true,
          preferences: {
            preferredGenres: [],
            preferredLanguages: [],
            region: "IN" as const,
            onboardingCompleted: true,
          },
          error: null,
        }))}
        onClose={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "3. Genres" }));

    await waitFor(() => {
      expect(
        screen.getByText("TMDB genres endpoint unreachable."),
      ).toBeInTheDocument();
    });

    failGenres = false;
    fireEvent.click(screen.getByRole("button", { name: "Retry Genres" }));

    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: /Science Fiction \(Movie • #878\)/i }),
      ).toBeInTheDocument();
    });
  });
});
