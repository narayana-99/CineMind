import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import MovieDetailsNotFound from "@/app/movie/[id]/not-found";
import MovieDetailsPage, {
  generateMetadata as generateMovieMetadata,
} from "@/app/movie/[id]/page";
import TvDetailsNotFound from "@/app/tv/[id]/not-found";
import TvDetailsPage, {
  generateMetadata as generateTvMetadata,
} from "@/app/tv/[id]/page";
import { AuthProvider } from "@/components/auth/AuthProvider";
import { MediaDetailsView } from "@/components/details/MediaDetailsView";
import {
  buildMediaDetailsMetadata,
  loadServerMediaDetails,
  parsePositiveTmdbRouteId,
} from "@/lib/details/load-media-details";
import { GUEST_LIBRARY_STORAGE_KEY } from "@/lib/guest/library-storage";
import type { CineMindBrowserClient } from "@/lib/supabase/client";
import { TmdbNotFoundError, TmdbUpstreamError } from "@/lib/tmdb/client";
import type {
  EnvStatus,
  MediaCastMember,
  MediaDetails,
  MediaItem,
} from "@/types/media";

const {
  mockNotFound,
  mockGetMovieDetails,
  mockGetTvDetails,
  mockGetEnvStatus,
  mockGetPublicEnv,
} = vi.hoisted(() => ({
  mockNotFound: vi.fn(() => {
    throw new Error("NEXT_NOT_FOUND");
  }),
  mockGetMovieDetails: vi.fn(),
  mockGetTvDetails: vi.fn(),
  mockGetEnvStatus: vi.fn(),
  mockGetPublicEnv: vi.fn(),
}));

vi.mock("next/navigation", () => ({
  notFound: mockNotFound,
  useRouter: () => ({
    push: vi.fn(),
    refresh: vi.fn(),
  }),
}));

vi.mock("@/lib/tmdb/catalog", () => ({
  getMovieDetails: mockGetMovieDetails,
  getTvDetails: mockGetTvDetails,
}));

vi.mock("@/lib/env.server", () => ({
  getEnvStatus: mockGetEnvStatus,
}));

vi.mock("@/lib/env", () => ({
  getPublicEnv: mockGetPublicEnv,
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

const UNCONFIGURED_TMDB_ENV: EnvStatus = {
  tmdbConfigured: false,
  supabaseConfigured: true,
  mlArtifactsConfigured: true,
  missingKeys: ["TMDB_READ_ACCESS_TOKEN"],
};

function makeMediaItem(
  tmdbId: number,
  mediaType: "movie" | "tv",
  overrides: Partial<MediaItem> = {},
): MediaItem {
  return {
    tmdbId,
    mediaType,
    title: `${mediaType === "tv" ? "Series" : "Movie"} ${tmdbId}`,
    originalTitle: `${mediaType === "tv" ? "Series" : "Movie"} ${tmdbId}`,
    overview: "Compelling title synopsis.",
    posterPath: `/poster-${tmdbId}.jpg`,
    backdropPath: `/backdrop-${tmdbId}.jpg`,
    releaseDate: "2024-05-01",
    releaseYear: 2024,
    genreIds: [878, 18],
    originalLanguage: "en",
    voteAverage: 8.1,
    voteCount: 3100,
    popularity: 95,
    ...overrides,
  };
}

function makeCast(count: number): readonly MediaCastMember[] {
  return Array.from({ length: count }, (_, idx) => ({
    id: 1000 + idx,
    name: `Actor ${idx + 1}`,
    character: `Character ${idx + 1}`,
    profilePath: idx % 2 === 0 ? `/actor-${idx + 1}.jpg` : null,
    order: idx,
  }));
}

function makeMovieDetails(overrides: Partial<MediaDetails> = {}): MediaDetails {
  return {
    tmdbId: 157336,
    mediaType: "movie",
    title: "Interstellar",
    originalTitle: "Interstellar",
    overview:
      "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival.",
    posterPath: "/gEU2QniE6E77NI6lCU6MxlNBvIx.jpg",
    backdropPath: "/rAiYTfKGqDCRIIqo664sY9XZIvQ.jpg",
    releaseDate: "2014-11-05",
    releaseYear: 2014,
    genreIds: [12, 18, 878],
    originalLanguage: "en",
    voteAverage: 8.4,
    voteCount: 34500,
    popularity: 185,
    tagline: "Mankind was born on Earth. It was never meant to die here.",
    runtimeMinutes: 169,
    numberOfSeasons: null,
    numberOfEpisodes: null,
    status: "Released",
    genres: [
      { id: 12, name: "Adventure" },
      { id: 18, name: "Drama" },
      { id: 878, name: "Science Fiction" },
    ],
    trailer: {
      key: "zSWdZVtXT7E",
      name: "Official Trailer",
      embedUrl: "https://www.youtube-nocookie.com/embed/zSWdZVtXT7E",
      official: true,
      videoType: "Trailer",
    },
    watchProviders: {
      region: "IN",
      link: "https://www.themoviedb.org/movie/157336/watch?locale=IN",
      stream: [
        {
          providerId: 119,
          providerName: "Amazon Prime Video",
          logoPath: "/prime.jpg",
          displayPriority: 1,
          categories: ["stream"],
          supportedMediaTypes: ["movie"],
        },
      ],
      rent: [
        {
          providerId: 2,
          providerName: "Apple TV",
          logoPath: "/apple.jpg",
          displayPriority: 2,
          categories: ["rent"],
          supportedMediaTypes: ["movie"],
        },
      ],
      buy: [],
    },
    cast: makeCast(15),
    directorsAndCreators: ["Christopher Nolan"],
    similarTitles: [
      makeMediaItem(157336, "movie", { title: "Interstellar" }),
      makeMediaItem(27205, "movie", { title: "Inception" }),
      makeMediaItem(157336, "tv", { title: "Interstellar Special Series" }),
    ],
    recommendations: [
      makeMediaItem(27205, "movie", { title: "Inception Duplicate" }),
      makeMediaItem(329865, "movie", { title: "Arrival" }),
    ],
    similarRecommendations: [
      makeMediaItem(286217, "movie", { title: "The Martian" }),
    ],
    ...overrides,
  };
}

function makeTvDetails(overrides: Partial<MediaDetails> = {}): MediaDetails {
  return {
    tmdbId: 1396,
    mediaType: "tv",
    title: "Breaking Bad",
    originalTitle: "Breaking Bad",
    overview:
      "A chemistry teacher diagnosed with inoperable lung cancer turns to manufacturing and selling methamphetamine.",
    posterPath: "/ztkUQFLlC19CCMYHW9o1zWhJRNq.jpg",
    backdropPath: "/9faGSFi5jam6pDWGNd0p8JcJgXQ.jpg",
    releaseDate: "2008-01-20",
    releaseYear: 2008,
    genreIds: [18, 80],
    originalLanguage: "en",
    voteAverage: 8.9,
    voteCount: 14200,
    popularity: 240,
    tagline: "Change the equation.",
    runtimeMinutes: null,
    numberOfSeasons: 5,
    numberOfEpisodes: 62,
    status: "Ended",
    genres: [
      { id: 18, name: "Drama" },
      { id: 80, name: "Crime" },
    ],
    trailer: null,
    watchProviders: {
      region: "IN",
      link: "https://www.themoviedb.org/tv/1396/watch?locale=IN",
      stream: [
        {
          providerId: 8,
          providerName: "Netflix",
          logoPath: "/netflix.jpg",
          displayPriority: 1,
          categories: ["stream"],
          supportedMediaTypes: ["tv"],
        },
      ],
      rent: [],
      buy: [],
    },
    cast: makeCast(4),
    directorsAndCreators: ["Vince Gilligan"],
    similarTitles: [makeMediaItem(60059, "tv", { title: "Better Call Saul" })],
    recommendations: [],
    similarRecommendations: [],
    ...overrides,
  };
}

describe("Dedicated Movie & TV Details Pages (/movie/[id] and /tv/[id])", () => {
  let mockFetch: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    mockGetEnvStatus.mockReturnValue(CONFIGURED_ENV);
    mockGetPublicEnv.mockReturnValue({
      supabaseUrl: "https://example.supabase.co",
      supabaseAnonKey: "anon-key",
      siteUrl: "https://cinemind.example",
    });

    mockFetch = vi.fn(async (input) => {
      const url = String(input);
      throw new Error(`Unexpected client fetch: ${url}`);
    });
    vi.stubGlobal("fetch", mockFetch);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  describe("Route parameter parsing and dynamic SEO metadata", () => {
    it("parses valid positive int32 IDs and rejects invalid/non-positive/overflow route params", () => {
      expect(parsePositiveTmdbRouteId("157336")).toBe(157336);
      expect(parsePositiveTmdbRouteId(" 550 ")).toBe(550);
      expect(parsePositiveTmdbRouteId("abc")).toBeNull();
      expect(parsePositiveTmdbRouteId("0")).toBeNull();
      expect(parsePositiveTmdbRouteId("-12")).toBeNull();
      expect(parsePositiveTmdbRouteId("12.5")).toBeNull();
      expect(parsePositiveTmdbRouteId("999999999999")).toBeNull();
    });

    it("generates accurate dynamic movie metadata without exposing server secrets", async () => {
      mockGetMovieDetails.mockResolvedValueOnce(makeMovieDetails());

      const metadata = await generateMovieMetadata({
        params: Promise.resolve({ id: "157336" }),
      });

      expect(metadata.title).toBe("Interstellar (2014) — CineMind");
      expect(metadata.description).toContain("wormhole");
      expect(metadata.alternates?.canonical).toBe(
        "https://cinemind.example/movie/157336",
      );
      expect(metadata.openGraph).toMatchObject({
        title: "Interstellar (2014) — CineMind",
        type: "video.movie",
        url: "https://cinemind.example/movie/157336",
      });
      const serialized = JSON.stringify(metadata);
      expect(serialized).not.toContain("TMDB_READ_ACCESS_TOKEN");
      expect(serialized).not.toContain("SUPABASE_SERVICE_ROLE_KEY");
    });

    it("generates accurate TV metadata and safe noindex/fallback metadata for missing or unconfigured states", async () => {
      mockGetTvDetails.mockResolvedValueOnce(makeTvDetails());
      const tvMeta = await generateTvMetadata({
        params: Promise.resolve({ id: "1396" }),
      });
      expect(tvMeta.title).toBe("Breaking Bad (2008) — CineMind");
      expect(tvMeta.openGraph).toMatchObject({
        type: "video.tv_show",
        url: "https://cinemind.example/tv/1396",
      });

      const invalidMeta = await buildMediaDetailsMetadata("movie", "not-a-num");
      expect(invalidMeta.title).toBe("Title Not Found — CineMind");
      expect(invalidMeta.robots).toMatchObject({ index: false, follow: false });

      mockGetMovieDetails.mockRejectedValueOnce(new TmdbNotFoundError("Gone"));
      const notFoundMeta = await buildMediaDetailsMetadata("movie", "99999999");
      expect(notFoundMeta.title).toBe("Title Not Found — CineMind");
      expect(notFoundMeta.robots).toMatchObject({ index: false, follow: false });

      mockGetEnvStatus.mockReturnValueOnce(UNCONFIGURED_TMDB_ENV);
      const unconfiguredMeta = await buildMediaDetailsMetadata("movie", "550");
      expect(unconfiguredMeta.title).toBe("Movie Details — CineMind");
      expect(unconfiguredMeta.alternates?.canonical).toBe(
        "https://cinemind.example/movie/550",
      );
    });

    it("maps TMDB upstream failures to sanitized server loader error states without leaking secrets", async () => {
      mockGetMovieDetails.mockRejectedValueOnce(
        new TmdbUpstreamError(
          "Upstream failed with TMDB_READ_ACCESS_TOKEN=secret",
          503,
        ),
      );
      const result = await loadServerMediaDetails("movie", "157336");
      expect(result).toEqual({
        status: "error",
        tmdbId: 157336,
        mediaType: "movie",
        errorMessage:
          "Unable to load catalog details from TMDB right now. Please retry shortly.",
      });
    });
  });

  describe("Server Page Components (/movie/[id] and /tv/[id])", () => {
    it("renders /movie/[id] with hero metadata, cast cap (12), director, non-autoplaying trailer, providers, and deduplicated similar cards", async () => {
      mockGetMovieDetails.mockResolvedValueOnce(makeMovieDetails());

      const element = await MovieDetailsPage({
        params: Promise.resolve({ id: "157336" }),
      });

      render(
        <AuthProvider supabaseClient={createMockSupabase(null)}>
          {element}
        </AuthProvider>,
      );

      expect(
        screen.getByRole("heading", { level: 1, name: "Interstellar" }),
      ).toBeInTheDocument();
      expect(screen.getByText(/169 min/)).toBeInTheDocument();
      expect(screen.getByText(/2014-11-05/)).toBeInTheDocument();
      expect(screen.getByText(/Mankind was born on Earth/)).toBeInTheDocument();
      expect(screen.getByText("Christopher Nolan")).toBeInTheDocument();

      // Cast capped at 12 (Actor 1..12 rendered, Actor 13..15 omitted)
      expect(screen.getAllByText("Actor 1").length).toBeGreaterThanOrEqual(1);
      expect(screen.getAllByText("Actor 12").length).toBeGreaterThanOrEqual(
        1,
      );
      expect(screen.queryByText("Actor 13")).not.toBeInTheDocument();

      // Trailer is not auto-mounted until user clicks Play Trailer
      expect(screen.queryByTitle(/Official Trailer/)).not.toBeInTheDocument();
      fireEvent.click(screen.getByRole("button", { name: "Play Trailer" }));
      const iframe = screen.getByTitle("Interstellar — Official Trailer");
      expect(iframe).toHaveAttribute(
        "src",
        "https://www.youtube-nocookie.com/embed/zSWdZVtXT7E",
      );
      expect(
        screen.getByRole("link", { name: "Open on YouTube" }),
      ).toHaveAttribute(
        "href",
        "https://www.youtube.com/watch?v=zSWdZVtXT7E",
      );

      // Regional providers default to IN
      expect(screen.getByText("Stream (IN)")).toBeInTheDocument();
      expect(screen.getByText("Amazon Prime Video")).toBeInTheDocument();
      expect(screen.getByText("Rent (IN)")).toBeInTheDocument();
      expect(screen.getByText("Apple TV")).toBeInTheDocument();

      // Similar cards merge similarRecommendations -> recommendations -> similarTitles,
      // deduplicating movie:27205, excluding current movie:157336, and keeping tv:157336
      expect(screen.getByText("The Martian")).toBeInTheDocument();
      expect(screen.getByText("Arrival")).toBeInTheDocument();
      expect(screen.getByText("Inception Duplicate")).toBeInTheDocument();
      expect(screen.queryByText("Inception")).not.toBeInTheDocument();
      expect(
        screen.getByText("Interstellar Special Series"),
      ).toBeInTheDocument();
      expect(
        screen.getByRole("link", {
          name: "View details for Interstellar Special Series (TV Series)",
        }),
      ).toHaveAttribute("href", "/tv/157336");
      expect(
        screen.getByRole("link", { name: "View details for The Martian (Movie)" }),
      ).toHaveAttribute("href", "/movie/286217");
    });

    it("renders /tv/[id] with TV metadata, seasons/episodes, creators, and missing-trailer fallback", async () => {
      mockGetTvDetails.mockResolvedValueOnce(makeTvDetails());

      const element = await TvDetailsPage({
        params: Promise.resolve({ id: "1396" }),
      });

      render(
        <AuthProvider supabaseClient={createMockSupabase(null)}>
          {element}
        </AuthProvider>,
      );

      expect(
        screen.getByRole("heading", { level: 1, name: "Breaking Bad" }),
      ).toBeInTheDocument();
      expect(
        screen.getAllByText("TV Series").length,
      ).toBeGreaterThanOrEqual(1);
      expect(screen.getByText(/5 Seasons • 62 Episodes/)).toBeInTheDocument();
      expect(screen.getByText("Vince Gilligan")).toBeInTheDocument();
      expect(
        screen.getByText("No official trailer is currently available for this title."),
      ).toBeInTheDocument();
      expect(screen.getByText("Netflix")).toBeInTheDocument();
      expect(
        screen.getByRole("link", {
          name: "View details for Better Call Saul (TV Series)",
        }),
      ).toHaveAttribute("href", "/tv/60059");
    });

    it("calls notFound() for invalid IDs and TMDB 404 responses on both movie and TV pages", async () => {
      await expect(
        MovieDetailsPage({ params: Promise.resolve({ id: "abc" }) }),
      ).rejects.toThrow("NEXT_NOT_FOUND");
      await expect(
        TvDetailsPage({ params: Promise.resolve({ id: "0" }) }),
      ).rejects.toThrow("NEXT_NOT_FOUND");
      expect(mockNotFound).toHaveBeenCalledTimes(2);
      expect(mockGetMovieDetails).not.toHaveBeenCalled();
      expect(mockGetTvDetails).not.toHaveBeenCalled();

      mockGetMovieDetails.mockRejectedValueOnce(
        new TmdbNotFoundError("Not found"),
      );
      await expect(
        MovieDetailsPage({ params: Promise.resolve({ id: "999999" }) }),
      ).rejects.toThrow("NEXT_NOT_FOUND");

      mockGetTvDetails.mockRejectedValueOnce(
        new TmdbNotFoundError("Not found"),
      );
      await expect(
        TvDetailsPage({ params: Promise.resolve({ id: "888888" }) }),
      ).rejects.toThrow("NEXT_NOT_FOUND");
      expect(mockNotFound).toHaveBeenCalledTimes(4);
    });

    it("renders TMDB-unconfigured fallback page without exposing server secrets", async () => {
      mockGetEnvStatus.mockReturnValueOnce(UNCONFIGURED_TMDB_ENV);

      const element = await MovieDetailsPage({
        params: Promise.resolve({ id: "550" }),
      });

      render(
        <AuthProvider supabaseClient={createMockSupabase(null)}>
          {element}
        </AuthProvider>,
      );

      expect(
        screen.getByRole("heading", { name: "TMDB Catalog Not Configured" }),
      ).toBeInTheDocument();
      expect(screen.getByRole("link", { name: "Return Home" })).toHaveAttribute(
        "href",
        "/",
      );
    });

    it("renders route not-found pages with safe navigation back to discovery", () => {
      const { unmount } = render(<MovieDetailsNotFound />);
      expect(
        screen.getByRole("heading", { name: "Title Not Found" }),
      ).toBeInTheDocument();
      expect(screen.getByText(/requested movie/i)).toBeInTheDocument();
      expect(
        screen.getByRole("link", { name: "Back to Discovery" }),
      ).toHaveAttribute("href", "/");
      unmount();

      render(<TvDetailsNotFound />);
      expect(
        screen.getByRole("heading", { name: "Title Not Found" }),
      ).toBeInTheDocument();
      expect(screen.getByText(/requested tv series/i)).toBeInTheDocument();
    });
  });

  describe("Client Interactions: Error Retry, Regional Providers, and Library Integration", () => {
    it("recovers from initial upstream details failure when clicking Retry", async () => {
      mockFetch.mockImplementationOnce(async (input) => {
        expect(String(input)).toBe(
          "/api/tmdb/details?id=157336&type=movie&region=IN",
        );
        return jsonResponse(makeMovieDetails());
      });

      render(
        <AuthProvider supabaseClient={createMockSupabase(null)}>
          <MediaDetailsView
            mediaType="movie"
            tmdbId={157336}
            initialState={{
              status: "error",
              errorMessage: "TMDB upstream timeout.",
            }}
          />
        </AuthProvider>,
      );

      expect(screen.getByText("TMDB upstream timeout.")).toBeInTheDocument();
      fireEvent.click(screen.getByRole("button", { name: "Retry" }));

      await waitFor(() => {
        expect(
          screen.getByRole("heading", { level: 1, name: "Interstellar" }),
        ).toBeInTheDocument();
      });
    });

    it("handles region switching via GET /api/tmdb/providers, empty regions, and provider error retry", async () => {
      let failUsProviders = true;
      mockFetch.mockImplementation(async (input) => {
        const url = String(input);
        if (url === "/api/tmdb/providers?id=157336&type=movie&region=US") {
          if (failUsProviders) {
            return jsonResponse(
              { error: { code: "TMDB_UPSTREAM_ERROR", message: "Provider lookup timed out." } },
              502,
            );
          }
          return jsonResponse({
            tmdbId: 157336,
            mediaType: "movie",
            region: "US",
            link: "https://www.themoviedb.org/movie/157336/watch?locale=US",
            stream: [
              {
                providerId: 15,
                providerName: "Hulu",
                logoPath: null,
                displayPriority: 1,
                categories: ["stream"],
                supportedMediaTypes: ["movie"],
              },
            ],
            rent: [],
            buy: [],
          });
        }
        if (url === "/api/tmdb/providers?id=157336&type=movie&region=JP") {
          return jsonResponse({
            tmdbId: 157336,
            mediaType: "movie",
            region: "JP",
            link: null,
            stream: [],
            rent: [],
            buy: [],
          });
        }
        throw new Error(`Unexpected fetch: ${url}`);
      });

      render(
        <AuthProvider supabaseClient={createMockSupabase(null)}>
          <MediaDetailsView
            mediaType="movie"
            tmdbId={157336}
            initialState={{ status: "ok", details: makeMovieDetails() }}
          />
        </AuthProvider>,
      );

      const regionSelect = screen.getByLabelText("Select watch provider region");
      fireEvent.change(regionSelect, { target: { value: "US" } });

      await waitFor(() => {
        expect(
          screen.getByText("Provider lookup timed out."),
        ).toBeInTheDocument();
      });

      failUsProviders = false;
      fireEvent.click(screen.getByRole("button", { name: "Retry Providers" }));

      await waitFor(() => {
        expect(screen.getByText("Hulu")).toBeInTheDocument();
        expect(screen.getByText("Stream (US)")).toBeInTheDocument();
      });

      // Switch to JP with empty providers -> safe empty state
      fireEvent.change(regionSelect, { target: { value: "JP" } });
      await waitFor(() => {
        expect(
          screen.getByText(
            "No streaming, rent, or purchase providers listed in JP for this title.",
          ),
        ).toBeInTheDocument();
      });
    });

    it("handles missing images/overview/cast gracefully and supports guest watchlist + seen persistence", async () => {
      const minimalMovie = makeMovieDetails({
        posterPath: null,
        backdropPath: null,
        overview: "",
        tagline: "",
        cast: [],
        directorsAndCreators: [],
        trailer: null,
        voteAverage: 0,
        releaseYear: null,
        releaseDate: null,
        similarTitles: [],
        recommendations: [],
        similarRecommendations: [],
      });

      render(
        <AuthProvider supabaseClient={createMockSupabase(null)}>
          <MediaDetailsView
            mediaType="movie"
            tmdbId={157336}
            initialState={{ status: "ok", details: minimalMovie }}
          />
        </AuthProvider>,
      );

      expect(
        screen.getByText("No overview available for this title."),
      ).toBeInTheDocument();
      expect(
        screen.getByText("No cast information is available for this title."),
      ).toBeInTheDocument();
      expect(
        screen.getByText("No similar titles available for this selection yet."),
      ).toBeInTheDocument();

      fireEvent.click(
        screen.getByRole("button", { name: "Add to Watchlist" }),
      );
      await waitFor(() => {
        expect(
          screen.getByRole("button", { name: "In Watchlist" }),
        ).toBeInTheDocument();
      });

      fireEvent.click(screen.getByRole("button", { name: "Mark as Seen" }));
      await waitFor(() => {
        expect(
          screen.getByRole("button", { name: "Seen (Click to Remove)" }),
        ).toBeInTheDocument();
      });

      const stored = window.localStorage.getItem(GUEST_LIBRARY_STORAGE_KEY);
      expect(stored).toContain("Interstellar");
    });

    it("persists watchlist and seen toggles through authenticated APIs", async () => {
      const apiCalls: string[] = [];
      mockFetch.mockImplementation(async (input, init) => {
        const url = String(input);
        const method = init?.method ?? "GET";
        apiCalls.push(`${method} ${url}`);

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
        if (method === "POST" && url === "/api/library/seen") {
          const body = JSON.parse(String(init?.body));
          return jsonResponse({
            item: {
              tmdbId: body.tmdbId,
              mediaType: body.mediaType,
              title: body.title,
              posterPath: body.posterPath ?? null,
              genreIds: body.genreIds ?? [],
              overview: body.overview ?? "",
              originalLanguage: body.originalLanguage ?? "en",
              voteAverage: body.voteAverage ?? 0,
              feedback: body.feedback ?? "neutral",
              watchedAt: "2026-07-01T10:00:00.000Z",
            },
          });
        }
        if (method === "DELETE" && url.startsWith("/api/library/seen")) {
          const parsedUrl = new URL(url, "http://localhost");
          return jsonResponse({
            deleted: true,
            tmdbId: Number(parsedUrl.searchParams.get("tmdbId")),
            mediaType: parsedUrl.searchParams.get("mediaType"),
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
        <AuthProvider
          supabaseClient={createMockSupabase({
            id: "auth-details-user",
            email: "details@example.com",
          })}
        >
          <MediaDetailsView
            mediaType="movie"
            tmdbId={157336}
            initialState={{ status: "ok", details: makeMovieDetails() }}
          />
        </AuthProvider>,
      );

      await waitFor(() => {
        expect(apiCalls).toContain(
          "GET /api/library/watchlist?page=1&pageSize=50",
        );
      });

      fireEvent.click(
        screen.getByRole("button", { name: "Add to Watchlist" }),
      );
      await waitFor(() => {
        expect(apiCalls).toContain("POST /api/library/watchlist");
        expect(
          screen.getByRole("button", { name: "In Watchlist" }),
        ).toBeInTheDocument();
      });

      fireEvent.click(screen.getByRole("button", { name: "Mark as Seen" }));
      await waitFor(() => {
        expect(apiCalls).toContain("POST /api/library/seen");
        expect(
          screen.getByRole("button", { name: "Seen (Click to Remove)" }),
        ).toBeInTheDocument();
      });

      fireEvent.click(
        screen.getByRole("button", { name: "Seen (Click to Remove)" }),
      );
      await waitFor(() => {
        expect(apiCalls).toContain(
          "DELETE /api/library/seen?tmdbId=157336&mediaType=movie",
        );
        expect(
          screen.getByRole("button", { name: "Mark as Seen" }),
        ).toBeInTheDocument();
      });
    });
  });
});
