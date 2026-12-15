import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ServerSecretMissingError } from "@/lib/env.server";
import {
  TmdbInvalidCredentialsError,
  TmdbRateLimitError,
  TmdbValidationError,
} from "@/lib/tmdb/client";
import {
  isValidYouTubeKey,
  normalizeCredits,
  normalizeDetailsWatchProviders,
  normalizeMediaDetails,
  normalizeMovieItem,
  normalizeMultiSearchItem,
  normalizeRecommendations,
  normalizeSimilarTitles,
  normalizeTvItem,
  parseReleaseYear,
  selectBestYouTubeTrailer,
} from "@/lib/tmdb/normalizers";
import { searchMovies, searchMulti, searchTv } from "@/lib/tmdb/search";
import type { TmdbDetailsRaw } from "@/types/media";

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("Phase 3.2.3 TMDB Search & Normalization", () => {
  const originalEnv = { ...process.env };
  const originalFetch = global.fetch;
  const mockFetch = vi.fn<typeof fetch>();

  beforeEach(() => {
    vi.clearAllMocks();
    process.env.TMDB_READ_ACCESS_TOKEN = "tmdb-test-token";
    global.fetch = mockFetch;
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    global.fetch = originalFetch;
  });

  describe("Search Endpoints", () => {
    it("executes movie search with trimmed query, no-store cache, and pagination metadata", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({
          page: 2,
          total_pages: 6,
          total_results: 115,
          results: [
            {
              id: 157336,
              title: "Interstellar",
              original_title: "Interstellar",
              overview: "Space exploration.",
              poster_path: "/interstellar.jpg",
              backdrop_path: "/bg.jpg",
              release_date: "2014-11-05",
              genre_ids: [12, 18, 878],
              original_language: "en",
              vote_average: 8.4,
              vote_count: 34000,
              popularity: 180,
            },
          ],
        }),
      );

      const res = await searchMovies("  Interstellar  ", 2);

      expect(res.page).toBe(2);
      expect(res.totalPages).toBe(6);
      expect(res.totalResults).toBe(115);
      expect(res.results[0]).toMatchObject({
        tmdbId: 157336,
        mediaType: "movie",
        title: "Interstellar",
        releaseYear: 2014,
        genreIds: [12, 18, 878],
      });

      const [url, init] = mockFetch.mock.calls[0] ?? [];
      expect(String(url)).toContain("/search/movie");
      expect(String(url)).toContain("query=Interstellar");
      expect(String(url)).toContain("page=2");
      expect(init?.cache).toBe("no-store");
    });

    it("executes TV search and clamps out-of-range page numbers", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({
          page: 500,
          total_pages: 500,
          total_results: 10000,
          results: [
            {
              id: 70523,
              name: "Dark",
              original_name: "Dark",
              overview: "Time travel mystery.",
              poster_path: "/dark.jpg",
              backdrop_path: null,
              first_air_date: "2017-12-01",
              genre_ids: [80, 18, 9648, 10765],
              original_language: "de",
              vote_average: 8.4,
              vote_count: 6500,
              popularity: 95,
            },
          ],
        }),
      );

      const res = await searchTv("Dark", 999);
      expect(res.page).toBe(500);
      expect(res.results[0]).toMatchObject({
        tmdbId: 70523,
        mediaType: "tv",
        originalLanguage: "de",
        genreIds: [80, 18, 9648, 10765],
      });

      const [url, init] = mockFetch.mock.calls[0] ?? [];
      expect(String(url)).toContain("page=500");
      expect(init?.cache).toBe("no-store");

      mockFetch.mockResolvedValueOnce(
        jsonResponse({ page: 1, total_pages: 1, total_results: 0, results: [] }),
      );
      await searchTv("Dark", -3);
      expect(String(mockFetch.mock.calls[1]?.[0])).toContain("page=1");
    });

    it("normalizes movie, tv, and person entries in multi-search while preserving pagination", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({
          page: 1,
          total_pages: 3,
          total_results: 42,
          results: [
            {
              id: 27205,
              media_type: "movie",
              title: "Inception",
              overview: "Dream heist.",
              poster_path: "/inc.jpg",
              release_date: "2010-07-16",
              vote_average: 8.4,
            },
            {
              id: 1399,
              media_type: "tv",
              name: "Game of Thrones",
              overview: "Seven Kingdoms.",
              poster_path: "/got.jpg",
              first_air_date: "2011-04-17",
              vote_average: 8.5,
            },
            {
              id: 525,
              media_type: "person",
              name: "Christopher Nolan",
              profile_path: "/nolan.jpg",
              known_for_department: "Directing",
            },
            // Duplicate movie should be deduplicated
            {
              id: 27205,
              media_type: "movie",
              title: "Inception",
            },
          ],
        }),
      );

      const res = await searchMulti("Nolan", 1);

      expect(res.totalPages).toBe(3);
      expect(res.totalResults).toBe(42);
      expect(res.results).toHaveLength(3);
      expect(res.results[0]).toMatchObject({
        id: 27205,
        resultType: "movie",
        releaseYear: 2010,
      });
      expect(res.results[1]).toMatchObject({
        id: 1399,
        resultType: "tv",
        releaseYear: 2011,
      });
      expect(res.results[2]).toEqual({
        id: 525,
        resultType: "person",
        title: "Christopher Nolan",
        subtitle: "Directing",
        posterOrProfilePath: "/nolan.jpg",
        releaseYear: null,
        voteAverage: null,
        knownForDepartment: "Directing",
      });

      const [, init] = mockFetch.mock.calls[0] ?? [];
      expect(init?.cache).toBe("no-store");
    });

    it("rejects empty, whitespace, overlong queries and non-integer pages without fetching", async () => {
      await expect(searchMovies("")).rejects.toThrow(TmdbValidationError);
      await expect(searchTv("    ")).rejects.toThrow(TmdbValidationError);
      await expect(searchMulti("a".repeat(201))).rejects.toThrow(
        TmdbValidationError,
      );
      await expect(searchMovies("Dune", 1.5)).rejects.toThrow(
        TmdbValidationError,
      );
      await expect(searchMovies("Dune", Number.NaN)).rejects.toThrow(
        TmdbValidationError,
      );

      expect(mockFetch).not.toHaveBeenCalled();
    });

    it("propagates missing credentials, invalid credentials, and rate limit errors", async () => {
      delete process.env.TMDB_READ_ACCESS_TOKEN;
      await expect(searchMovies("Dune")).rejects.toThrow(
        ServerSecretMissingError,
      );

      process.env.TMDB_READ_ACCESS_TOKEN = "bad-token";
      mockFetch.mockResolvedValueOnce(new Response("{}", { status: 401 }));
      await expect(searchTv("Dark")).rejects.toThrow(
        TmdbInvalidCredentialsError,
      );

      mockFetch.mockResolvedValue(new Response("{}", { status: 429 }));
      await expect(searchMulti("Nolan")).rejects.toThrow(TmdbRateLimitError);
    });
  });

  describe("Pure Normalizers", () => {
    it("handles missing metadata safely without fabricating placeholder values", () => {
      expect(parseReleaseYear(undefined)).toBeNull();
      expect(parseReleaseYear("bad-date")).toBeNull();
      expect(parseReleaseYear("2023-05-01")).toBe(2023);

      const sparseMovie = normalizeMovieItem({
        id: 101,
        title: "",
        original_title: "",
        overview: "",
        poster_path: null,
        backdrop_path: null,
        release_date: "",
        original_language: "",
        vote_average: Number.NaN,
        vote_count: -10,
        popularity: -5,
      });

      expect(sparseMovie).toEqual({
        tmdbId: 101,
        mediaType: "movie",
        title: "",
        originalTitle: "",
        overview: "",
        posterPath: null,
        backdropPath: null,
        releaseDate: null,
        releaseYear: null,
        genreIds: [],
        originalLanguage: "",
        voteAverage: 0,
        voteCount: 0,
        popularity: 0,
      });

      const sparseTv = normalizeTvItem({
        id: 202,
        name: "",
        original_name: "",
        overview: "",
        poster_path: null,
        backdrop_path: null,
        original_language: "",
        vote_average: 0,
        vote_count: 0,
        popularity: 0,
      });
      expect(sparseTv.releaseYear).toBeNull();
      expect(sparseTv.posterPath).toBeNull();

      expect(
        normalizeMultiSearchItem({
          id: 99,
          media_type: "unknown" as never,
        }),
      ).toBeNull();
    });

    it("validates YouTube keys and respects trailer selection priority", () => {
      expect(isValidYouTubeKey("YoHD9XEInc0")).toBe(true);
      expect(isValidYouTubeKey("bad/key?x=1")).toBe(false);
      expect(isValidYouTubeKey("abc")).toBe(false);

      // Ignores Vimeo & invalid keys; falls back Trailer > Official Teaser > Clip
      const teaserOnly = selectBestYouTubeTrailer({
        results: [
          {
            id: "1",
            key: "invalid/key",
            name: "Invalid",
            site: "YouTube",
            type: "Trailer",
            official: true,
          },
          {
            id: "2",
            key: "vimeo12345",
            name: "Vimeo Trailer",
            site: "Vimeo",
            type: "Trailer",
            official: true,
          },
          {
            id: "3",
            key: "clipKey_1",
            name: "Clip",
            site: "YouTube",
            type: "Clip",
            official: false,
          },
          {
            id: "4",
            key: "teaser_123",
            name: "Official Teaser",
            site: "YouTube",
            type: "Teaser",
            official: true,
          },
        ],
      });

      expect(teaserOnly).toEqual({
        key: "teaser_123",
        name: "Official Teaser",
        embedUrl:
          "https://www.youtube-nocookie.com/embed/teaser_123?rel=0&modestbranding=1",
        official: true,
        videoType: "Teaser",
      });

      // Prefers official Trailer over unofficial Trailer
      const trailerWinner = selectBestYouTubeTrailer({
        results: [
          {
            id: "1",
            key: "unofficial1",
            name: "Fan Trailer",
            site: "YouTube",
            type: "Trailer",
            official: false,
          },
          {
            id: "2",
            key: "official_99",
            name: "Official Trailer",
            site: "YouTube",
            type: "Trailer",
            official: true,
          },
        ],
      });
      expect(trailerWinner?.key).toBe("official_99");
      expect(trailerWinner?.official).toBe(true);
    });

    it("normalizes credits, watch providers, and keeps similar titles distinguishable from recommendations", () => {
      const credits = normalizeCredits(
        {
          cast: [
            {
              id: 2,
              name: "Actor B",
              character: "Role B",
              profile_path: null,
              order: 2,
            },
            {
              id: 1,
              name: "Actor A",
              character: "Role A",
              profile_path: "/a.jpg",
              order: 0,
            },
          ],
          crew: [
            {
              id: 10,
              name: "Director X",
              job: "Director",
              department: "Directing",
            },
            {
              id: 11,
              name: "Director X",
              job: "Director",
              department: "Directing",
            },
            {
              id: 12,
              name: "Editor Y",
              job: "Editor",
              department: "Editing",
            },
          ],
        },
        undefined,
        "movie",
      );

      expect(credits.cast.map((c) => c.name)).toEqual(["Actor A", "Actor B"]);
      expect(credits.directorsAndCreators).toEqual(["Director X"]);
      expect(credits.crew).toHaveLength(3);

      const providers = normalizeDetailsWatchProviders(
        {
          results: {
            IN: {
              link: "https://tmdb.org/watch/IN",
              flatrate: [
                {
                  provider_id: 8,
                  provider_name: "Netflix",
                  logo_path: "/nf.jpg",
                  display_priorities: { IN: 1 },
                },
              ],
              rent: [
                {
                  provider_id: 2,
                  provider_name: "Apple TV",
                  logo_path: "/apple.jpg",
                },
              ],
            },
          },
        },
        "movie",
        "IN",
      );
      expect(providers.stream[0]?.providerName).toBe("Netflix");
      expect(providers.rent[0]?.providerName).toBe("Apple TV");
      expect(providers.buy).toEqual([]);

      const rawDetails: TmdbDetailsRaw = {
        id: 27205,
        title: "Inception",
        overview: "Dreams.",
        poster_path: "/p.jpg",
        backdrop_path: null,
        release_date: "2010-07-16",
        genres: [{ id: 878, name: "Science Fiction" }],
        original_language: "en",
        vote_average: 8.4,
        vote_count: 30000,
        popularity: 100,
        similar: {
          page: 1,
          total_pages: 1,
          total_results: 1,
          results: [
            {
              id: 11324,
              title: "Shutter Island",
              original_title: "Shutter Island",
              overview: "Mystery island.",
              poster_path: null,
              backdrop_path: null,
              release_date: "2010-02-14",
              genre_ids: [18, 53],
              original_language: "en",
              vote_average: 8.2,
              vote_count: 23000,
              popularity: 70,
            },
          ],
        },
        recommendations: {
          page: 1,
          total_pages: 1,
          total_results: 1,
          results: [
            {
              id: 157336,
              title: "Interstellar",
              original_title: "Interstellar",
              overview: "Space.",
              poster_path: null,
              backdrop_path: null,
              release_date: "2014-11-05",
              genre_ids: [878, 18],
              original_language: "en",
              vote_average: 8.4,
              vote_count: 34000,
              popularity: 180,
            },
          ],
        },
      };

      const details = normalizeMediaDetails(rawDetails, "movie", "IN");
      expect(details.similarTitles.map((m) => m.title)).toEqual([
        "Shutter Island",
      ]);
      expect(details.recommendations.map((m) => m.title)).toEqual([
        "Interstellar",
      ]);
      expect(details.similarRecommendations.map((m) => m.title)).toEqual([
        "Interstellar",
        "Shutter Island",
      ]);

      expect(
        normalizeSimilarTitles(rawDetails.similar, "movie")[0]?.tmdbId,
      ).toBe(11324);
      expect(
        normalizeRecommendations(rawDetails.recommendations, "movie")[0]?.tmdbId,
      ).toBe(157336);
    });
  });
});
