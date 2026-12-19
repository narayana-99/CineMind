import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ServerSecretMissingError } from "@/lib/env.server";
import {
  discoverMedia,
  discoverMovies,
  discoverTv,
  getAiringTodayTv,
  getMovieDetails,
  getMovieRecommendations,
  getNowPlayingMovies,
  getOnTheAirTv,
  getPopularMovies,
  getPopularTv,
  getSimilarMovies,
  getSimilarTv,
  getTopRatedMovies,
  getTopRatedTv,
  getTrendingMovies,
  getTrendingTv,
  getTvDetails,
  getTvRecommendations,
  getUpcomingMovies,
} from "@/lib/tmdb/catalog";
import {
  TmdbInvalidCredentialsError,
  TmdbNotFoundError,
  TmdbValidationError,
} from "@/lib/tmdb/client";
import type { DiscoveryFilters } from "@/types/media";

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeMovieRaw(overrides: Record<string, unknown> = {}) {
  return {
    id: 27205,
    title: "Inception",
    original_title: "Inception",
    overview: "Dream heist.",
    poster_path: "/poster.jpg",
    backdrop_path: "/backdrop.jpg",
    release_date: "2010-07-16",
    genre_ids: [28, 878],
    original_language: "en",
    vote_average: 8.4,
    vote_count: 35000,
    popularity: 120.5,
    ...overrides,
  };
}

function makeTvRaw(overrides: Record<string, unknown> = {}) {
  return {
    id: 1396,
    name: "Breaking Bad",
    original_name: "Breaking Bad",
    overview: "Chemistry teacher turns manufacturer.",
    poster_path: "/bb.jpg",
    backdrop_path: null,
    first_air_date: "2008-01-20",
    genre_ids: [18, 80],
    original_language: "en",
    vote_average: 8.9,
    vote_count: 14000,
    popularity: 250.2,
    ...overrides,
  };
}

const baseFilters: DiscoveryFilters = {
  mediaType: "all",
  genreIds: [28, 878],
  genreMode: "and",
  language: "en",
  yearFrom: 2010,
  yearTo: 2024,
  minRating: 7.5,
  providerId: 8,
  region: "IN",
};

describe("Phase 3.2.2 TMDB Movie & TV Catalog Endpoints", () => {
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

  describe("Movie Endpoints & Normalization", () => {
    it("fetches popular, trending, top-rated, upcoming, now-playing, similar, and recommendations", async () => {
      mockFetch.mockImplementation(async () =>
        jsonResponse({
          page: 2,
          total_pages: 10,
          total_results: 200,
          results: [
            makeMovieRaw(),
            // Duplicate ID should be deduplicated
            makeMovieRaw(),
            // Missing optional metadata handled safely
            makeMovieRaw({
              id: 999,
              title: "No Metadata Movie",
              poster_path: null,
              backdrop_path: null,
              release_date: "",
              genre_ids: undefined,
            }),
          ],
        }),
      );

      const popular = await getPopularMovies(2, "IN");
      expect(popular.page).toBe(2);
      expect(popular.totalPages).toBe(10);
      expect(popular.results).toHaveLength(2);
      expect(popular.results[1]).toMatchObject({
        tmdbId: 999,
        posterPath: null,
        backdropPath: null,
        releaseDate: null,
        releaseYear: null,
        genreIds: [],
      });

      await getTrendingMovies("day", 1);
      await getTopRatedMovies(1, "US");
      await getUpcomingMovies(1, "IN");
      await getNowPlayingMovies(1, "GB");
      await getSimilarMovies(27205, 1);
      await getMovieRecommendations(27205, 1);

      const calledUrls = mockFetch.mock.calls.map((c) => String(c[0]));
      expect(calledUrls[0]).toContain("/movie/popular?page=2&region=IN");
      expect(calledUrls[1]).toContain("/trending/movie/day?page=1");
      expect(calledUrls[2]).toContain("/movie/top_rated?page=1&region=US");
      expect(calledUrls[3]).toContain("/movie/upcoming?page=1&region=IN");
      expect(calledUrls[4]).toContain("/movie/now_playing?page=1&region=GB");
      expect(calledUrls[5]).toContain("/movie/27205/similar?page=1");
      expect(calledUrls[6]).toContain("/movie/27205/recommendations?page=1");
    });

    it("normalizes movie details with official YouTube trailer priority, regional OTT, and credits", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({
          id: 27205,
          title: "Inception",
          original_title: "Inception",
          overview: "Dream heist.",
          tagline: "Your mind is the scene of the crime.",
          poster_path: "/poster.jpg",
          backdrop_path: "/backdrop.jpg",
          release_date: "2010-07-16",
          runtime: 148,
          status: "Released",
          genres: [
            { id: 28, name: "Action" },
            { id: 878, name: "Science Fiction" },
          ],
          original_language: "en",
          vote_average: 8.4,
          vote_count: 35000,
          popularity: 120.5,
          videos: {
            results: [
              {
                id: "v-bad",
                key: "bad/key?evil=1",
                name: "Malicious Key",
                site: "YouTube",
                type: "Trailer",
                official: true,
              },
              {
                id: "v-teaser",
                key: "abcDEF_1234",
                name: "Teaser",
                site: "YouTube",
                type: "Teaser",
                official: true,
              },
              {
                id: "v-official",
                key: "YoHD9XEInc0",
                name: "Official Trailer",
                site: "YouTube",
                type: "Trailer",
                official: true,
              },
            ],
          },
          credits: {
            cast: [
              {
                id: 1,
                name: "Leonardo DiCaprio",
                character: "Cobb",
                profile_path: "/leo.jpg",
                order: 0,
              },
            ],
            crew: [
              {
                id: 2,
                name: "Christopher Nolan",
                job: "Director",
                department: "Directing",
              },
            ],
          },
          "watch/providers": {
            results: {
              IN: {
                link: "https://www.themoviedb.org/movie/27205/watch?locale=IN",
                flatrate: [
                  {
                    provider_id: 8,
                    provider_name: "Netflix",
                    logo_path: "/netflix.jpg",
                    display_priority: 1,
                  },
                ],
                rent: [],
                buy: [],
              },
            },
          },
          recommendations: {
            page: 1,
            total_pages: 1,
            total_results: 1,
            results: [makeMovieRaw({ id: 157336, title: "Interstellar" })],
          },
        }),
      );

      const details = await getMovieDetails(27205, "IN");

      expect(details.tmdbId).toBe(27205);
      expect(details.runtimeMinutes).toBe(148);
      expect(details.directorsAndCreators).toEqual(["Christopher Nolan"]);
      expect(details.trailer).toEqual({
        key: "YoHD9XEInc0",
        name: "Official Trailer",
        embedUrl:
          "https://www.youtube-nocookie.com/embed/YoHD9XEInc0?rel=0&modestbranding=1",
        official: true,
        videoType: "Trailer",
      });
      expect(details.watchProviders.stream[0]?.providerName).toBe("Netflix");
      expect(details.similarRecommendations[0]?.title).toBe("Interstellar");
    });
  });

  describe("TV Endpoints & Normalization", () => {
    it("fetches popular, trending, top-rated, airing-today, on-the-air, details, similar, and recommendations", async () => {
      mockFetch.mockImplementation(async (input) => {
        const url = String(input);
        if (url.includes("/tv/1396?")) {
          return jsonResponse({
            id: 1396,
            name: "Breaking Bad",
            original_name: "Breaking Bad",
            overview: "Chemistry.",
            poster_path: "/bb.jpg",
            backdrop_path: null,
            first_air_date: "2008-01-20",
            episode_run_time: [47],
            number_of_seasons: 5,
            number_of_episodes: 62,
            genres: [{ id: 18, name: "Drama" }],
            original_language: "en",
            vote_average: 8.9,
            vote_count: 14000,
            popularity: 250,
            created_by: [{ id: 66633, name: "Vince Gilligan" }],
          });
        }
        return jsonResponse({
          page: 1,
          total_pages: 5,
          total_results: 100,
          results: [makeTvRaw()],
        });
      });

      const pop = await getPopularTv(1);
      expect(pop.results[0]?.mediaType).toBe("tv");

      await getTrendingTv("week", 1);
      await getTopRatedTv(1);
      await getAiringTodayTv(1);
      await getOnTheAirTv(1);
      await getSimilarTv(1396, 1);
      await getTvRecommendations(1396, 1);
      const tvDetails = await getTvDetails(1396, "US");
      expect(tvDetails.directorsAndCreators).toEqual(["Vince Gilligan"]);
      expect(tvDetails.numberOfSeasons).toBe(5);
      expect(tvDetails.watchProviders.stream).toEqual([]);

      const calledUrls = mockFetch.mock.calls.map((c) => String(c[0]));
      expect(calledUrls[0]).toContain("/tv/popular?page=1");
      expect(calledUrls[1]).toContain("/trending/tv/week?page=1");
      expect(calledUrls[2]).toContain("/tv/top_rated?page=1");
      expect(calledUrls[3]).toContain("/tv/airing_today?page=1");
      expect(calledUrls[4]).toContain("/tv/on_the_air?page=1");
      expect(calledUrls[5]).toContain("/tv/1396/similar?page=1");
      expect(calledUrls[6]).toContain("/tv/1396/recommendations?page=1");
    });

    it("ranks top-rated movies and TV using Bayesian quality shrinkage so low-vote outliers cannot outrank established titles", async () => {
      mockFetch.mockImplementation(async (input) => {
        const url = String(input);
        if (url.includes("/movie/top_rated")) {
          return jsonResponse({
            page: 1,
            total_pages: 1,
            total_results: 2,
            results: [
              makeMovieRaw({
                id: 1,
                title: "Low Vote 10.0 Outlier",
                vote_average: 10.0,
                vote_count: 2,
                popularity: 20,
              }),
              makeMovieRaw({
                id: 2,
                title: "Established Masterpiece",
                vote_average: 8.7,
                vote_count: 15_000,
                popularity: 95,
              }),
            ],
          });
        }
        return jsonResponse({
          page: 1,
          total_pages: 1,
          total_results: 2,
          results: [
            makeTvRaw({
              id: 10,
              name: "Low Vote TV Outlier",
              vote_average: 9.9,
              vote_count: 3,
              popularity: 10,
            }),
            makeTvRaw({
              id: 20,
              name: "Acclaimed Series",
              vote_average: 8.8,
              vote_count: 12_000,
              popularity: 110,
            }),
          ],
        });
      });

      const topMovies = await getTopRatedMovies(1, "US");
      expect(topMovies.results.map((m) => m.title)).toEqual([
        "Established Masterpiece",
        "Low Vote 10.0 Outlier",
      ]);

      const topTv = await getTopRatedTv(1);
      expect(topTv.results.map((t) => t.title)).toEqual([
        "Acclaimed Series",
        "Low Vote TV Outlier",
      ]);
    });

    it("excludes Talk/News/Soap TV by default, supports includeTalkNewsSoap, and excludes unreleased titles from Popular lists without dropping unknown dates", async () => {
      mockFetch.mockImplementation(async (input) => {
        const url = String(input);
        if (url.includes("/movie/popular")) {
          return jsonResponse({
            page: 1,
            total_pages: 1,
            total_results: 3,
            results: [
              makeMovieRaw({
                id: 101,
                title: "Released Popular Movie",
                release_date: "2024-05-01",
              }),
              makeMovieRaw({
                id: 102,
                title: "Future Unreleased Movie",
                release_date: "2099-12-01",
              }),
              makeMovieRaw({
                id: 103,
                title: "Unknown Date Movie",
                release_date: "",
              }),
            ],
          });
        }
        return jsonResponse({
          page: 1,
          total_pages: 1,
          total_results: 3,
          results: [
            makeTvRaw({
              id: 201,
              name: "Prestige Drama",
              genre_ids: [18],
              first_air_date: "2023-03-10",
            }),
            makeTvRaw({
              id: 202,
              name: "Late Night Talk Show",
              genre_ids: [10767],
              first_air_date: "2020-01-01",
            }),
            makeTvRaw({
              id: 203,
              name: "Upcoming TV Series",
              genre_ids: [10765],
              first_air_date: "2099-07-01",
            }),
          ],
        });
      });

      const popMovies = await getPopularMovies(1, "US");
      expect(popMovies.results.map((m) => m.title)).toEqual([
        "Released Popular Movie",
        "Unknown Date Movie",
      ]);

      const popTvDefault = await getPopularTv(1);
      expect(popTvDefault.results.map((t) => t.title)).toEqual([
        "Prestige Drama",
      ]);

      const popTvWithTalk = await getPopularTv(1, { includeTalkNewsSoap: true });
      expect(popTvWithTalk.results.map((t) => t.title)).toEqual([
        "Prestige Drama",
        "Late Night Talk Show",
      ]);

      const topTvDefault = await getTopRatedTv(1);
      expect(topTvDefault.results.map((t) => t.tmdbId)).not.toContain(202);

      const topTvWithTalk = await getTopRatedTv(1, { includeTalkNewsSoap: true });
      expect(topTvWithTalk.results.map((t) => t.tmdbId)).toContain(202);
    });
  });

  describe("Discovery Filters & Deterministic Combined Discovery", () => {
    it("translates movie and TV discovery filters into TMDB query parameters", async () => {
      mockFetch
        .mockResolvedValueOnce(
          jsonResponse({
            page: 1,
            total_pages: 3,
            total_results: 60,
            results: [makeMovieRaw()],
          }),
        )
        .mockResolvedValueOnce(
          jsonResponse({
            page: 1,
            total_pages: 4,
            total_results: 80,
            results: [makeTvRaw()],
          }),
        );

      await discoverMovies({ ...baseFilters, mediaType: "movie" }, 1);
      await discoverTv(
        { ...baseFilters, mediaType: "tv", genreMode: "or", providerId: null },
        2,
      );

      const movieUrl = String(mockFetch.mock.calls[0]?.[0]);
      expect(movieUrl).toContain("/discover/movie");
      expect(movieUrl).toContain("with_genres=28%2C878");
      expect(movieUrl).toContain("with_original_language=en");
      expect(movieUrl).toContain("primary_release_date.gte=2010-01-01");
      expect(movieUrl).toContain("primary_release_date.lte=2024-12-31");
      expect(movieUrl).toContain("vote_average.gte=7.5");
      expect(movieUrl).toContain("with_watch_providers=8");
      expect(movieUrl).toContain("watch_region=IN");

      const tvUrl = String(mockFetch.mock.calls[1]?.[0]);
      expect(tvUrl).toContain("/discover/tv");
      expect(tvUrl).toContain("page=2");
      expect(tvUrl).toContain("with_genres=28%7C878");
      expect(tvUrl).toContain("first_air_date.gte=2010-01-01");
      expect(tvUrl).not.toContain("with_watch_providers");
    });

    it("combines movie and TV discovery deterministically with pagination metadata", async () => {
      mockFetch.mockImplementation(async (input) => {
        const url = String(input);
        if (url.includes("/discover/movie")) {
          return jsonResponse({
            page: 1,
            total_pages: 4,
            total_results: 80,
            results: [
              makeMovieRaw({ id: 10, title: "Movie Low", popularity: 50 }),
              makeMovieRaw({ id: 20, title: "Movie Tie", popularity: 200, vote_average: 8.0 }),
            ],
          });
        }
        return jsonResponse({
          page: 1,
          total_pages: 7,
          total_results: 140,
          results: [
            makeTvRaw({ id: 30, name: "TV High", popularity: 300 }),
            makeTvRaw({ id: 15, name: "TV Tie Better Rating", popularity: 200, vote_average: 8.7 }),
          ],
        });
      });

      const merged = await discoverMedia(baseFilters, 1);

      expect(merged.page).toBe(1);
      expect(merged.totalPages).toBe(7);
      expect(merged.totalResults).toBe(220);
      expect(merged.results.map((r) => `${r.mediaType}:${r.tmdbId}`)).toEqual([
        "tv:30",
        "tv:15",
        "movie:20",
        "movie:10",
      ]);
    });

    it("rejects invalid pages, IDs, and inverted year ranges before fetching", async () => {
      await expect(getPopularMovies(0)).rejects.toThrow(TmdbValidationError);
      await expect(getPopularMovies(501)).rejects.toThrow(TmdbValidationError);
      await expect(getMovieDetails(-1)).rejects.toThrow(TmdbValidationError);
      await expect(
        discoverMedia({ ...baseFilters, yearFrom: 2024, yearTo: 2020 }, 1),
      ).rejects.toThrow(TmdbValidationError);
      expect(mockFetch).not.toHaveBeenCalled();
    });

    it("propagates missing credentials, invalid credentials, and 404 errors", async () => {
      delete process.env.TMDB_READ_ACCESS_TOKEN;
      await expect(getPopularMovies(1)).rejects.toThrow(
        ServerSecretMissingError,
      );

      process.env.TMDB_READ_ACCESS_TOKEN = "bad-token";
      mockFetch.mockResolvedValueOnce(new Response("{}", { status: 401 }));
      await expect(getPopularTv(1)).rejects.toThrow(
        TmdbInvalidCredentialsError,
      );

      mockFetch.mockResolvedValueOnce(new Response("{}", { status: 404 }));
      await expect(getTvDetails(99999999, "IN")).rejects.toThrow(
        TmdbNotFoundError,
      );
    });
  });
});
