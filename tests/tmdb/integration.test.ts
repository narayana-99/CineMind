import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { getEnvStatus } from "@/lib/env.server";
import {
  discoverMedia,
  getMovieDetails,
  getTvDetails,
} from "@/lib/tmdb/catalog";
import {
  getGenreLabelById,
  resolveGenresForMediaType,
} from "@/lib/tmdb/genre-map";
import { getUnifiedGenres } from "@/lib/tmdb/genres";
import {
  getMediaWatchProviders,
  getUnifiedWatchProviders,
  isProviderAvailableInRegion,
  reconcileProviderSelectionForRegion,
} from "@/lib/tmdb/providers";
import { searchMovies, searchMulti } from "@/lib/tmdb/search";
import type { DiscoveryFilters } from "@/types/media";

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("Phase 3.2.6 Complete TMDB Cross-Module Integration", () => {
  const originalEnv = { ...process.env };
  const originalFetch = global.fetch;
  const mockFetch = vi.fn<typeof fetch>();

  beforeEach(() => {
    vi.clearAllMocks();
    process.env.TMDB_READ_ACCESS_TOKEN = "tmdb-integration-token";
    global.fetch = mockFetch;
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    global.fetch = originalFetch;
  });

  it("integrates genres API, canonical cross-media mapping, and movie/TV discovery", async () => {
    mockFetch.mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/genre/movie/list")) {
        return jsonResponse({
          genres: [
            { id: 878, name: "Science Fiction" },
            { id: 14, name: "Fantasy" },
          ],
        });
      }
      if (url.includes("/genre/tv/list")) {
        return jsonResponse({
          genres: [{ id: 10765, name: "Sci-Fi & Fantasy" }],
        });
      }
      if (url.includes("/discover/movie")) {
        return jsonResponse({
          page: 1,
          total_pages: 1,
          total_results: 1,
          results: [
            {
              id: 27205,
              title: "Inception",
              original_title: "Inception",
              overview: "Dreams.",
              poster_path: null,
              backdrop_path: null,
              release_date: "2010-07-16",
              genre_ids: [878],
              original_language: "en",
              vote_average: 8.4,
              vote_count: 35000,
              popularity: 120,
            },
          ],
        });
      }
      return jsonResponse({
        page: 1,
        total_pages: 1,
        total_results: 1,
        results: [
          {
            id: 70523,
            name: "Dark",
            original_name: "Dark",
            overview: "Time travel.",
            poster_path: null,
            backdrop_path: null,
            first_air_date: "2017-12-01",
            genre_ids: [10765],
            original_language: "de",
            vote_average: 8.4,
            vote_count: 6500,
            popularity: 140,
          },
        ],
      });
    });

    const unifiedGenres = await getUnifiedGenres("en-US");
    expect(getGenreLabelById(878, unifiedGenres)).toBe("Science Fiction");
    expect(getGenreLabelById(10765, unifiedGenres)).toBe("Sci-Fi & Fantasy");

    // Resolve Movie Sci-Fi (878) across Movie + TV endpoints
    const resolved = resolveGenresForMediaType([878], "all", "and");
    expect(resolved.movie?.mappedIds).toEqual([878]);
    expect(resolved.tv?.mappedIds).toEqual([10765]);

    const baseFilters: DiscoveryFilters = {
      mediaType: "all",
      genreIds: resolved.movie?.mappedIds ?? [],
      genreMode: "and",
      language: "all",
      yearFrom: null,
      yearTo: null,
      minRating: null,
      providerId: null,
      region: "IN",
    };

    const discovered = await discoverMedia(baseFilters, 1);
    expect(discovered.results.map((r) => `${r.mediaType}:${r.tmdbId}`)).toEqual(
      ["tv:70523", "movie:27205"],
    );
  });

  it("integrates provider catalogs with per-title availability and region switching", async () => {
    mockFetch.mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/watch/providers/movie?watch_region=IN")) {
        return jsonResponse({
          results: [
            {
              provider_id: 2336,
              provider_name: "JioHotstar",
              logo_path: "/jio.jpg",
              display_priority: 2,
            },
          ],
        });
      }
      if (url.includes("/watch/providers/tv?watch_region=IN")) {
        return jsonResponse({
          results: [
            {
              provider_id: 8,
              provider_name: "Netflix",
              logo_path: "/nf.jpg",
              display_priority: 1,
            },
          ],
        });
      }
      if (url.includes("watch_region=US")) {
        return jsonResponse({
          results: [
            {
              provider_id: 15,
              provider_name: "Hulu",
              logo_path: "/hulu.jpg",
              display_priority: 1,
            },
          ],
        });
      }
      return jsonResponse({
        id: 27205,
        results: {
          IN: {
            link: "https://www.themoviedb.org/movie/27205/watch?locale=IN",
            flatrate: [
              {
                provider_id: 2336,
                provider_name: "JioHotstar",
                logo_path: "/jio.jpg",
                display_priority: 2,
              },
            ],
          },
        },
      });
    });

    const indiaCatalog = await getUnifiedWatchProviders("IN");
    const titleAvailability = await getMediaWatchProviders(
      "movie",
      27205,
      "IN",
    );

    expect(isProviderAvailableInRegion(2336, indiaCatalog)).toBe(true);
    expect(isProviderAvailableInRegion(2336, titleAvailability)).toBe(true);

    // Switch region from IN -> US where JioHotstar (2336) is unavailable
    const usCatalog = await getUnifiedWatchProviders("US");
    expect(reconcileProviderSelectionForRegion(2336, usCatalog)).toBeNull();
  });

  it("handles nullable sparse TMDB detail fields and empty search results gracefully", async () => {
    mockFetch
      .mockResolvedValueOnce(
        jsonResponse({
          id: 555,
          title: "Sparse Indie Movie",
          overview: null,
          poster_path: null,
          backdrop_path: null,
          release_date: "",
          original_language: null,
          vote_average: null,
          vote_count: null,
          popularity: null,
          videos: { results: [] },
          credits: { cast: [], crew: [] },
          similar: { page: 1, total_pages: 0, total_results: 0, results: [] },
          recommendations: {
            page: 1,
            total_pages: 0,
            total_results: 0,
            results: [],
          },
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          id: 666,
          name: "Sparse TV Show",
          overview: null,
          poster_path: null,
          backdrop_path: null,
          first_air_date: "",
          original_language: null,
          vote_average: null,
          vote_count: null,
          popularity: null,
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          page: 1,
          total_pages: 0,
          total_results: 0,
          results: [],
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          page: 1,
          total_pages: 0,
          total_results: 0,
          results: [],
        }),
      );

    const movieDetails = await getMovieDetails(555, "IN");
    expect(movieDetails.title).toBe("Sparse Indie Movie");
    expect(movieDetails.overview).toBe("");
    expect(movieDetails.voteAverage).toBe(0);
    expect(movieDetails.releaseYear).toBeNull();
    expect(movieDetails.trailer).toBeNull();

    const tvDetails = await getTvDetails(666, "IN");
    expect(tvDetails.title).toBe("Sparse TV Show");
    expect(tvDetails.similarTitles).toEqual([]);
    expect(tvDetails.recommendations).toEqual([]);

    const emptyMovies = await searchMovies("nonexistent-title-xyz", 1);
    const emptyMulti = await searchMulti("nonexistent-title-xyz", 1);
    expect(emptyMovies.results).toEqual([]);
    expect(emptyMovies.totalResults).toBe(0);
    expect(emptyMulti.results).toEqual([]);
    expect(emptyMulti.totalResults).toBe(0);
  });

  it("verifies Phase 3.1 env status reports TMDB readiness without exposing secrets", () => {
    process.env.TMDB_READ_ACCESS_TOKEN = "secret-tmdb-token";
    process.env.ML_ARTIFACTS_DIR = "D:\\secret\\artifacts-dir";
    delete process.env.NEXT_PUBLIC_SUPABASE_URL;
    delete process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;

    const status = getEnvStatus();
    expect(status.tmdbConfigured).toBe(true);
    expect(status.mlArtifactsConfigured).toBe(true);
    expect(JSON.stringify(status)).not.toContain("secret-tmdb-token");
    expect(JSON.stringify(status)).not.toContain("artifacts-dir");
  });
});
