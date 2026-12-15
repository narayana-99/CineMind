import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  matchesActiveDiscoveryFilters,
  RecommenderValidationError,
  retrieveStageACandidates,
} from "@/lib/ml/recommender";
import {
  recommendForUserServer,
  shouldIncludeSecondaryCandidatePools,
} from "@/lib/ml/recommend-server";
import { buildUserContentProfile } from "@/lib/ml/scoring";
import { TmdbRateLimitError } from "@/lib/tmdb/client";
import type { DiscoveryFilters, MediaItem, SeenMediaEntry } from "@/types/media";

const mockDiscoverMedia = vi.fn();
const mockGetTrendingMovies = vi.fn();
const mockGetTrendingTv = vi.fn();
const mockGetTopRatedMovies = vi.fn();
const mockGetTopRatedTv = vi.fn();
const mockLoadActiveMlArtifactBundle = vi.fn();

vi.mock("@/lib/tmdb/catalog", () => ({
  discoverMedia: (...args: unknown[]) => mockDiscoverMedia(...args),
  getTrendingMovies: (...args: unknown[]) => mockGetTrendingMovies(...args),
  getTrendingTv: (...args: unknown[]) => mockGetTrendingTv(...args),
  getTopRatedMovies: (...args: unknown[]) => mockGetTopRatedMovies(...args),
  getTopRatedTv: (...args: unknown[]) => mockGetTopRatedTv(...args),
}));

vi.mock("@/lib/ml/artifacts", () => ({
  loadActiveMlArtifactBundle: (...args: unknown[]) =>
    mockLoadActiveMlArtifactBundle(...args),
}));

function makeMedia(overrides: Partial<MediaItem> = {}): MediaItem {
  return {
    tmdbId: 100,
    mediaType: "movie",
    title: "Candidate Film",
    originalTitle: "Candidate Film",
    overview: "Adventure narrative.",
    posterPath: "/p.jpg",
    backdropPath: null,
    releaseDate: "2022-05-01",
    releaseYear: 2022,
    genreIds: [878],
    originalLanguage: "en",
    voteAverage: 7.8,
    voteCount: 500,
    popularity: 80,
    ...overrides,
  };
}

function makeFilters(
  overrides: Partial<DiscoveryFilters> = {},
): DiscoveryFilters {
  return {
    mediaType: "all",
    genreIds: [878],
    genreMode: "or",
    language: "all",
    yearFrom: null,
    yearTo: null,
    minRating: null,
    providerId: null,
    region: "IN",
    ...overrides,
  };
}

describe("Task 11.2: Pipeline Filtering & Page-Aware TMDB Discovery", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockLoadActiveMlArtifactBundle.mockResolvedValue({
      status: "unavailable",
      reasonCode: "ARTIFACTS_DIR_NOT_CONFIGURED",
      message: "No artifacts",
    });
    mockGetTrendingMovies.mockResolvedValue({
      page: 1,
      totalPages: 1,
      totalResults: 0,
      results: [],
    });
    mockGetTrendingTv.mockResolvedValue({
      page: 1,
      totalPages: 1,
      totalResults: 0,
      results: [],
    });
    mockGetTopRatedMovies.mockResolvedValue({
      page: 1,
      totalPages: 1,
      totalResults: 0,
      results: [],
    });
    mockGetTopRatedTv.mockResolvedValue({
      page: 1,
      totalPages: 1,
      totalResults: 0,
      results: [],
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  describe("Candidate Filtering & Secondary Pool Gating", () => {
    it("enforces genre filters (with 70/30 Movie<->TV bridge) across primary and secondary pools", async () => {
      mockDiscoverMedia.mockResolvedValue({
        page: 1,
        totalPages: 1,
        totalResults: 1,
        results: [makeMedia({ tmdbId: 101, mediaType: "movie", genreIds: [878] })],
      });
      mockGetTrendingMovies.mockResolvedValue({
        page: 1,
        totalPages: 1,
        totalResults: 2,
        results: [
          makeMedia({ tmdbId: 102, mediaType: "movie", genreIds: [27] }), // off-genre Horror -> MUST BE EXCLUDED
          makeMedia({ tmdbId: 101, mediaType: "movie", genreIds: [878] }), // duplicate of discover
        ],
      });
      mockGetTrendingTv.mockResolvedValue({
        page: 1,
        totalPages: 1,
        totalResults: 2,
        results: [
          makeMedia({ tmdbId: 201, mediaType: "tv", genreIds: [10765] }), // cross-media Sci-Fi & Fantasy -> VALID
          makeMedia({ tmdbId: 202, mediaType: "tv", genreIds: [35] }), // off-genre Comedy -> MUST BE EXCLUDED
        ],
      });

      const res = await recommendForUserServer({
        filters: makeFilters({ mediaType: "all", genreIds: [878] }),
      });

      expect(res.recommendations.map((r) => `${r.mediaType}:${r.tmdbId}`)).toEqual(
        expect.arrayContaining(["movie:101", "tv:201"]),
      );
      expect(res.recommendations).toHaveLength(2);
    });

    it("does not query /discover/movie for TV-only genres in mixed discovery", async () => {
      mockDiscoverMedia.mockResolvedValue({
        page: 1,
        totalPages: 1,
        totalResults: 1,
        results: [makeMedia({ tmdbId: 505, mediaType: "tv", genreIds: [10762] })],
      });

      const res = await recommendForUserServer({
        filters: makeFilters({ mediaType: "all", genreIds: [10762] }), // Kids (TV-only)
      });

      expect(mockDiscoverMedia).toHaveBeenCalledTimes(1);
      expect(mockDiscoverMedia).toHaveBeenCalledWith(
        expect.objectContaining({ mediaType: "tv", genreIds: [10762] }),
        1,
      );
      expect(mockGetTrendingMovies).not.toHaveBeenCalled();
      expect(res.recommendations.map((r) => r.tmdbId)).toEqual([505]);
    });

    it("skips secondary TMDB calls and enforces strict filters for provider, language, year, minRating, and multi-genre", async () => {
      expect(
        shouldIncludeSecondaryCandidatePools(makeFilters({ genreIds: [878] }), 1),
      ).toBe(true);
      expect(
        shouldIncludeSecondaryCandidatePools(
          makeFilters({ providerId: 8, region: "IN" }),
          1,
        ),
      ).toBe(false);
      expect(
        shouldIncludeSecondaryCandidatePools(
          makeFilters({ language: "hi" }),
          1,
        ),
      ).toBe(false);
      expect(
        shouldIncludeSecondaryCandidatePools(
          makeFilters({ yearFrom: 2020 }),
          1,
        ),
      ).toBe(false);
      expect(
        shouldIncludeSecondaryCandidatePools(
          makeFilters({ minRating: 7.5 }),
          1,
        ),
      ).toBe(false);
      expect(
        shouldIncludeSecondaryCandidatePools(
          makeFilters({ genreIds: [28, 878] }),
          1,
        ),
      ).toBe(false);
      expect(shouldIncludeSecondaryCandidatePools(makeFilters(), 2)).toBe(false);

      // Provider + Region strict check: secondary trending/top-rated must NOT run
      mockDiscoverMedia.mockResolvedValueOnce({
        page: 1,
        totalPages: 1,
        totalResults: 1,
        results: [makeMedia({ tmdbId: 777, mediaType: "movie", genreIds: [878] })],
      });
      const providerRes = await recommendForUserServer({
        filters: makeFilters({
          mediaType: "movie",
          genreIds: [878],
          providerId: 8,
          region: "IN",
        }),
      });
      expect(mockGetTrendingMovies).not.toHaveBeenCalled();
      expect(mockGetTopRatedMovies).not.toHaveBeenCalled();
      expect(mockDiscoverMedia).toHaveBeenCalledWith(
        expect.objectContaining({
          mediaType: "movie",
          providerId: 8,
          region: "IN",
        }),
        1,
      );
      expect(providerRes.recommendations.map((r) => r.tmdbId)).toEqual([777]);

      // Language + year + rating strict post-filter drops non-matching items without relaxing
      vi.clearAllMocks();
      mockDiscoverMedia.mockResolvedValueOnce({
        page: 1,
        totalPages: 1,
        totalResults: 4,
        results: [
          makeMedia({
            tmdbId: 801,
            originalLanguage: "hi",
            releaseYear: 2023,
            voteAverage: 8.2,
            voteCount: 150,
            genreIds: [28],
          }),
          makeMedia({
            tmdbId: 802,
            originalLanguage: "en", // wrong language
            releaseYear: 2023,
            voteAverage: 8.5,
            voteCount: 200,
            genreIds: [28],
          }),
          makeMedia({
            tmdbId: 803,
            originalLanguage: "hi",
            releaseYear: 2010, // outside yearFrom
            voteAverage: 8.5,
            voteCount: 200,
            genreIds: [28],
          }),
          makeMedia({
            tmdbId: 804,
            originalLanguage: "hi",
            releaseYear: 2023,
            voteAverage: 7.2, // below minRating 7.5 -> excluded
            voteCount: 500,
            genreIds: [28],
          }),
          makeMedia({
            tmdbId: 805,
            originalLanguage: "hi",
            releaseYear: 2023,
            voteAverage: 8.5,
            voteCount: 5, // fewer than 20 votes still passes minRating
            genreIds: [28],
          }),
        ],
      });

      const strictRes = await recommendForUserServer({
        filters: makeFilters({
          mediaType: "movie",
          genreIds: [28],
          language: "hi",
          yearFrom: 2021,
          yearTo: 2025,
          minRating: 7.5,
        }),
      });
      expect(
        strictRes.recommendations.map((r) => r.tmdbId).sort((a, b) => a - b),
      ).toEqual([801, 805]);
      expect(mockGetTrendingMovies).not.toHaveBeenCalled();
    });

    it("applies minRating strictly by voteAverage without requiring 20 votes across all sources", () => {
      const filters = makeFilters({
        mediaType: "all",
        genreIds: [878],
        minRating: 7.5,
      });

      const lowVotesHighRating = makeMedia({
        tmdbId: 9101,
        mediaType: "movie",
        voteAverage: 8.4,
        voteCount: 4,
      });
      const zeroVotesHighRatingTv = makeMedia({
        tmdbId: 9102,
        mediaType: "tv",
        genreIds: [10765],
        voteAverage: 8.1,
        voteCount: 0,
      });
      const highVotesHighRating = makeMedia({
        tmdbId: 9103,
        mediaType: "movie",
        voteAverage: 8.8,
        voteCount: 350,
      });
      const exactBoundary = makeMedia({
        tmdbId: 9104,
        mediaType: "movie",
        voteAverage: 7.5,
        voteCount: 3,
      });
      const belowBoundary = makeMedia({
        tmdbId: 9105,
        mediaType: "movie",
        voteAverage: 7.4,
        voteCount: 1200,
      });
      const nanRating = makeMedia({
        tmdbId: 9106,
        mediaType: "movie",
        voteAverage: Number.NaN,
        voteCount: 100,
      });
      const missingRating = {
        ...makeMedia({ tmdbId: 9107, mediaType: "movie", voteCount: 100 }),
        voteAverage: undefined as unknown as number,
      };

      expect(matchesActiveDiscoveryFilters(lowVotesHighRating, filters)).toBe(
        true,
      );
      expect(
        matchesActiveDiscoveryFilters(zeroVotesHighRatingTv, filters),
      ).toBe(true);
      expect(matchesActiveDiscoveryFilters(highVotesHighRating, filters)).toBe(
        true,
      );
      expect(matchesActiveDiscoveryFilters(exactBoundary, filters)).toBe(true);
      expect(matchesActiveDiscoveryFilters(belowBoundary, filters)).toBe(false);
      expect(matchesActiveDiscoveryFilters(nanRating, filters)).toBe(false);
      expect(matchesActiveDiscoveryFilters(missingRating, filters)).toBe(false);

      // Consistent across merged primary + secondary candidate pools in Stage A
      const profile = buildUserContentProfile({ vocabulary: null });
      const stageAFiltered = retrieveStageACandidates(
        [
          lowVotesHighRating,
          zeroVotesHighRatingTv,
          highVotesHighRating,
          exactBoundary,
          belowBoundary,
          nanRating,
          missingRating,
        ],
        profile,
        filters,
        { enforceActiveFilters: true },
      );

      expect(stageAFiltered.candidates.map((c) => c.tmdbId)).toEqual([
        9101,
        9102,
        9103,
        9104,
      ]);
      expect(stageAFiltered.invalidCandidateCount).toBe(2);

      // When minRating is null, rating filtering is inactive while malformed ratings are still rejected safely
      const noRatingFilters = makeFilters({
        mediaType: "all",
        genreIds: [878],
        minRating: null,
      });
      const stageAUnfiltered = retrieveStageACandidates(
        [lowVotesHighRating, belowBoundary, nanRating],
        profile,
        noRatingFilters,
        { enforceActiveFilters: true },
      );
      expect(stageAUnfiltered.candidates.map((c) => c.tmdbId)).toEqual([
        9101,
        9105,
      ]);
      expect(stageAUnfiltered.invalidCandidateCount).toBe(1);
    });

    it("excludes seen items and returns empty recommendations cleanly when narrow filters match nothing", async () => {
      mockDiscoverMedia.mockResolvedValueOnce({
        page: 1,
        totalPages: 1,
        totalResults: 1,
        results: [makeMedia({ tmdbId: 901, mediaType: "movie", genreIds: [28] })],
      });
      const seenHistory: SeenMediaEntry[] = [
        {
          tmdbId: 901,
          mediaType: "movie",
          title: "Seen Action",
          posterPath: null,
          genreIds: [28],
          overview: "",
          originalLanguage: "en",
          voteAverage: 8.0,
          feedback: "neutral",
          watchedAt: "2026-12-10T10:00:00Z",
        },
      ];

      const res = await recommendForUserServer({
        filters: makeFilters({
          mediaType: "movie",
          genreIds: [28],
          language: "ta",
        }),
        seenHistory,
      });

      expect(res.excludedSeenCount).toBe(1);
      expect(res.recommendations).toEqual([]);
      expect(res.spotlight).toBeNull();
    });
  });

  describe("Page-Aware TMDB Discovery", () => {
    it("fetches exact TMDB page for page > 1 without triggering page 1 or secondary pools", async () => {
      mockDiscoverMedia.mockImplementation(
        async (_filters: DiscoveryFilters, tmdbPage: number) => {
          expect(tmdbPage).toBe(2);
          return {
            page: 2,
            totalPages: 4,
            totalResults: 80,
            results: Array.from({ length: 20 }, (_, i) =>
              makeMedia({
                tmdbId: 2000 + i,
                voteAverage: 8.5 - i * 0.05,
                popularity: 100 - i,
              }),
            ),
          };
        },
      );

      const page2 = await recommendForUserServer({
        filters: makeFilters({ mediaType: "movie", genreIds: [878] }),
        page: 2,
        pageSize: 20,
      });

      expect(mockDiscoverMedia).toHaveBeenCalledTimes(1);
      expect(mockDiscoverMedia).toHaveBeenCalledWith(expect.any(Object), 2);
      expect(mockGetTrendingMovies).not.toHaveBeenCalled();
      expect(page2.recommendations).toHaveLength(20);
      expect(page2.pagination).toEqual({
        page: 2,
        pageSize: 20,
        totalItems: 80,
        totalPages: 4,
      });
    });

    it("aligns cross-TMDB-page windows cleanly and deduplicates items overlapping across pages", async () => {
      // Request page 3 with pageSize 15 (global [30..45)) -> TMDB pages 2 & 3
      const requestedPages: number[] = [];
      mockDiscoverMedia.mockImplementation(
        async (_filters: DiscoveryFilters, tmdbPage: number) => {
          requestedPages.push(tmdbPage);
          if (tmdbPage === 2) {
            return {
              page: 2,
              totalPages: 5,
              totalResults: 100,
              results: Array.from({ length: 20 }, (_, i) =>
                makeMedia({
                  tmdbId: 200 + i,
                  voteAverage: 9.0 - i * 0.02,
                  popularity: 500 - i,
                }),
              ),
            };
          }
          return {
            page: 3,
            totalPages: 5,
            totalResults: 100,
            results: [
              // Intentional boundary overlap duplicate from page 2
              makeMedia({ tmdbId: 219, voteAverage: 8.62, popularity: 481 }),
              ...Array.from({ length: 19 }, (_, i) =>
                makeMedia({
                  tmdbId: 300 + i,
                  voteAverage: 8.0 - i * 0.02,
                  popularity: 300 - i,
                }),
              ),
            ],
          };
        },
      );

      const res = await recommendForUserServer({
        filters: makeFilters({ mediaType: "movie" }),
        page: 3,
        pageSize: 15,
      });

      expect(requestedPages).toEqual([2, 3]);
      expect(res.recommendations).toHaveLength(15);
      // Verify no duplicates inside sliced window
      const ids = res.recommendations.map((r) => r.tmdbId);
      expect(new Set(ids).size).toBe(15);
      expect(res.pagination.page).toBe(3);
      expect(res.pagination.pageSize).toBe(15);
    });

    it("returns empty recommendations cleanly for out-of-range page without returning page-1 fallback", async () => {
      mockDiscoverMedia.mockResolvedValueOnce({
        page: 3,
        totalPages: 1,
        totalResults: 12,
        results: [],
      });

      const outOfRange = await recommendForUserServer({
        filters: makeFilters({ mediaType: "movie" }),
        page: 3,
        pageSize: 20,
      });

      expect(mockDiscoverMedia).toHaveBeenCalledTimes(1);
      expect(mockDiscoverMedia).toHaveBeenCalledWith(expect.any(Object), 3);
      expect(outOfRange.recommendations).toEqual([]);
      expect(outOfRange.spotlight).toBeNull();
      expect(outOfRange.pagination).toEqual({
        page: 3,
        pageSize: 20,
        totalItems: 12,
        totalPages: 1,
      });
    });

    it("rejects pages exceeding TMDB page limit (500) before making TMDB requests", async () => {
      await expect(
        recommendForUserServer({
          filters: makeFilters({ mediaType: "movie" }),
          page: 501,
          pageSize: 20,
        }),
      ).rejects.toThrow(RecommenderValidationError);
      expect(mockDiscoverMedia).not.toHaveBeenCalled();

      await expect(
        recommendForUserServer({
          filters: makeFilters({ mediaType: "movie" }),
          page: 1,
          pageSize: 101,
        }),
      ).rejects.toThrow(RecommenderValidationError);
      expect(mockDiscoverMedia).not.toHaveBeenCalled();
    });

    it("propagates TMDB discovery errors safely on pagination failures", async () => {
      mockDiscoverMedia.mockRejectedValueOnce(
        new TmdbRateLimitError("TMDB rate limited", 2000),
      );

      await expect(
        recommendForUserServer({
          filters: makeFilters({ mediaType: "movie" }),
          page: 2,
          pageSize: 20,
        }),
      ).rejects.toThrow(TmdbRateLimitError);
    });
  });
});
