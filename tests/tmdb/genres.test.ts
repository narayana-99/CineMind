import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ServerSecretMissingError } from "@/lib/env.server";
import {
  TmdbInvalidCredentialsError,
  TmdbUpstreamError,
  TmdbValidationError,
} from "@/lib/tmdb/client";
import {
  CANONICAL_GENRE_DIMENSION_WEIGHT,
  encodeGenreSubVector,
  EXACT_GENRE_DIMENSION_WEIGHT,
  GenreMappingValidationError,
  getCanonicalGroupForGenreId,
  getGenreLabelById,
  resolveGenreIdsForEndpoint,
  resolveGenresForMediaType,
} from "@/lib/tmdb/genre-map";
import {
  getMovieGenres,
  getTvGenres,
  getUnifiedGenres,
} from "@/lib/tmdb/genres";

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function dotProduct(
  a: Readonly<Record<string, number>>,
  b: Readonly<Record<string, number>>,
): number {
  let sum = 0;
  for (const [key, val] of Object.entries(a)) {
    sum += val * (b[key] ?? 0);
  }
  return sum;
}

describe("Phase 3.2.4 TMDB Genre API & Canonical Cross-Media Mapping", () => {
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

  describe("Genre API Retrieval & 24h Caching", () => {
    it("fetches movie and TV genres with language support and 24-hour cache settings", async () => {
      mockFetch
        .mockResolvedValueOnce(
          jsonResponse({
            genres: [
              { id: 28, name: "Action" },
              { id: 878, name: "Science Fiction" },
            ],
          }),
        )
        .mockResolvedValueOnce(
          jsonResponse({
            genres: [
              { id: 10759, name: "Action & Adventure" },
              { id: 10765, name: "Sci-Fi & Fantasy" },
            ],
          }),
        );

      const movieGenres = await getMovieGenres("en-US");
      const tvGenres = await getTvGenres("hi-IN");

      expect(movieGenres).toHaveLength(2);
      expect(movieGenres[1]).toMatchObject({
        id: 878,
        name: "Science Fiction",
        sourceType: "movie",
        canonicalGroup: "sci_fi_fantasy",
        movieIds: [878],
        tvIds: [10765],
      });

      expect(tvGenres[1]).toMatchObject({
        id: 10765,
        name: "Sci-Fi & Fantasy",
        sourceType: "tv",
        canonicalGroup: "sci_fi_fantasy",
        movieIds: [878, 14],
        tvIds: [10765],
      });

      const [movieUrl, movieInit] = mockFetch.mock.calls[0] ?? [];
      expect(String(movieUrl)).toBe(
        "https://api.themoviedb.org/3/genre/movie/list?language=en-US",
      );
      expect(movieInit).toMatchObject({
        cache: "force-cache",
        next: {
          revalidate: 86400,
          tags: ["tmdb:genres:movie", "tmdb:lang:en-US"],
        },
      });

      const [tvUrl, tvInit] = mockFetch.mock.calls[1] ?? [];
      expect(String(tvUrl)).toBe(
        "https://api.themoviedb.org/3/genre/tv/list?language=hi-IN",
      );
      expect(tvInit).toMatchObject({
        cache: "force-cache",
        next: {
          revalidate: 86400,
          tags: ["tmdb:genres:tv", "tmdb:lang:hi-IN"],
        },
      });
    });

    it("preserves all original distinct genre IDs when unifying movie and TV genres", async () => {
      mockFetch.mockImplementation(async (input) => {
        const url = String(input);
        if (url.includes("/genre/movie/list")) {
          return jsonResponse({
            genres: [
              { id: 28, name: "Action" },
              { id: 12, name: "Adventure" },
              { id: 878, name: "Science Fiction" },
              { id: 14, name: "Fantasy" },
              { id: 10752, name: "War" },
              { id: 18, name: "Drama" },
            ],
          });
        }
        return jsonResponse({
          genres: [
            { id: 10759, name: "Action & Adventure" },
            { id: 10765, name: "Sci-Fi & Fantasy" },
            { id: 10768, name: "War & Politics" },
            { id: 18, name: "Drama" },
          ],
        });
      });

      const unified = await getUnifiedGenres("en-US");
      const ids = unified.map((g) => g.id);

      expect(ids).toContain(28);
      expect(ids).toContain(12);
      expect(ids).toContain(10759);
      expect(ids).toContain(878);
      expect(ids).toContain(14);
      expect(ids).toContain(10765);
      expect(ids).toContain(10752);
      expect(ids).toContain(10768);
      expect(ids).toContain(18);
      expect(unified).toHaveLength(9);

      const drama = unified.find((g) => g.id === 18);
      expect(drama?.sourceType).toBe("shared");
      expect(unified.find((g) => g.id === 878)?.name).toBe("Science Fiction");
      expect(unified.find((g) => g.id === 14)?.name).toBe("Fantasy");
      expect(unified.find((g) => g.id === 10765)?.name).toBe("Sci-Fi & Fantasy");
    });
  });

  describe("Pure Canonical Mapping & Weighted ML Encoding", () => {
    it("resolves canonical groups and labels while returning null for unknown IDs", () => {
      expect(getCanonicalGroupForGenreId(878)).toBe("sci_fi_fantasy");
      expect(getCanonicalGroupForGenreId(14)).toBe("sci_fi_fantasy");
      expect(getCanonicalGroupForGenreId(10765)).toBe("sci_fi_fantasy");
      expect(getCanonicalGroupForGenreId(28)).toBe("action_adventure");
      expect(getCanonicalGroupForGenreId(12)).toBe("action_adventure");
      expect(getCanonicalGroupForGenreId(10759)).toBe("action_adventure");
      expect(getCanonicalGroupForGenreId(10752)).toBe("war_politics");
      expect(getCanonicalGroupForGenreId(10768)).toBe("war_politics");
      expect(getCanonicalGroupForGenreId(999999)).toBeNull();
      expect(getCanonicalGroupForGenreId(-1)).toBeNull();

      expect(getGenreLabelById(878)).toBe("Science Fiction");
      expect(getGenreLabelById(14)).toBe("Fantasy");
      expect(getGenreLabelById(10765)).toBe("Sci-Fi & Fantasy");
      expect(getGenreLabelById(999999)).toBeNull();
      expect(
        getGenreLabelById(999999, [
          {
            id: 999999,
            name: "Custom Genre",
            sourceType: "movie",
            canonicalGroup: "drama",
            movieIds: [999999],
            tvIds: [],
          },
        ]),
      ).toBe("Custom Genre");
    });

    it("keeps 70% exact and 30% canonical dimensions separate so exact matches outrank bridge-only matches", () => {
      expect(EXACT_GENRE_DIMENSION_WEIGHT).toBe(0.7);
      expect(CANONICAL_GENRE_DIMENSION_WEIGHT).toBe(0.3);

      const sciFiMovie = encodeGenreSubVector([878]);
      const anotherSciFiMovie = encodeGenreSubVector([878]);
      const fantasyMovie = encodeGenreSubVector([14]);
      const sciFiFantasyTv = encodeGenreSubVector([10765]);

      expect(sciFiMovie.exactDimensions["genre:878"]).toBeCloseTo(0.7, 6);
      expect(sciFiMovie.canonicalDimensions["canon:sci_fi_fantasy"]).toBeCloseTo(
        0.3,
        6,
      );

      const exactScore = dotProduct(
        sciFiMovie.combined,
        anotherSciFiMovie.combined,
      );
      const relatedMovieScore = dotProduct(
        sciFiMovie.combined,
        fantasyMovie.combined,
      );
      const crossMediaScore = dotProduct(
        sciFiMovie.combined,
        sciFiFantasyTv.combined,
      );

      expect(exactScore).toBeGreaterThan(relatedMovieScore);
      expect(exactScore).toBeGreaterThan(crossMediaScore);
      expect(crossMediaScore).toBeCloseTo(0.09, 6);
      expect(relatedMovieScore).toBeCloseTo(0.09, 6);
    });

    it("supports bidirectional Movie-to-TV and TV-to-Movie filter resolution and tracks unknown IDs", () => {
      // Movie Sci-Fi (878) + Drama (18) -> TV (10765, 18)
      const movieToTv = resolveGenreIdsForEndpoint([878, 18], "tv", "and");
      expect(movieToTv.exactIds).toEqual([18]);
      expect(movieToTv.mappedIds).toEqual([10765, 18]);
      expect(movieToTv.queryValue).toBe("10765,18");

      // TV Sci-Fi & Fantasy (10765) -> Movie expands safely to 878|14 even in "and" mode
      const tvToMovieSingle = resolveGenreIdsForEndpoint([10765], "movie", "and");
      expect(tvToMovieSingle.exactIds).toEqual([]);
      expect(tvToMovieSingle.mappedIds).toEqual([878, 14]);
      expect(tvToMovieSingle.queryValue).toBe("878|14");

      // Preserves distinction when user selects both 878 and 14 explicitly in movie mode
      const movieExactAnd = resolveGenreIdsForEndpoint([878, 14], "movie", "and");
      expect(movieExactAnd.exactIds).toEqual([878, 14]);
      expect(movieExactAnd.queryValue).toBe("878,14");

      // Unknown ID tracked cleanly without crashing
      const withUnknown = resolveGenreIdsForEndpoint([28, 999999], "tv", "or");
      expect(withUnknown.mappedIds).toEqual([10759]);
      expect(withUnknown.unknownIds).toEqual([999999]);
      expect(withUnknown.queryValue).toBe("10759");

      // Combined mediaType="all" resolution
      const combined = resolveGenresForMediaType([28, 10765], "all", "or");
      expect(combined.movie?.mappedIds).toEqual([28, 878, 14]);
      expect(combined.tv?.mappedIds).toEqual([10759, 10765]);
    });
  });

  describe("Validation & Upstream Error Propagation", () => {
    it("rejects invalid genre IDs, modes, mediaTypes, and language tags", async () => {
      expect(() => resolveGenreIdsForEndpoint([0], "movie", "and")).toThrow(
        GenreMappingValidationError,
      );
      expect(() => resolveGenreIdsForEndpoint([-2], "tv", "or")).toThrow(
        GenreMappingValidationError,
      );
      expect(() =>
        resolveGenreIdsForEndpoint([28], "invalid" as never, "and"),
      ).toThrow(GenreMappingValidationError);
      expect(() =>
        resolveGenresForMediaType([28], "all", "xor" as never),
      ).toThrow(GenreMappingValidationError);

      await expect(getMovieGenres("invalid_lang!")).rejects.toThrow(
        TmdbValidationError,
      );
      expect(mockFetch).not.toHaveBeenCalled();
    });

    it("propagates missing token, invalid credentials, and upstream failures", async () => {
      delete process.env.TMDB_READ_ACCESS_TOKEN;
      await expect(getMovieGenres()).rejects.toThrow(ServerSecretMissingError);

      process.env.TMDB_READ_ACCESS_TOKEN = "bad-token";
      mockFetch.mockResolvedValueOnce(new Response("{}", { status: 401 }));
      await expect(getTvGenres()).rejects.toThrow(TmdbInvalidCredentialsError);

      mockFetch.mockResolvedValue(new Response("{}", { status: 500 }));
      await expect(getUnifiedGenres()).rejects.toThrow(TmdbUpstreamError);
    });
  });
});
