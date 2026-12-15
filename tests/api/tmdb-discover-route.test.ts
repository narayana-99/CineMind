import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GET } from "@/app/api/tmdb/discovery/discover/route";
import { SlidingWindowRateLimiter } from "@/lib/api/rate-limiter";
import {
  defaultTmdbDiscoverRateLimiter,
  handleTmdbDiscoverGet,
} from "@/lib/api/tmdb-discover-service";

const mockGetAuthenticatedUser = vi.fn();

vi.mock("@/lib/supabase/server", async () => {
  const actual = await vi.importActual<typeof import("@/lib/supabase/server")>(
    "@/lib/supabase/server",
  );
  return {
    ...actual,
    getAuthenticatedUser: () => mockGetAuthenticatedUser(),
  };
});

const TEST_TMDB_TOKEN = "tmdb-top-secret-bearer-token-value";

function jsonResponse(
  payload: unknown,
  status = 200,
  headers?: Record<string, string>,
): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json",
      ...headers,
    },
  });
}

function makeDiscoverRequest(
  queryString = "",
  headers: Record<string, string> = {},
): Request {
  const suffix = queryString.length > 0 ? `?${queryString}` : "";
  return new Request(
    `https://cinemind.local/api/tmdb/discovery/discover${suffix}`,
    {
      method: "GET",
      headers: {
        "user-agent": "vitest-discover-client",
        ...headers,
      },
    },
  );
}

describe("GET /api/tmdb/discovery/discover", () => {
  const originalEnv = { ...process.env };
  const originalFetch = global.fetch;
  const mockFetch = vi.fn<typeof fetch>();

  beforeEach(() => {
    vi.clearAllMocks();
    defaultTmdbDiscoverRateLimiter.clear();
    process.env.TMDB_READ_ACCESS_TOKEN = TEST_TMDB_TOKEN;
    global.fetch = mockFetch;
    mockGetAuthenticatedUser.mockResolvedValue(null);
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    global.fetch = originalFetch;
    defaultTmdbDiscoverRateLimiter.clear();
  });

  it("uses server-side Bearer auth, returns normalized combined movie and TV results, and applies no-store privacy headers", async () => {
    mockFetch
      .mockResolvedValueOnce(
        jsonResponse({
          page: 1,
          total_pages: 3,
          total_results: 30,
          results: [
            {
              id: 157336,
              title: "Interstellar",
              original_title: "Interstellar",
              overview: "A team of explorers travel through a wormhole in space.",
              poster_path: "/interstellar.jpg",
              backdrop_path: "/interstellar-bg.jpg",
              release_date: "2014-11-07",
              genre_ids: [12, 18, 878],
              original_language: "en",
              vote_average: 8.4,
              vote_count: 34000,
              popularity: 185.2,
            },
          ],
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          page: 1,
          total_pages: 2,
          total_results: 15,
          results: [
            {
              id: 1396,
              name: "Breaking Bad",
              original_name: "Breaking Bad",
              overview: "A chemistry teacher turns to manufacturing meth.",
              poster_path: "/bb.jpg",
              backdrop_path: "/bb-bg.jpg",
              first_air_date: "2008-01-20",
              genre_ids: [18, 80],
              original_language: "en",
              vote_average: 8.9,
              vote_count: 13000,
              popularity: 210.5,
            },
          ],
        }),
      );

    const response = await GET(
      makeDiscoverRequest("mediaType=all&genreIds=18,80&language=en&region=in&page=1"),
    );

    expect(response.status).toBe(200);
    expect(response.headers.get("Cache-Control")).toBe("private, no-store");
    expect(response.headers.get("Vary")).toBe("Cookie");

    const body = (await response.json()) as {
      filters: { region: string; genreIds: number[]; mediaType: string };
      page: number;
      totalPages: number;
      totalResults: number;
      results: Array<{ tmdbId: number; mediaType: string; title: string }>;
    };

    expect(body.filters.region).toBe("IN");
    expect(body.filters.genreIds).toEqual([18, 80]);
    expect(body.page).toBe(1);
    expect(body.totalResults).toBe(45);
    expect(body.results).toHaveLength(2);
    expect(body.results.map((item) => `${item.mediaType}:${item.tmdbId}`)).toEqual(
      ["tv:1396", "movie:157336"],
    );

    expect(mockFetch).toHaveBeenCalledTimes(2);
    for (const [requestUrl, init] of mockFetch.mock.calls) {
      expect(String(requestUrl)).not.toContain("api_key=");
      expect(String(requestUrl)).not.toContain(TEST_TMDB_TOKEN);
      const headers = new Headers(init?.headers);
      expect(headers.get("Authorization")).toBe(`Bearer ${TEST_TMDB_TOKEN}`);
    }
  });

  it("rejects duplicate query params, unknown keys, and invalid year ranges without calling TMDB", async () => {
    const duplicateRes = await handleTmdbDiscoverGet(
      makeDiscoverRequest("language=en&language=hi"),
    );
    expect(duplicateRes.status).toBe(400);

    const unknownRes = await handleTmdbDiscoverGet(
      makeDiscoverRequest("apiKey=leaked&mediaType=movie"),
    );
    expect(unknownRes.status).toBe(400);

    const badYearRes = await handleTmdbDiscoverGet(
      makeDiscoverRequest("yearFrom=2025&yearTo=2020"),
    );
    expect(badYearRes.status).toBe(400);

    const badGenresRes = await handleTmdbDiscoverGet(
      makeDiscoverRequest("genreIds=18,,12"),
    );
    expect(badGenresRes.status).toBe(400);

    expect(mockFetch).not.toHaveBeenCalled();
  });

  it("enforces sliding-window rate limits and never leaks TMDB tokens on server secret errors", async () => {
    const rateLimiter = new SlidingWindowRateLimiter({
      namespace: "tmdb_discover_test",
      guest: { maxRequests: 1, windowMs: 60_000 },
    });

    mockFetch.mockResolvedValueOnce(
      jsonResponse({
        page: 1,
        total_pages: 1,
        total_results: 1,
        results: [
          {
            id: 603,
            title: "The Matrix",
            original_title: "The Matrix",
            overview: "A hacker learns the truth.",
            poster_path: "/matrix.jpg",
            backdrop_path: "/matrix-bg.jpg",
            release_date: "1999-03-31",
            genre_ids: [28, 878],
            original_language: "en",
            vote_average: 8.2,
            vote_count: 25000,
            popularity: 95.0,
          },
        ],
      }),
    );

    const first = await handleTmdbDiscoverGet(
      makeDiscoverRequest("mediaType=movie"),
      { rateLimiter },
    );
    expect(first.status).toBe(200);

    const limited = await handleTmdbDiscoverGet(
      makeDiscoverRequest("mediaType=movie"),
      { rateLimiter },
    );
    expect(limited.status).toBe(429);
    expect(limited.headers.get("Retry-After")).toBeTruthy();

    delete process.env.TMDB_READ_ACCESS_TOKEN;
    const unconfiguredLimiter = new SlidingWindowRateLimiter({
      namespace: "tmdb_discover_unconfigured",
    });
    const missingTokenRes = await handleTmdbDiscoverGet(
      makeDiscoverRequest("mediaType=movie"),
      { rateLimiter: unconfiguredLimiter },
    );
    expect(missingTokenRes.status).toBe(503);
    const missingBody = await missingTokenRes.text();
    expect(missingBody).not.toContain(TEST_TMDB_TOKEN);
  });

  it("forwards originCountry as with_origin_country and maps release_date.desc per media type", async () => {
    mockFetch
      .mockResolvedValueOnce(
        jsonResponse({
          page: 1,
          total_pages: 1,
          total_results: 1,
          results: [
            {
              id: 496243,
              title: "Parasite",
              original_title: "기생충",
              overview: "Greed and class discrimination threaten a relationship.",
              poster_path: "/parasite.jpg",
              backdrop_path: "/parasite-bg.jpg",
              release_date: "2019-05-30",
              genre_ids: [35, 53, 18],
              original_language: "ko",
              vote_average: 8.5,
              vote_count: 18000,
              popularity: 110.0,
            },
          ],
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          page: 1,
          total_pages: 1,
          total_results: 1,
          results: [
            {
              id: 93405,
              name: "Squid Game",
              original_name: "오징어 게임",
              overview: "Hundreds of cash-strapped players accept an invitation.",
              poster_path: "/squid.jpg",
              backdrop_path: "/squid-bg.jpg",
              first_air_date: "2021-09-17",
              genre_ids: [10759, 9648, 18],
              original_language: "ko",
              vote_average: 7.8,
              vote_count: 14000,
              popularity: 160.0,
            },
          ],
        }),
      );

    const movieRes = await GET(
      makeDiscoverRequest(
        "mediaType=movie&originCountry=kr&sortBy=release_date.desc&page=1",
      ),
    );
    expect(movieRes.status).toBe(200);
    const movieUrl = new URL(String(mockFetch.mock.calls[0]?.[0]));
    expect(movieUrl.pathname).toBe("/3/discover/movie");
    expect(movieUrl.searchParams.get("with_origin_country")).toBe("KR");
    expect(movieUrl.searchParams.get("sort_by")).toBe("primary_release_date.desc");

    const tvRes = await GET(
      makeDiscoverRequest(
        "mediaType=tv&originCountry=KR&sortBy=release_date.desc&page=1",
      ),
    );
    expect(tvRes.status).toBe(200);
    const tvUrl = new URL(String(mockFetch.mock.calls[1]?.[0]));
    expect(tvUrl.pathname).toBe("/3/discover/tv");
    expect(tvUrl.searchParams.get("with_origin_country")).toBe("KR");
    expect(tvUrl.searchParams.get("sort_by")).toBe("first_air_date.desc");
  });
});
