import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GET } from "@/app/api/tmdb/search/route";
import { SlidingWindowRateLimiter } from "@/lib/api/rate-limiter";
import {
  defaultTmdbSearchRateLimiter,
  handleTmdbSearchGet,
} from "@/lib/api/tmdb-search-service";
import { SupabaseAuthServiceError } from "@/lib/supabase/server";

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

function makeSearchRequest(
  queryString: string,
  headers: Record<string, string> = {},
): Request {
  const suffix = queryString.length > 0 ? `?${queryString}` : "";
  return new Request(`https://cinemind.local/api/tmdb/search${suffix}`, {
    method: "GET",
    headers: {
      "user-agent": "vitest-search-client",
      ...headers,
    },
  });
}

describe("GET /api/tmdb/search (Task 11.11.1)", () => {
  const originalEnv = { ...process.env };
  const originalFetch = global.fetch;
  const mockFetch = vi.fn<typeof fetch>();

  beforeEach(() => {
    vi.clearAllMocks();
    defaultTmdbSearchRateLimiter.clear();
    process.env.TMDB_READ_ACCESS_TOKEN = TEST_TMDB_TOKEN;
    global.fetch = mockFetch;
    mockGetAuthenticatedUser.mockResolvedValue(null);
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    global.fetch = originalFetch;
    defaultTmdbSearchRateLimiter.clear();
  });

  describe("Search modes & normalization", () => {
    it("defaults to multi mode, normalizes movie, tv, and person results, and sends no-store privacy headers", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({
          page: 1,
          total_pages: 4,
          total_results: 42,
          results: [
            {
              id: 27205,
              media_type: "movie",
              title: "Inception",
              overview: "A thief steals secrets through dream-sharing.",
              poster_path: "/inception.jpg",
              release_date: "2010-07-16",
              vote_average: 8.4,
            },
            {
              id: 1399,
              media_type: "tv",
              name: "Game of Thrones",
              overview: "Nine noble families fight for control.",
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
            {
              id: 27205,
              media_type: "movie",
              title: "Inception",
            },
          ],
        }),
      );

      const response = await GET(
        makeSearchRequest("query=%20Inception%20&language=en-US&region=IN"),
      );

      expect(response.status).toBe(200);
      expect(response.headers.get("Cache-Control")).toBe("private, no-store");
      expect(response.headers.get("Vary")).toBe("Cookie");

      const body = await response.json();
      expect(body).toEqual({
        query: "Inception",
        type: "multi",
        page: 1,
        totalPages: 4,
        totalResults: 42,
        results: [
          {
            id: 27205,
            resultType: "movie",
            title: "Inception",
            subtitle: "A thief steals secrets through dream-sharing.",
            posterOrProfilePath: "/inception.jpg",
            releaseYear: 2010,
            voteAverage: 8.4,
          },
          {
            id: 1399,
            resultType: "tv",
            title: "Game of Thrones",
            subtitle: "Nine noble families fight for control.",
            posterOrProfilePath: "/got.jpg",
            releaseYear: 2011,
            voteAverage: 8.5,
          },
          {
            id: 525,
            resultType: "person",
            title: "Christopher Nolan",
            subtitle: "Directing",
            posterOrProfilePath: "/nolan.jpg",
            releaseYear: null,
            voteAverage: null,
            knownForDepartment: "Directing",
          },
        ],
      });

      const [upstreamUrl, upstreamInit] = mockFetch.mock.calls[0] ?? [];
      expect(String(upstreamUrl)).toContain("/3/search/multi");
      expect(String(upstreamUrl)).toContain("query=Inception");
      expect(String(upstreamUrl)).toContain("page=1");
      expect(String(upstreamUrl)).toContain("language=en-US");
      expect(String(upstreamUrl)).toContain("include_adult=false");
      // TMDB /search/multi does not filter by region natively.
      expect(String(upstreamUrl)).not.toContain("region=");
      expect(upstreamInit?.cache).toBe("no-store");
    });

    it("supports movie mode with normalized SearchResultItem shape and forwards language + region", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({
          page: 2,
          total_pages: 5,
          total_results: 89,
          results: [
            {
              id: 157336,
              title: "Interstellar",
              original_title: "Interstellar",
              overview: "Explorers travel through a wormhole.",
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

      const response = await GET(
        makeSearchRequest(
          "query=Interstellar&type=movie&page=2&language=hi-IN&region=in",
        ),
      );

      expect(response.status).toBe(200);
      const body = await response.json();
      expect(body).toEqual({
        query: "Interstellar",
        type: "movie",
        page: 2,
        totalPages: 5,
        totalResults: 89,
        results: [
          {
            id: 157336,
            resultType: "movie",
            title: "Interstellar",
            subtitle: "Explorers travel through a wormhole.",
            posterOrProfilePath: "/interstellar.jpg",
            releaseYear: 2014,
            voteAverage: 8.4,
          },
        ],
      });

      const [upstreamUrl] = mockFetch.mock.calls[0] ?? [];
      expect(String(upstreamUrl)).toContain("/3/search/movie");
      expect(String(upstreamUrl)).toContain("page=2");
      expect(String(upstreamUrl)).toContain("language=hi-IN");
      expect(String(upstreamUrl)).toContain("region=IN");
    });

    it("supports tv mode with consistent normalized results and handles empty results", async () => {
      mockFetch
        .mockResolvedValueOnce(
          jsonResponse({
            page: 1,
            total_pages: 1,
            total_results: 1,
            results: [
              {
                id: 70523,
                name: "Dark",
                original_name: "Dark",
                overview: "   ",
                poster_path: null,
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
        )
        .mockResolvedValueOnce(
          jsonResponse({
            page: 1,
            total_pages: 0,
            total_results: 0,
            results: [],
          }),
        );

      const tvResponse = await GET(
        makeSearchRequest("query=Dark&type=tv&language=en"),
      );
      expect(tvResponse.status).toBe(200);
      const tvBody = await tvResponse.json();
      expect(tvBody).toEqual({
        query: "Dark",
        type: "tv",
        page: 1,
        totalPages: 1,
        totalResults: 1,
        results: [
          {
            id: 70523,
            resultType: "tv",
            title: "Dark",
            subtitle: null,
            posterOrProfilePath: null,
            releaseYear: 2017,
            voteAverage: 8.4,
          },
        ],
      });

      const emptyResponse = await GET(makeSearchRequest("query=NoSuchTitle999"));
      expect(emptyResponse.status).toBe(200);
      const emptyBody = await emptyResponse.json();
      expect(emptyBody).toEqual({
        query: "NoSuchTitle999",
        type: "multi",
        page: 1,
        totalPages: 0,
        totalResults: 0,
        results: [],
      });
    });
  });

  describe("Query validation", () => {
    it.each([
      ["missing query", "type=movie"],
      ["empty query", "query="],
      ["whitespace-only query", "query=%20%20%20"],
      ["oversized query", `query=${"a".repeat(201)}`],
      ["invalid search type", "query=Dune&type=person"],
      ["page zero", "query=Dune&page=0"],
      ["negative page", "query=Dune&page=-2"],
      ["non-integer page", "query=Dune&page=1.5"],
      ["non-numeric page", "query=Dune&page=abc"],
      ["page exceeding max 500", "query=Dune&page=501"],
      ["invalid language code", "query=Dune&language=english"],
      ["unsupported region code", "query=Dune&region=ZZ"],
      ["unexpected extra query key", "query=Dune&unknownParam=1"],
      ["duplicate query key", "query=Dune&query=Matrix"],
    ])("rejects %s with 400 without calling TMDB", async (_label, qs) => {
      const response = await GET(makeSearchRequest(qs));

      expect(response.status).toBe(400);
      expect(response.headers.get("Cache-Control")).toBe("private, no-store");
      const body = await response.json();
      expect(body.error).toBeDefined();
      expect(mockFetch).not.toHaveBeenCalled();
    });
  });

  describe("Rate limiting & Auth tier handling", () => {
    it("enforces guest sliding-window rate limits with 429 and Retry-After", async () => {
      const rateLimiter = new SlidingWindowRateLimiter({
        guest: { maxRequests: 1, windowMs: 60_000 },
        authenticated: { maxRequests: 5, windowMs: 60_000 },
      });

      mockFetch.mockImplementation(async () =>
        jsonResponse({
          page: 1,
          total_pages: 1,
          total_results: 0,
          results: [],
        }),
      );

      const first = await handleTmdbSearchGet(makeSearchRequest("query=Dune"), {
        rateLimiter,
      });
      expect(first.status).toBe(200);

      const second = await handleTmdbSearchGet(makeSearchRequest("query=Dune"), {
        rateLimiter,
      });
      expect(second.status).toBe(429);
      expect(second.headers.get("Retry-After")).toBeTruthy();
      expect(second.headers.get("Cache-Control")).toBe("private, no-store");

      const body = await second.json();
      expect(body.error.code).toBe("RATE_LIMITED");
      expect(mockFetch).toHaveBeenCalledTimes(1);
    });

    it("applies higher authenticated rate limit and falls back safely to guest tier on Auth outage", async () => {
      const rateLimiter = new SlidingWindowRateLimiter({
        guest: { maxRequests: 1, windowMs: 60_000 },
        authenticated: { maxRequests: 3, windowMs: 60_000 },
      });

      mockFetch.mockImplementation(async () =>
        jsonResponse({
          page: 1,
          total_pages: 1,
          total_results: 0,
          results: [],
        }),
      );

      mockGetAuthenticatedUser.mockResolvedValue({ id: "user-123" });
      expect(
        (await handleTmdbSearchGet(makeSearchRequest("query=Heat"), { rateLimiter }))
          .status,
      ).toBe(200);
      expect(
        (await handleTmdbSearchGet(makeSearchRequest("query=Heat"), { rateLimiter }))
          .status,
      ).toBe(200);

      // Transient Supabase Auth failure should fall back to guest tier, not 503 search
      mockGetAuthenticatedUser.mockRejectedValueOnce(
        new SupabaseAuthServiceError("Auth temporarily down"),
      );
      const fallbackRes = await handleTmdbSearchGet(
        makeSearchRequest("query=Heat"),
        { rateLimiter },
      );
      expect(fallbackRes.status).toBe(200);
    });
  });

  describe("Upstream TMDB error mapping & secret isolation", () => {
    it("returns 503 TMDB_NOT_CONFIGURED when TMDB_READ_ACCESS_TOKEN is missing", async () => {
      delete process.env.TMDB_READ_ACCESS_TOKEN;

      const response = await GET(makeSearchRequest("query=Dune"));

      expect(response.status).toBe(503);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_NOT_CONFIGURED");
      expect(mockFetch).not.toHaveBeenCalled();
    });

    it("maps invalid TMDB credentials (401) to 502 without leaking the token", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({ status_message: `Invalid token ${TEST_TMDB_TOKEN}` }, 401),
      );

      const response = await GET(makeSearchRequest("query=Dune"));

      expect(response.status).toBe(502);
      const rawText = await response.text();
      expect(rawText).not.toContain(TEST_TMDB_TOKEN);
      expect(JSON.parse(rawText).error.code).toBe("TMDB_INVALID_CREDENTIALS");
    });

    it("maps TMDB upstream 429 rate limit to 429 with Retry-After", async () => {
      mockFetch.mockImplementation(async () =>
        jsonResponse({ status_message: "Too Many Requests" }, 429, {
          "Retry-After": "12",
        }),
      );

      const response = await GET(makeSearchRequest("query=Dune"));

      expect(response.status).toBe(429);
      expect(response.headers.get("Retry-After")).toBeTruthy();
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_RATE_LIMITED");
    }, 15_000);

    it("maps TMDB upstream 5xx errors to 502 TMDB_UPSTREAM_ERROR", async () => {
      mockFetch.mockImplementation(async () =>
        jsonResponse({ status_message: "Upstream failure" }, 503),
      );

      const response = await GET(makeSearchRequest("query=Dune"));

      expect(response.status).toBe(502);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_UPSTREAM_ERROR");
    }, 15_000);

    it("maps malformed TMDB payloads to 502 TMDB_MALFORMED_RESPONSE", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({ page: "bad-page", results: "not-an-array" }, 200),
      );

      const response = await GET(makeSearchRequest("query=Dune"));

      expect(response.status).toBe(502);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_MALFORMED_RESPONSE");
    });

    it("maps TMDB timeouts (AbortError) to 504 TMDB_TIMEOUT", async () => {
      const abortErr = new DOMException("The operation was aborted", "AbortError");
      mockFetch.mockRejectedValue(abortErr);

      const response = await GET(makeSearchRequest("query=Dune"));

      expect(response.status).toBe(504);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_TIMEOUT");
    }, 15_000);
  });
});
