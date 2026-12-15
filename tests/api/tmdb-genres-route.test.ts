import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GET } from "@/app/api/tmdb/genres/route";
import { SlidingWindowRateLimiter } from "@/lib/api/rate-limiter";
import {
  defaultTmdbGenresRateLimiter,
  handleTmdbGenresGet,
} from "@/lib/api/tmdb-genres-service";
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

const TEST_TMDB_TOKEN = "tmdb-genres-secret-token-never-expose";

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

function makeGenresRequest(
  queryString = "",
  headers: Record<string, string> = {},
): Request {
  const suffix = queryString.length > 0 ? `?${queryString}` : "";
  return new Request(`https://cinemind.local/api/tmdb/genres${suffix}`, {
    method: "GET",
    headers: {
      "user-agent": "vitest-genres-client",
      ...headers,
    },
  });
}

const SAMPLE_MOVIE_GENRES = [
  { id: 28, name: "Action" },
  { id: 12, name: "Adventure" },
  { id: 35, name: "Comedy" },
  { id: 14, name: "Fantasy" },
  { id: 878, name: "Science Fiction" },
  { id: 10752, name: "War" },
];

const SAMPLE_TV_GENRES = [
  { id: 10759, name: "Action & Adventure" },
  { id: 35, name: "Comedy" },
  { id: 10765, name: "Sci-Fi & Fantasy" },
  { id: 10768, name: "War & Politics" },
];

describe("GET /api/tmdb/genres (Task 11.11.3)", () => {
  const originalEnv = { ...process.env };
  const originalFetch = global.fetch;
  const mockFetch = vi.fn<typeof fetch>();

  beforeEach(() => {
    vi.clearAllMocks();
    defaultTmdbGenresRateLimiter.clear();
    process.env.TMDB_READ_ACCESS_TOKEN = TEST_TMDB_TOKEN;
    global.fetch = mockFetch;
    mockGetAuthenticatedUser.mockResolvedValue(null);
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    global.fetch = originalFetch;
    defaultTmdbGenresRateLimiter.clear();
  });

  describe("Genre endpoints & canonical cross-media mapping", () => {
    it("defaults to type=both and language=en-US, avoids duplicate TMDB requests, and preserves original IDs + canonical mapping", async () => {
      mockFetch.mockImplementation(async (input) => {
        const url = String(input);
        if (url.includes("/genre/movie/list")) {
          return jsonResponse({ genres: SAMPLE_MOVIE_GENRES });
        }
        if (url.includes("/genre/tv/list")) {
          return jsonResponse({ genres: SAMPLE_TV_GENRES });
        }
        throw new Error(`Unexpected URL: ${url}`);
      });

      const response = await GET(makeGenresRequest());

      expect(response.status).toBe(200);
      expect(response.headers.get("Cache-Control")).toBe("private, no-store");
      expect(response.headers.get("Vary")).toBe("Cookie");
      expect(mockFetch).toHaveBeenCalledTimes(2);

      const calledUrls = mockFetch.mock.calls.map(([url]) => String(url));
      expect(
        calledUrls.some((u) =>
          u.includes("/3/genre/movie/list?language=en-US"),
        ),
      ).toBe(true);
      expect(
        calledUrls.some((u) => u.includes("/3/genre/tv/list?language=en-US")),
      ).toBe(true);

      const body = await response.json();
      expect(body.type).toBe("both");
      expect(body.language).toBe("en-US");
      expect(body.dimensionWeights).toEqual({
        exact: 0.7,
        canonicalBridge: 0.3,
      });

      // Preserves distinct raw TMDB IDs without collapsing them
      expect(body.movieGenres.map((g: { id: number }) => g.id)).toEqual([
        28, 12, 35, 14, 878, 10752,
      ]);
      expect(body.tvGenres.map((g: { id: number }) => g.id)).toEqual([
        10759, 35, 10765, 10768,
      ]);

      const sciFi = body.unifiedGenres.find(
        (g: { id: number }) => g.id === 878,
      );
      const fantasy = body.unifiedGenres.find(
        (g: { id: number }) => g.id === 14,
      );
      const tvSciFiFantasy = body.unifiedGenres.find(
        (g: { id: number }) => g.id === 10765,
      );
      const comedy = body.unifiedGenres.find(
        (g: { id: number }) => g.id === 35,
      );

      expect(sciFi).toMatchObject({
        id: 878,
        name: "Science Fiction",
        sourceType: "movie",
        canonicalGroup: "sci_fi_fantasy",
        movieIds: [878],
        tvIds: [10765],
      });
      expect(fantasy).toMatchObject({
        id: 14,
        name: "Fantasy",
        sourceType: "movie",
        canonicalGroup: "sci_fi_fantasy",
        movieIds: [14],
        tvIds: [10765],
      });
      expect(tvSciFiFantasy).toMatchObject({
        id: 10765,
        name: "Sci-Fi & Fantasy",
        sourceType: "tv",
        canonicalGroup: "sci_fi_fantasy",
        movieIds: [878, 14],
        tvIds: [10765],
      });
      expect(comedy).toMatchObject({
        id: 35,
        name: "Comedy",
        sourceType: "shared",
        canonicalGroup: "comedy",
        movieIds: [35],
        tvIds: [35],
      });

      const sciFiMapping = body.canonicalMappings.find(
        (m: { canonicalGroup: string }) =>
          m.canonicalGroup === "sci_fi_fantasy",
      );
      expect(sciFiMapping).toEqual({
        canonicalGroup: "sci_fi_fantasy",
        label: "Sci-Fi & Fantasy",
        movieIds: [878, 14],
        tvIds: [10765],
      });
    });

    it("supports movie-only genre requests without calling TV genre endpoint", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({ genres: SAMPLE_MOVIE_GENRES }),
      );

      const response = await GET(makeGenresRequest("type=movie"));

      expect(response.status).toBe(200);
      expect(mockFetch).toHaveBeenCalledTimes(1);
      expect(String(mockFetch.mock.calls[0]?.[0])).toContain(
        "/3/genre/movie/list?language=en-US",
      );

      const body = await response.json();
      expect(body.type).toBe("movie");
      expect(body.movieGenres).toHaveLength(SAMPLE_MOVIE_GENRES.length);
      expect(body.tvGenres).toEqual([]);
      expect(body.unifiedGenres).toEqual(body.movieGenres);
    });

    it("supports tv-only genre requests with validated language parameter", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({
          genres: [
            { id: 10759, name: "एक्शन और एडवेंचर" },
            { id: 10765, name: "साइंस फिक्शन और फैंटेसी" },
          ],
        }),
      );

      const response = await GET(makeGenresRequest("type=tv&language=hi-IN"));

      expect(response.status).toBe(200);
      expect(mockFetch).toHaveBeenCalledTimes(1);
      expect(String(mockFetch.mock.calls[0]?.[0])).toContain(
        "/3/genre/tv/list?language=hi-IN",
      );

      const body = await response.json();
      expect(body.type).toBe("tv");
      expect(body.language).toBe("hi-IN");
      expect(body.movieGenres).toEqual([]);
      expect(body.tvGenres[1]).toMatchObject({
        id: 10765,
        name: "साइंस फिक्शन और फैंटेसी",
        sourceType: "tv",
        canonicalGroup: "sci_fi_fantasy",
      });
    });
  });

  describe("Query validation", () => {
    it.each([
      ["invalid type all", "type=all"],
      ["invalid type unknown", "type=anime"],
      ["invalid language word", "language=english"],
      ["invalid language underscore", "language=en_US"],
      ["invalid language numeric", "language=123"],
      ["duplicate type parameter", "type=movie&type=tv"],
      ["duplicate language parameter", "language=en&language=hi"],
      ["unexpected query parameter region", "region=IN"],
      ["unexpected query parameter unknown", "foo=bar"],
    ])("rejects %s with 400 without calling TMDB", async (_label, qs) => {
      const response = await GET(makeGenresRequest(qs));

      expect(response.status).toBe(400);
      expect(response.headers.get("Cache-Control")).toBe("private, no-store");
      expect(response.headers.get("Vary")).toBe("Cookie");
      const body = await response.json();
      expect(body.error.code).toBe("INVALID_REQUEST");
      expect(mockFetch).not.toHaveBeenCalled();
    });
  });

  describe("Rate limiting & Auth tier handling", () => {
    it("enforces guest and authenticated rate limits and falls back safely to guest tier on Auth outage", async () => {
      const rateLimiter = new SlidingWindowRateLimiter({
        guest: { maxRequests: 1, windowMs: 60_000 },
        authenticated: { maxRequests: 3, windowMs: 60_000 },
      });

      mockFetch.mockImplementation(async () =>
        jsonResponse({ genres: [{ id: 28, name: "Action" }] }),
      );

      // Guest: 1 allowed, 2nd rate-limited
      const g1 = await handleTmdbGenresGet(makeGenresRequest("type=movie"), {
        rateLimiter,
      });
      expect(g1.status).toBe(200);

      const g2 = await handleTmdbGenresGet(makeGenresRequest("type=movie"), {
        rateLimiter,
      });
      expect(g2.status).toBe(429);
      expect(g2.headers.get("Retry-After")).toBeTruthy();
      expect(g2.headers.get("Cache-Control")).toBe("private, no-store");
      expect((await g2.json()).error.code).toBe("RATE_LIMITED");

      // Authenticated user gets higher tier (up to 3)
      mockGetAuthenticatedUser.mockResolvedValue({ id: "auth-user-1" });
      expect(
        (
          await handleTmdbGenresGet(makeGenresRequest("type=movie"), {
            rateLimiter,
          })
        ).status,
      ).toBe(200);
      expect(
        (
          await handleTmdbGenresGet(makeGenresRequest("type=movie"), {
            rateLimiter,
          })
        ).status,
      ).toBe(200);

      // Auth outage falls safely back to guest tier (tested with fresh bucket)
      const fallbackLimiter = new SlidingWindowRateLimiter({
        guest: { maxRequests: 1, windowMs: 60_000 },
        authenticated: { maxRequests: 3, windowMs: 60_000 },
      });
      mockGetAuthenticatedUser.mockRejectedValue(
        new SupabaseAuthServiceError("Supabase Auth timeout"),
      );
      const fallbackRes = await handleTmdbGenresGet(
        makeGenresRequest("type=movie"),
        { rateLimiter: fallbackLimiter },
      );
      expect(fallbackRes.status).toBe(200);
      const fallbackLimited = await handleTmdbGenresGet(
        makeGenresRequest("type=movie"),
        { rateLimiter: fallbackLimiter },
      );
      expect(fallbackLimited.status).toBe(429);
    });
  });

  describe("Upstream TMDB error mapping & secret isolation", () => {
    it("returns 503 TMDB_NOT_CONFIGURED when TMDB_READ_ACCESS_TOKEN is missing", async () => {
      delete process.env.TMDB_READ_ACCESS_TOKEN;

      const response = await GET(makeGenresRequest());

      expect(response.status).toBe(503);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_NOT_CONFIGURED");
      expect(mockFetch).not.toHaveBeenCalled();
    });

    it("maps upstream 401 to 502 TMDB_INVALID_CREDENTIALS without leaking token or stack traces", async () => {
      mockFetch.mockImplementation(async () =>
        jsonResponse(
          {
            status_message: `Unauthorized bearer ${TEST_TMDB_TOKEN} at stack D:\\CineMind`,
          },
          401,
        ),
      );

      const response = await GET(makeGenresRequest("type=movie"));

      expect(response.status).toBe(502);
      const rawText = await response.text();
      expect(rawText).not.toContain(TEST_TMDB_TOKEN);
      expect(rawText).not.toContain("D:\\CineMind");
      expect(rawText).not.toContain("stack");
      expect(JSON.parse(rawText).error.code).toBe("TMDB_INVALID_CREDENTIALS");
    });

    it("maps upstream 429 rate limit to 429 TMDB_RATE_LIMITED with Retry-After", async () => {
      mockFetch.mockImplementation(async () =>
        jsonResponse({ status_message: "Too Many Requests" }, 429, {
          "Retry-After": "8",
        }),
      );

      const response = await GET(makeGenresRequest("type=movie"));

      expect(response.status).toBe(429);
      expect(response.headers.get("Retry-After")).toBeTruthy();
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_RATE_LIMITED");
    }, 15_000);

    it("maps upstream 5xx errors to 502 TMDB_UPSTREAM_ERROR", async () => {
      mockFetch.mockImplementation(async () =>
        jsonResponse({ status_message: "Internal TMDB error" }, 503),
      );

      const response = await GET(makeGenresRequest("type=movie"));

      expect(response.status).toBe(502);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_UPSTREAM_ERROR");
    }, 15_000);

    it("maps malformed upstream genre payloads to 502 TMDB_MALFORMED_RESPONSE", async () => {
      mockFetch.mockImplementation(async () =>
        jsonResponse({ genres: [{ id: "bad-id", name: 42 }] }, 200),
      );

      const response = await GET(makeGenresRequest("type=tv"));

      expect(response.status).toBe(502);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_MALFORMED_RESPONSE");
    });

    it("maps upstream timeout (AbortError) to 504 TMDB_TIMEOUT", async () => {
      const abortErr = new DOMException("Request timed out", "AbortError");
      mockFetch.mockRejectedValue(abortErr);

      const response = await GET(makeGenresRequest("type=movie"));

      expect(response.status).toBe(504);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_TIMEOUT");
    }, 15_000);
  });
});
