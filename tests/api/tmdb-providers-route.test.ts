import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GET } from "@/app/api/tmdb/providers/route";
import { SlidingWindowRateLimiter } from "@/lib/api/rate-limiter";
import {
  defaultTmdbProvidersRateLimiter,
  handleTmdbProvidersGet,
} from "@/lib/api/tmdb-providers-service";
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

const TEST_TMDB_TOKEN = "tmdb-providers-secret-token-never-expose";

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

function makeProvidersRequest(
  queryString = "",
  headers: Record<string, string> = {},
): Request {
  const suffix = queryString.length > 0 ? `?${queryString}` : "";
  return new Request(`https://cinemind.local/api/tmdb/providers${suffix}`, {
    method: "GET",
    headers: {
      "user-agent": "vitest-providers-client",
      ...headers,
    },
  });
}

describe("GET /api/tmdb/providers (Task 11.11.4)", () => {
  const originalEnv = { ...process.env };
  const originalFetch = global.fetch;
  const mockFetch = vi.fn<typeof fetch>();

  beforeEach(() => {
    vi.clearAllMocks();
    defaultTmdbProvidersRateLimiter.clear();
    process.env.TMDB_READ_ACCESS_TOKEN = TEST_TMDB_TOKEN;
    global.fetch = mockFetch;
    mockGetAuthenticatedUser.mockResolvedValue(null);
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    global.fetch = originalFetch;
    defaultTmdbProvidersRateLimiter.clear();
  });

  describe("Movie & TV regional availability and normalization", () => {
    it("defaults to region=IN and normalizes movie stream, rent, and buy providers with logo and priority sorting", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({
          id: 157336,
          results: {
            IN: {
              link: "https://www.themoviedb.org/movie/157336/watch?locale=IN",
              flatrate: [
                {
                  provider_id: 2336,
                  provider_name: "JioHotstar",
                  logo_path: null,
                  display_priority: 5,
                  display_priorities: { IN: 3 },
                },
                {
                  provider_id: 119,
                  provider_name: "Amazon Prime Video",
                  logo_path: "/prime.jpg",
                  display_priority: 10,
                  display_priorities: { IN: 1 },
                },
              ],
              rent: [
                {
                  provider_id: 3,
                  provider_name: "Google Play Movies",
                  logo_path: "/gplay.jpg",
                  display_priority: 12,
                },
              ],
              buy: [
                {
                  provider_id: 2,
                  provider_name: "Apple TV",
                  logo_path: "/apple.jpg",
                  display_priority: 8,
                },
              ],
            },
            US: {
              link: "https://www.themoviedb.org/movie/157336/watch?locale=US",
              flatrate: [
                {
                  provider_id: 15,
                  provider_name: "Hulu",
                  logo_path: "/hulu.jpg",
                  display_priority: 2,
                },
              ],
            },
          },
        }),
      );

      const response = await GET(makeProvidersRequest("id=157336&type=movie"));

      expect(response.status).toBe(200);
      expect(response.headers.get("Cache-Control")).toBe("private, no-store");
      expect(response.headers.get("Vary")).toBe("Cookie");
      expect(mockFetch).toHaveBeenCalledTimes(1);
      expect(String(mockFetch.mock.calls[0]?.[0])).toBe(
        "https://api.themoviedb.org/3/movie/157336/watch/providers",
      );

      const body = await response.json();
      expect(body).toEqual({
        tmdbId: 157336,
        mediaType: "movie",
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
          {
            providerId: 2336,
            providerName: "JioHotstar",
            logoPath: null,
            displayPriority: 3,
            categories: ["stream"],
            supportedMediaTypes: ["movie"],
          },
        ],
        rent: [
          {
            providerId: 3,
            providerName: "Google Play Movies",
            logoPath: "/gplay.jpg",
            displayPriority: 12,
            categories: ["rent"],
            supportedMediaTypes: ["movie"],
          },
        ],
        buy: [
          {
            providerId: 2,
            providerName: "Apple TV",
            logoPath: "/apple.jpg",
            displayPriority: 8,
            categories: ["buy"],
            supportedMediaTypes: ["movie"],
          },
        ],
      });
    });

    it("supports TV streaming, rental, and purchase providers for a requested region", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({
          id: 70523,
          results: {
            US: {
              link: "https://www.themoviedb.org/tv/70523/watch?locale=US",
              flatrate: [
                {
                  provider_id: 8,
                  provider_name: "Netflix",
                  logo_path: "/netflix.jpg",
                  display_priority: 1,
                },
              ],
              rent: [
                {
                  provider_id: 10,
                  provider_name: "Amazon Video",
                  logo_path: "/amazon-video.jpg",
                  display_priority: 4,
                },
              ],
              buy: [
                {
                  provider_id: 2,
                  provider_name: "Apple TV",
                  logo_path: "/apple.jpg",
                  display_priority: 6,
                },
              ],
            },
          },
        }),
      );

      const response = await GET(
        makeProvidersRequest("id=70523&type=tv&region=us"),
      );

      expect(response.status).toBe(200);
      expect(mockFetch).toHaveBeenCalledTimes(1);
      expect(String(mockFetch.mock.calls[0]?.[0])).toBe(
        "https://api.themoviedb.org/3/tv/70523/watch/providers",
      );

      const body = await response.json();
      expect(body.tmdbId).toBe(70523);
      expect(body.mediaType).toBe("tv");
      expect(body.region).toBe("US");
      expect(body.stream[0]).toMatchObject({
        providerId: 8,
        providerName: "Netflix",
        logoPath: "/netflix.jpg",
        displayPriority: 1,
        categories: ["stream"],
        supportedMediaTypes: ["tv"],
      });
      expect(body.rent[0]).toMatchObject({
        providerId: 10,
        providerName: "Amazon Video",
        categories: ["rent"],
        supportedMediaTypes: ["tv"],
      });
      expect(body.buy[0]).toMatchObject({
        providerId: 2,
        providerName: "Apple TV",
        categories: ["buy"],
        supportedMediaTypes: ["tv"],
      });
    });

    it("returns empty arrays and null link when requested region has no available providers", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({
          id: 70523,
          results: {
            GB: {
              link: "https://www.themoviedb.org/tv/70523/watch?locale=GB",
              flatrate: [
                {
                  provider_id: 8,
                  provider_name: "Netflix",
                  logo_path: "/netflix.jpg",
                },
              ],
            },
          },
        }),
      );

      const response = await GET(
        makeProvidersRequest("id=70523&type=tv&region=JP"),
      );

      expect(response.status).toBe(200);
      const body = await response.json();
      expect(body).toEqual({
        tmdbId: 70523,
        mediaType: "tv",
        region: "JP",
        link: null,
        stream: [],
        rent: [],
        buy: [],
      });
    });
  });

  describe("Query validation", () => {
    it.each([
      ["missing id", "type=movie"],
      ["zero id", "id=0&type=movie"],
      ["negative id", "id=-1&type=movie"],
      ["decimal id", "id=15.5&type=movie"],
      ["non-numeric id", "id=abc&type=movie"],
      ["overflow id", "id=2147483648&type=movie"],
      ["missing type", "id=157336"],
      ["invalid type all", "id=157336&type=all"],
      ["invalid type person", "id=157336&type=person"],
      ["unsupported region ZZ", "id=157336&type=movie&region=ZZ"],
      ["unsupported region DE", "id=157336&type=movie&region=DE"],
      ["malformed region 3 chars", "id=157336&type=movie&region=USA"],
      ["duplicate id param", "id=157336&id=27205&type=movie"],
      ["duplicate region param", "id=157336&type=movie&region=IN&region=US"],
      ["unexpected extra param", "id=157336&type=movie&language=en-US"],
    ])("rejects %s with 400 without calling TMDB", async (_label, qs) => {
      const response = await GET(makeProvidersRequest(qs));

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
        jsonResponse({ id: 157336, results: {} }),
      );

      // Guest: 1 allowed, 2nd returns 429 + Retry-After
      const g1 = await handleTmdbProvidersGet(
        makeProvidersRequest("id=157336&type=movie"),
        { rateLimiter },
      );
      expect(g1.status).toBe(200);

      const g2 = await handleTmdbProvidersGet(
        makeProvidersRequest("id=157336&type=movie"),
        { rateLimiter },
      );
      expect(g2.status).toBe(429);
      expect(g2.headers.get("Retry-After")).toBeTruthy();
      expect(g2.headers.get("Cache-Control")).toBe("private, no-store");
      expect((await g2.json()).error.code).toBe("RATE_LIMITED");

      // Authenticated user receives higher tier (3 requests allowed)
      mockGetAuthenticatedUser.mockResolvedValue({ id: "auth-provider-user" });
      expect(
        (
          await handleTmdbProvidersGet(
            makeProvidersRequest("id=157336&type=movie"),
            { rateLimiter },
          )
        ).status,
      ).toBe(200);
      expect(
        (
          await handleTmdbProvidersGet(
            makeProvidersRequest("id=157336&type=movie"),
            { rateLimiter },
          )
        ).status,
      ).toBe(200);

      // Transient Auth outage falls back to guest tier cleanly
      const fallbackLimiter = new SlidingWindowRateLimiter({
        guest: { maxRequests: 1, windowMs: 60_000 },
        authenticated: { maxRequests: 3, windowMs: 60_000 },
      });
      mockGetAuthenticatedUser.mockRejectedValue(
        new SupabaseAuthServiceError("Supabase Auth unreachable"),
      );
      const fallbackAllowed = await handleTmdbProvidersGet(
        makeProvidersRequest("id=157336&type=movie"),
        { rateLimiter: fallbackLimiter },
      );
      expect(fallbackAllowed.status).toBe(200);
      const fallbackLimited = await handleTmdbProvidersGet(
        makeProvidersRequest("id=157336&type=movie"),
        { rateLimiter: fallbackLimiter },
      );
      expect(fallbackLimited.status).toBe(429);
    });
  });

  describe("Upstream TMDB error mapping & secret isolation", () => {
    it("returns 503 TMDB_NOT_CONFIGURED when TMDB_READ_ACCESS_TOKEN is missing", async () => {
      delete process.env.TMDB_READ_ACCESS_TOKEN;

      const response = await GET(makeProvidersRequest("id=157336&type=movie"));

      expect(response.status).toBe(503);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_NOT_CONFIGURED");
      expect(mockFetch).not.toHaveBeenCalled();
    });

    it("maps upstream 401 to 502 TMDB_INVALID_CREDENTIALS without leaking token or stack traces", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse(
          {
            status_message: `Rejected bearer ${TEST_TMDB_TOKEN} stack D:\\CineMind\\secret`,
          },
          401,
        ),
      );

      const response = await GET(makeProvidersRequest("id=157336&type=movie"));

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
          "Retry-After": "11",
        }),
      );

      const response = await GET(makeProvidersRequest("id=157336&type=movie"));

      expect(response.status).toBe(429);
      expect(response.headers.get("Retry-After")).toBeTruthy();
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_RATE_LIMITED");
    }, 15_000);

    it("maps upstream 5xx errors to 502 TMDB_UPSTREAM_ERROR", async () => {
      mockFetch.mockImplementation(async () =>
        jsonResponse({ status_message: "Upstream error" }, 503),
      );

      const response = await GET(makeProvidersRequest("id=70523&type=tv"));

      expect(response.status).toBe(502);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_UPSTREAM_ERROR");
    }, 15_000);

    it("maps malformed upstream provider responses to 502 TMDB_MALFORMED_RESPONSE", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({ results: "invalid-results-map" }, 200),
      );

      const response = await GET(makeProvidersRequest("id=157336&type=movie"));

      expect(response.status).toBe(502);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_MALFORMED_RESPONSE");
    });

    it("maps upstream timeouts (AbortError) to 504 TMDB_TIMEOUT", async () => {
      const abortErr = new DOMException("Timed out", "AbortError");
      mockFetch.mockRejectedValue(abortErr);

      const response = await GET(makeProvidersRequest("id=70523&type=tv"));

      expect(response.status).toBe(504);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_TIMEOUT");
    }, 15_000);
  });
});
