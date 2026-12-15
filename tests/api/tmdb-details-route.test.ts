import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GET } from "@/app/api/tmdb/details/route";
import { SlidingWindowRateLimiter } from "@/lib/api/rate-limiter";
import {
  defaultTmdbDetailsRateLimiter,
  handleTmdbDetailsGet,
} from "@/lib/api/tmdb-details-service";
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

const TEST_TMDB_TOKEN = "tmdb-details-secret-token-do-not-leak";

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

function makeDetailsRequest(
  queryString: string,
  headers: Record<string, string> = {},
): Request {
  const suffix = queryString.length > 0 ? `?${queryString}` : "";
  return new Request(`https://cinemind.local/api/tmdb/details${suffix}`, {
    method: "GET",
    headers: {
      "user-agent": "vitest-details-client",
      ...headers,
    },
  });
}

describe("GET /api/tmdb/details (Task 11.11.2)", () => {
  const originalEnv = { ...process.env };
  const originalFetch = global.fetch;
  const mockFetch = vi.fn<typeof fetch>();

  beforeEach(() => {
    vi.clearAllMocks();
    defaultTmdbDetailsRateLimiter.clear();
    process.env.TMDB_READ_ACCESS_TOKEN = TEST_TMDB_TOKEN;
    global.fetch = mockFetch;
    mockGetAuthenticatedUser.mockResolvedValue(null);
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    global.fetch = originalFetch;
    defaultTmdbDetailsRateLimiter.clear();
  });

  describe("Movie and TV details normalization", () => {
    it("fetches movie details in a single append_to_response request with trailer, credits, related titles, and regional providers", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({
          id: 157336,
          title: "Interstellar",
          original_title: "Interstellar",
          overview: "Mankind was born on Earth. It was never meant to die here.",
          tagline: "Mankind was born on Earth.",
          poster_path: "/interstellar.jpg",
          backdrop_path: "/interstellar-bg.jpg",
          release_date: "2014-11-05",
          runtime: 169,
          status: "Released",
          genres: [
            { id: 12, name: "Adventure" },
            { id: 18, name: "Drama" },
            { id: 878, name: "Science Fiction" },
          ],
          original_language: "en",
          vote_average: 8.4,
          vote_count: 34500,
          popularity: 182.4,
          videos: {
            results: [
              {
                id: "v-malicious",
                key: "bad/key?evil=1",
                name: "Invalid Key Trailer",
                site: "YouTube",
                type: "Trailer",
                official: true,
              },
              {
                id: "v-unofficial",
                key: "abc123XYZ00",
                name: "Fan Cut Trailer",
                site: "YouTube",
                type: "Trailer",
                official: false,
              },
              {
                id: "v-official",
                key: "zSWdZVtXT7E",
                name: "Official Main Trailer",
                site: "YouTube",
                type: "Trailer",
                official: true,
              },
            ],
          },
          credits: {
            cast: Array.from({ length: 15 }, (_, idx) => ({
              id: 100 + idx,
              name: `Actor ${15 - idx}`,
              character: `Role ${15 - idx}`,
              profile_path: idx === 0 ? null : `/actor-${idx}.jpg`,
              order: 14 - idx,
            })),
            crew: [
              {
                id: 525,
                name: "Christopher Nolan",
                job: "Director",
                department: "Directing",
              },
              {
                id: 999,
                name: "Hans Zimmer",
                job: "Original Music Composer",
                department: "Sound",
              },
            ],
          },
          "watch/providers": {
            results: {
              IN: {
                link: "https://www.themoviedb.org/movie/157336/watch?locale=IN",
                flatrate: [
                  {
                    provider_id: 119,
                    provider_name: "Amazon Prime Video",
                    logo_path: "/prime.jpg",
                    display_priority: 2,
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
                    display_priority: 9,
                  },
                ],
              },
            },
          },
          similar: {
            page: 1,
            total_pages: 1,
            total_results: 1,
            results: [
              {
                id: 286217,
                title: "The Martian",
                original_title: "The Martian",
                overview: "Stranded on Mars.",
                poster_path: "/martian.jpg",
                backdrop_path: null,
                release_date: "2015-09-30",
                genre_ids: [18, 12, 878],
                original_language: "en",
                vote_average: 7.7,
                vote_count: 19000,
                popularity: 74,
              },
            ],
          },
          recommendations: {
            page: 1,
            total_pages: 1,
            total_results: 2,
            results: [
              {
                id: 27205,
                title: "Inception",
                original_title: "Inception",
                overview: "Dream espionage.",
                poster_path: "/inception.jpg",
                backdrop_path: null,
                release_date: "2010-07-16",
                genre_ids: [28, 878],
                original_language: "en",
                vote_average: 8.4,
                vote_count: 35000,
                popularity: 120,
              },
              {
                id: 286217,
                title: "The Martian",
                original_title: "The Martian",
                overview: "Stranded on Mars.",
                poster_path: "/martian.jpg",
                backdrop_path: null,
                release_date: "2015-09-30",
                genre_ids: [18, 12, 878],
                original_language: "en",
                vote_average: 7.7,
                vote_count: 19000,
                popularity: 74,
              },
            ],
          },
        }),
      );

      const response = await GET(
        makeDetailsRequest("id=157336&type=movie&language=en-US&region=in"),
      );

      expect(response.status).toBe(200);
      expect(response.headers.get("Cache-Control")).toBe("private, no-store");
      expect(response.headers.get("Vary")).toBe("Cookie");
      expect(mockFetch).toHaveBeenCalledTimes(1);

      const [upstreamUrl] = mockFetch.mock.calls[0] ?? [];
      expect(String(upstreamUrl)).toContain("/3/movie/157336");
      expect(String(upstreamUrl)).toContain(
        "append_to_response=videos%2Cwatch%2Fproviders%2Ccredits%2Crecommendations%2Csimilar",
      );
      expect(String(upstreamUrl)).toContain("language=en-US");

      const body = await response.json();
      expect(body).toMatchObject({
        tmdbId: 157336,
        mediaType: "movie",
        title: "Interstellar",
        tagline: "Mankind was born on Earth.",
        releaseDate: "2014-11-05",
        releaseYear: 2014,
        runtimeMinutes: 169,
        numberOfSeasons: null,
        numberOfEpisodes: null,
        status: "Released",
        genres: [
          { id: 12, name: "Adventure" },
          { id: 18, name: "Drama" },
          { id: 878, name: "Science Fiction" },
        ],
        genreIds: [12, 18, 878],
        originalLanguage: "en",
        voteAverage: 8.4,
        voteCount: 34500,
        directorsAndCreators: ["Christopher Nolan"],
        trailer: {
          key: "zSWdZVtXT7E",
          name: "Official Main Trailer",
          embedUrl:
            "https://www.youtube-nocookie.com/embed/zSWdZVtXT7E?rel=0&modestbranding=1",
          official: true,
          videoType: "Trailer",
        },
      });

      // Cast is sorted by ascending order and capped to 12 entries
      expect(body.cast).toHaveLength(12);
      expect(body.cast[0].order).toBe(0);
      expect(body.cast[11].order).toBe(11);

      // Similar, recommendations, and deduplicated union
      expect(body.similarTitles.map((m: { tmdbId: number }) => m.tmdbId)).toEqual([
        286217,
      ]);
      expect(
        body.recommendations.map((m: { tmdbId: number }) => m.tmdbId),
      ).toEqual([27205, 286217]);
      expect(
        body.similarRecommendations.map((m: { tmdbId: number }) => m.tmdbId),
      ).toEqual([27205, 286217]);

      // Regional OTT providers
      expect(body.watchProviders.region).toBe("IN");
      expect(body.watchProviders.link).toBe(
        "https://www.themoviedb.org/movie/157336/watch?locale=IN",
      );
      expect(body.watchProviders.stream[0]).toMatchObject({
        providerId: 119,
        providerName: "Amazon Prime Video",
        categories: ["stream"],
      });
      expect(body.watchProviders.rent[0]).toMatchObject({
        providerId: 3,
        providerName: "Google Play Movies",
        categories: ["rent"],
      });
      expect(body.watchProviders.buy[0]).toMatchObject({
        providerId: 2,
        providerName: "Apple TV",
        categories: ["buy"],
      });
    });

    it("fetches TV details with creators, seasons/episodes, empty unavailable region providers, and null trailer when absent", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({
          id: 70523,
          name: "Dark",
          original_name: "Dark",
          overview: "A missing child sets four families on a frantic hunt.",
          tagline: null,
          poster_path: "/dark.jpg",
          backdrop_path: null,
          first_air_date: "2017-12-01",
          episode_run_time: [53],
          number_of_seasons: 3,
          number_of_episodes: 26,
          status: "Ended",
          genres: [
            { id: 80, name: "Crime" },
            { id: 10765, name: "Sci-Fi & Fantasy" },
          ],
          original_language: "de",
          vote_average: 8.4,
          vote_count: 6500,
          popularity: 95,
          created_by: [
            { id: 10, name: "Baran bo Odar" },
            { id: 11, name: "Jantje Friese" },
          ],
          videos: {
            results: [
              {
                id: "v-vimeo",
                key: "12345678",
                name: "Vimeo Promo",
                site: "Vimeo",
                type: "Trailer",
                official: true,
              },
            ],
          },
          credits: {
            cast: [
              {
                id: 50,
                name: "Louis Hofmann",
                character: "Jonas Kahnwald",
                profile_path: "/jonas.jpg",
                order: 0,
              },
            ],
            crew: [],
          },
          "watch/providers": {
            results: {
              US: {
                flatrate: [
                  {
                    provider_id: 8,
                    provider_name: "Netflix",
                    logo_path: "/netflix.jpg",
                    display_priority: 1,
                  },
                ],
              },
            },
          },
          similar: { page: 1, total_pages: 0, total_results: 0, results: [] },
          recommendations: {
            page: 1,
            total_pages: 0,
            total_results: 0,
            results: [],
          },
        }),
      );

      // Default region IN is absent in watch/providers above
      const response = await GET(makeDetailsRequest("id=70523&type=tv"));

      expect(response.status).toBe(200);
      expect(mockFetch).toHaveBeenCalledTimes(1);
      expect(String(mockFetch.mock.calls[0]?.[0])).toContain("/3/tv/70523");

      const body = await response.json();
      expect(body).toMatchObject({
        tmdbId: 70523,
        mediaType: "tv",
        title: "Dark",
        releaseDate: "2017-12-01",
        releaseYear: 2017,
        runtimeMinutes: 53,
        numberOfSeasons: 3,
        numberOfEpisodes: 26,
        status: "Ended",
        tagline: null,
        backdropPath: null,
        trailer: null,
        directorsAndCreators: ["Baran bo Odar", "Jantje Friese"],
        watchProviders: {
          region: "IN",
          link: null,
          stream: [],
          rent: [],
          buy: [],
        },
        similarTitles: [],
        recommendations: [],
        similarRecommendations: [],
      });
    });
  });

  describe("Query validation", () => {
    it.each([
      ["missing id", "type=movie"],
      ["zero id", "id=0&type=movie"],
      ["negative id", "id=-10&type=movie"],
      ["decimal id", "id=10.5&type=movie"],
      ["non-numeric id", "id=inception&type=movie"],
      ["overflow id", "id=2147483648&type=movie"],
      ["missing type", "id=157336"],
      ["invalid type all", "id=157336&type=all"],
      ["invalid type person", "id=157336&type=person"],
      ["invalid language", "id=157336&type=movie&language=english"],
      ["malformed language tag", "id=157336&type=movie&language=en_US"],
      ["unsupported region", "id=157336&type=movie&region=ZZ"],
      ["unexpected extra param", "id=157336&type=movie&foo=bar"],
      ["duplicate id param", "id=157336&id=27205&type=movie"],
    ])("rejects %s with 400 without calling TMDB", async (_label, qs) => {
      const response = await GET(makeDetailsRequest(qs));

      expect(response.status).toBe(400);
      expect(response.headers.get("Cache-Control")).toBe("private, no-store");
      expect(response.headers.get("Vary")).toBe("Cookie");
      const body = await response.json();
      expect(body.error.code).toBe("INVALID_REQUEST");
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
          id: 157336,
          title: "Interstellar",
          overview: "Space.",
        }),
      );

      const first = await handleTmdbDetailsGet(
        makeDetailsRequest("id=157336&type=movie"),
        { rateLimiter },
      );
      expect(first.status).toBe(200);

      const second = await handleTmdbDetailsGet(
        makeDetailsRequest("id=157336&type=movie"),
        { rateLimiter },
      );
      expect(second.status).toBe(429);
      expect(second.headers.get("Retry-After")).toBeTruthy();
      expect(second.headers.get("Cache-Control")).toBe("private, no-store");
      const body = await second.json();
      expect(body.error.code).toBe("RATE_LIMITED");
      expect(mockFetch).toHaveBeenCalledTimes(1);
    });

    it("grants authenticated tier and falls back safely to guest tier during Supabase Auth outage", async () => {
      const rateLimiter = new SlidingWindowRateLimiter({
        guest: { maxRequests: 1, windowMs: 60_000 },
        authenticated: { maxRequests: 3, windowMs: 60_000 },
      });

      mockFetch.mockImplementation(async () =>
        jsonResponse({
          id: 157336,
          title: "Interstellar",
          overview: "Space.",
        }),
      );

      mockGetAuthenticatedUser.mockResolvedValue({ id: "user-abc" });
      expect(
        (
          await handleTmdbDetailsGet(
            makeDetailsRequest("id=157336&type=movie"),
            { rateLimiter },
          )
        ).status,
      ).toBe(200);
      expect(
        (
          await handleTmdbDetailsGet(
            makeDetailsRequest("id=157336&type=movie"),
            { rateLimiter },
          )
        ).status,
      ).toBe(200);

      mockGetAuthenticatedUser.mockRejectedValueOnce(
        new SupabaseAuthServiceError("Auth service unavailable"),
      );
      const fallbackRes = await handleTmdbDetailsGet(
        makeDetailsRequest("id=157336&type=movie"),
        { rateLimiter },
      );
      expect(fallbackRes.status).toBe(200);
    });
  });

  describe("Upstream TMDB error mapping & secret isolation", () => {
    it("returns 503 TMDB_NOT_CONFIGURED when TMDB_READ_ACCESS_TOKEN is missing", async () => {
      delete process.env.TMDB_READ_ACCESS_TOKEN;

      const response = await GET(makeDetailsRequest("id=157336&type=movie"));

      expect(response.status).toBe(503);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_NOT_CONFIGURED");
      expect(mockFetch).not.toHaveBeenCalled();
    });

    it("maps upstream 401 to 502 TMDB_INVALID_CREDENTIALS without leaking the token", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse(
          { status_message: `Rejected bearer ${TEST_TMDB_TOKEN}` },
          401,
        ),
      );

      const response = await GET(makeDetailsRequest("id=157336&type=movie"));

      expect(response.status).toBe(502);
      const rawText = await response.text();
      expect(rawText).not.toContain(TEST_TMDB_TOKEN);
      expect(JSON.parse(rawText).error.code).toBe("TMDB_INVALID_CREDENTIALS");
    });

    it("maps upstream 404 to 404 TMDB_NOT_FOUND", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({ status_message: "The resource could not be found." }, 404),
      );

      const response = await GET(makeDetailsRequest("id=999999999&type=movie"));

      expect(response.status).toBe(404);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_NOT_FOUND");
    });

    it("maps upstream 429 rate limit to 429 TMDB_RATE_LIMITED with Retry-After", async () => {
      mockFetch.mockImplementation(async () =>
        jsonResponse({ status_message: "Too Many Requests" }, 429, {
          "Retry-After": "9",
        }),
      );

      const response = await GET(makeDetailsRequest("id=157336&type=movie"));

      expect(response.status).toBe(429);
      expect(response.headers.get("Retry-After")).toBeTruthy();
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_RATE_LIMITED");
    }, 15_000);

    it("maps upstream 5xx errors to 502 TMDB_UPSTREAM_ERROR", async () => {
      mockFetch.mockImplementation(async () =>
        jsonResponse({ status_message: "Internal TMDB error" }, 503),
      );

      const response = await GET(makeDetailsRequest("id=157336&type=movie"));

      expect(response.status).toBe(502);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_UPSTREAM_ERROR");
    }, 15_000);

    it("maps malformed TMDB details payloads to 502 TMDB_MALFORMED_RESPONSE", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({ id: "invalid-id", title: 123 }, 200),
      );

      const response = await GET(makeDetailsRequest("id=157336&type=movie"));

      expect(response.status).toBe(502);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_MALFORMED_RESPONSE");
    });

    it("maps upstream timeout (AbortError) to 504 TMDB_TIMEOUT", async () => {
      const abortErr = new DOMException("Request timed out", "AbortError");
      mockFetch.mockRejectedValue(abortErr);

      const response = await GET(makeDetailsRequest("id=157336&type=movie"));

      expect(response.status).toBe(504);
      const body = await response.json();
      expect(body.error.code).toBe("TMDB_TIMEOUT");
    }, 15_000);
  });
});
