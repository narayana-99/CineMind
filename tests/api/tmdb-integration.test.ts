import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GET as detailsGet } from "@/app/api/tmdb/details/route";
import { GET as genresGet } from "@/app/api/tmdb/genres/route";
import { GET as providersGet } from "@/app/api/tmdb/providers/route";
import { GET as searchGet } from "@/app/api/tmdb/search/route";
import { SlidingWindowRateLimiter } from "@/lib/api/rate-limiter";
import {
  defaultTmdbDetailsRateLimiter,
  handleTmdbDetailsGet,
} from "@/lib/api/tmdb-details-service";
import {
  defaultTmdbGenresRateLimiter,
  handleTmdbGenresGet,
} from "@/lib/api/tmdb-genres-service";
import {
  defaultTmdbProvidersRateLimiter,
  handleTmdbProvidersGet,
} from "@/lib/api/tmdb-providers-service";
import {
  defaultTmdbSearchRateLimiter,
  handleTmdbSearchGet,
} from "@/lib/api/tmdb-search-service";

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

const TEST_TMDB_TOKEN = "tmdb-cross-endpoint-secret-token";

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeRequest(pathAndQuery: string): Request {
  return new Request(`https://cinemind.local${pathAndQuery}`, {
    method: "GET",
    headers: { "user-agent": "vitest-integration-suite" },
  });
}

describe("TMDB Catalog API Cross-Endpoint Integration (Task 11.11.5)", () => {
  const originalEnv = { ...process.env };
  const originalFetch = global.fetch;
  const mockFetch = vi.fn<typeof fetch>();

  beforeEach(() => {
    vi.clearAllMocks();
    defaultTmdbSearchRateLimiter.clear();
    defaultTmdbDetailsRateLimiter.clear();
    defaultTmdbGenresRateLimiter.clear();
    defaultTmdbProvidersRateLimiter.clear();
    process.env.TMDB_READ_ACCESS_TOKEN = TEST_TMDB_TOKEN;
    global.fetch = mockFetch;
    mockGetAuthenticatedUser.mockResolvedValue(null);
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    global.fetch = originalFetch;
    defaultTmdbSearchRateLimiter.clear();
    defaultTmdbDetailsRateLimiter.clear();
    defaultTmdbGenresRateLimiter.clear();
    defaultTmdbProvidersRateLimiter.clear();
  });

  it("Workflow A: searches for a movie and resolves consistent movie details from its TMDB ID", async () => {
    mockFetch.mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/3/search/movie")) {
        return jsonResponse({
          page: 1,
          total_pages: 1,
          total_results: 1,
          results: [
            {
              id: 157336,
              title: "Interstellar",
              original_title: "Interstellar",
              overview: "Explorers travel through a wormhole.",
              poster_path: "/interstellar.jpg",
              backdrop_path: "/interstellar-bg.jpg",
              release_date: "2014-11-05",
              genre_ids: [12, 18, 878],
              original_language: "en",
              vote_average: 8.4,
              vote_count: 34500,
              popularity: 180,
            },
          ],
        });
      }
      if (url.includes("/3/movie/157336?")) {
        return jsonResponse({
          id: 157336,
          title: "Interstellar",
          original_title: "Interstellar",
          overview: "Explorers travel through a wormhole.",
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
          popularity: 180,
          videos: { results: [] },
          credits: { cast: [], crew: [] },
          "watch/providers": { results: {} },
          similar: { page: 1, total_pages: 0, total_results: 0, results: [] },
          recommendations: {
            page: 1,
            total_pages: 0,
            total_results: 0,
            results: [],
          },
        });
      }
      throw new Error(`Unexpected upstream URL: ${url}`);
    });

    const searchRes = await searchGet(
      makeRequest("/api/tmdb/search?query=Interstellar&type=movie&region=IN"),
    );
    expect(searchRes.status).toBe(200);
    const searchBody = await searchRes.json();

    const firstHit = searchBody.results[0];
    expect(firstHit).toMatchObject({
      id: 157336,
      resultType: "movie",
      title: "Interstellar",
      releaseYear: 2014,
    });

    const detailsRes = await detailsGet(
      makeRequest(
        `/api/tmdb/details?id=${firstHit.id}&type=${firstHit.resultType}&region=IN`,
      ),
    );
    expect(detailsRes.status).toBe(200);
    const detailsBody = await detailsRes.json();

    expect(detailsBody.tmdbId).toBe(firstHit.id);
    expect(detailsBody.mediaType).toBe("movie");
    expect(detailsBody.title).toBe(firstHit.title);
    expect(detailsBody.releaseYear).toBe(firstHit.releaseYear);
    expect(detailsBody.runtimeMinutes).toBe(169);
  });

  it("Workflow B: discovers a TV series via multi-search and loads normalized TV details with creators and trailer", async () => {
    mockFetch.mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/3/search/multi")) {
        return jsonResponse({
          page: 1,
          total_pages: 1,
          total_results: 2,
          results: [
            {
              id: 525,
              media_type: "person",
              name: "Baran bo Odar",
              known_for_department: "Directing",
            },
            {
              id: 70523,
              media_type: "tv",
              name: "Dark",
              overview: "Time travel mystery in Winden.",
              poster_path: "/dark.jpg",
              first_air_date: "2017-12-01",
              vote_average: 8.4,
            },
          ],
        });
      }
      if (url.includes("/3/tv/70523?")) {
        return jsonResponse({
          id: 70523,
          name: "Dark",
          original_name: "Dark",
          overview: "Time travel mystery in Winden.",
          poster_path: "/dark.jpg",
          backdrop_path: "/dark-bg.jpg",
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
          created_by: [{ id: 10, name: "Baran bo Odar" }],
          videos: {
            results: [
              {
                id: "v-dark",
                key: "rrwycJ08PSA",
                name: "Dark Official Trailer",
                site: "YouTube",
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
          "watch/providers": { results: {} },
          similar: { page: 1, total_pages: 0, total_results: 0, results: [] },
          recommendations: {
            page: 1,
            total_pages: 0,
            total_results: 0,
            results: [],
          },
        });
      }
      throw new Error(`Unexpected upstream URL: ${url}`);
    });

    const multiRes = await searchGet(
      makeRequest("/api/tmdb/search?query=Dark"),
    );
    expect(multiRes.status).toBe(200);
    const multiBody = await multiRes.json();

    const tvMatch = multiBody.results.find(
      (item: { resultType: string }) => item.resultType === "tv",
    );
    expect(tvMatch).toBeDefined();
    expect(tvMatch.id).toBe(70523);

    const tvDetailsRes = await detailsGet(
      makeRequest(
        `/api/tmdb/details?id=${tvMatch.id}&type=tv&language=en-US&region=IN`,
      ),
    );
    expect(tvDetailsRes.status).toBe(200);
    const tvDetails = await tvDetailsRes.json();

    expect(tvDetails).toMatchObject({
      tmdbId: 70523,
      mediaType: "tv",
      title: "Dark",
      numberOfSeasons: 3,
      numberOfEpisodes: 26,
      runtimeMinutes: 53,
      directorsAndCreators: ["Baran bo Odar"],
      trailer: {
        key: "rrwycJ08PSA",
        official: true,
        videoType: "Trailer",
      },
    });
    expect(tvDetails.cast[0]).toMatchObject({
      id: 50,
      name: "Louis Hofmann",
      character: "Jonas Kahnwald",
    });
  });

  it("Workflow C: keeps original IDs and canonical cross-media mappings consistent across movie, tv, and both genre modes", async () => {
    const movieGenresPayload = {
      genres: [
        { id: 28, name: "Action" },
        { id: 12, name: "Adventure" },
        { id: 35, name: "Comedy" },
        { id: 14, name: "Fantasy" },
        { id: 878, name: "Science Fiction" },
        { id: 10752, name: "War" },
      ],
    };
    const tvGenresPayload = {
      genres: [
        { id: 10759, name: "Action & Adventure" },
        { id: 35, name: "Comedy" },
        { id: 10765, name: "Sci-Fi & Fantasy" },
        { id: 10768, name: "War & Politics" },
      ],
    };

    mockFetch.mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/genre/movie/list")) {
        return jsonResponse(movieGenresPayload);
      }
      if (url.includes("/genre/tv/list")) {
        return jsonResponse(tvGenresPayload);
      }
      throw new Error(`Unexpected upstream URL: ${url}`);
    });

    const movieRes = await genresGet(makeRequest("/api/tmdb/genres?type=movie"));
    const tvRes = await genresGet(makeRequest("/api/tmdb/genres?type=tv"));
    const bothRes = await genresGet(makeRequest("/api/tmdb/genres"));

    expect(movieRes.status).toBe(200);
    expect(tvRes.status).toBe(200);
    expect(bothRes.status).toBe(200);

    const movieBody = await movieRes.json();
    const tvBody = await tvRes.json();
    const bothBody = await bothRes.json();

    expect(bothBody.movieGenres).toEqual(movieBody.movieGenres);
    expect(bothBody.tvGenres).toEqual(tvBody.tvGenres);
    expect(bothBody.dimensionWeights).toEqual({
      exact: 0.7,
      canonicalBridge: 0.3,
    });

    // Ensure 878 (Science Fiction), 14 (Fantasy), and 10765 (Sci-Fi & Fantasy) stay distinct
    const unifiedIds = bothBody.unifiedGenres.map((g: { id: number }) => g.id);
    expect(unifiedIds).toContain(878);
    expect(unifiedIds).toContain(14);
    expect(unifiedIds).toContain(10765);
    expect(unifiedIds).toContain(28);
    expect(unifiedIds).toContain(12);
    expect(unifiedIds).toContain(10759);
    expect(
      bothBody.unifiedGenres.find((g: { id: number }) => g.id === 35)
        .sourceType,
    ).toBe("shared");
  });

  it("Workflow D: matches regional provider data between details and providers endpoints and handles empty regions cleanly", async () => {
    const sharedProviderMap = {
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
        buy: [],
      },
    };

    mockFetch.mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/3/movie/157336/watch/providers")) {
        return jsonResponse({ id: 157336, results: sharedProviderMap });
      }
      if (url.includes("/3/movie/157336?")) {
        return jsonResponse({
          id: 157336,
          title: "Interstellar",
          overview: "Space.",
          "watch/providers": { results: sharedProviderMap },
        });
      }
      throw new Error(`Unexpected upstream URL: ${url}`);
    });

    const detailsRes = await detailsGet(
      makeRequest("/api/tmdb/details?id=157336&type=movie&region=IN"),
    );
    const providersInRes = await providersGet(
      makeRequest("/api/tmdb/providers?id=157336&type=movie&region=IN"),
    );
    const providersJpRes = await providersGet(
      makeRequest("/api/tmdb/providers?id=157336&type=movie&region=JP"),
    );

    expect(detailsRes.status).toBe(200);
    expect(providersInRes.status).toBe(200);
    expect(providersJpRes.status).toBe(200);

    const detailsBody = await detailsRes.json();
    const providersInBody = await providersInRes.json();
    const providersJpBody = await providersJpRes.json();

    expect(providersInBody).toEqual({
      tmdbId: detailsBody.tmdbId,
      mediaType: detailsBody.mediaType,
      region: detailsBody.watchProviders.region,
      link: detailsBody.watchProviders.link,
      stream: detailsBody.watchProviders.stream,
      rent: detailsBody.watchProviders.rent,
      buy: detailsBody.watchProviders.buy,
    });

    expect(providersJpBody).toEqual({
      tmdbId: 157336,
      mediaType: "movie",
      region: "JP",
      link: null,
      stream: [],
      rent: [],
      buy: [],
    });
  });

  it("Workflow E: enforces consistent validation, rate-limit, credential-isolation, and error formats across all 4 TMDB routes", async () => {
    const endpoints = [
      {
        name: "search",
        validPath: "/api/tmdb/search?query=Dune",
        invalidPath: "/api/tmdb/search?query=Dune&unexpected=1",
        okPayload: {
          page: 1,
          total_pages: 1,
          total_results: 0,
          results: [],
        },
        invoke: (req: Request, rl?: SlidingWindowRateLimiter) =>
          handleTmdbSearchGet(req, rl ? { rateLimiter: rl } : {}),
      },
      {
        name: "details",
        validPath: "/api/tmdb/details?id=157336&type=movie",
        invalidPath: "/api/tmdb/details?id=157336&type=movie&unexpected=1",
        okPayload: {
          id: 157336,
          title: "Dune",
          overview: "Desert world.",
        },
        invoke: (req: Request, rl?: SlidingWindowRateLimiter) =>
          handleTmdbDetailsGet(req, rl ? { rateLimiter: rl } : {}),
      },
      {
        name: "genres",
        validPath: "/api/tmdb/genres?type=movie",
        invalidPath: "/api/tmdb/genres?type=movie&unexpected=1",
        okPayload: {
          genres: [],
        },
        invoke: (req: Request, rl?: SlidingWindowRateLimiter) =>
          handleTmdbGenresGet(req, rl ? { rateLimiter: rl } : {}),
      },
      {
        name: "providers",
        validPath: "/api/tmdb/providers?id=157336&type=movie",
        invalidPath: "/api/tmdb/providers?id=157336&type=movie&unexpected=1",
        okPayload: {
          id: 157336,
          results: {},
        },
        invoke: (req: Request, rl?: SlidingWindowRateLimiter) =>
          handleTmdbProvidersGet(req, rl ? { rateLimiter: rl } : {}),
      },
    ];

    for (const ep of endpoints) {
      mockFetch.mockReset();

      // 1. Consistent 400 validation envelope + privacy headers
      const invalidRes = await ep.invoke(makeRequest(ep.invalidPath));
      expect(invalidRes.status).toBe(400);
      expect(invalidRes.headers.get("Cache-Control")).toBe("private, no-store");
      expect(invalidRes.headers.get("Vary")).toBe("Cookie");
      expect((await invalidRes.json()).error.code).toBe("INVALID_REQUEST");

      // 2. Consistent 429 rate-limit envelope + Retry-After
      const singleUseLimiter = new SlidingWindowRateLimiter({
        guest: { maxRequests: 1, windowMs: 60_000 },
        authenticated: { maxRequests: 5, windowMs: 60_000 },
      });
      mockFetch.mockImplementationOnce(async () => jsonResponse(ep.okPayload));
      const okRes = await ep.invoke(makeRequest(ep.validPath), singleUseLimiter);
      expect(okRes.status).toBe(200);

      const limitedRes = await ep.invoke(
        makeRequest(ep.validPath),
        singleUseLimiter,
      );
      expect(limitedRes.status).toBe(429);
      expect(limitedRes.headers.get("Retry-After")).toBeTruthy();
      expect((await limitedRes.json()).error.code).toBe("RATE_LIMITED");

      // 3. Consistent 502 on upstream 401 without leaking TMDB_READ_ACCESS_TOKEN
      mockFetch.mockImplementationOnce(async () =>
        jsonResponse(
          { status_message: `Unauthorized ${TEST_TMDB_TOKEN}` },
          401,
        ),
      );
      const unauthRes = await ep.invoke(makeRequest(ep.validPath));
      expect(unauthRes.status).toBe(502);
      const unauthText = await unauthRes.text();
      expect(unauthText).not.toContain(TEST_TMDB_TOKEN);
      expect(JSON.parse(unauthText).error.code).toBe("TMDB_INVALID_CREDENTIALS");

      // 4. Consistent 504 on upstream AbortError timeout
      mockFetch.mockRejectedValue(
        new DOMException("Timed out", "AbortError"),
      );
      const timeoutRes = await ep.invoke(makeRequest(ep.validPath));
      expect(timeoutRes.status).toBe(504);
      expect((await timeoutRes.json()).error.code).toBe("TMDB_TIMEOUT");

      // 5. Consistent 503 when TMDB_READ_ACCESS_TOKEN is missing
      delete process.env.TMDB_READ_ACCESS_TOKEN;
      const missingRes = await ep.invoke(makeRequest(ep.validPath));
      expect(missingRes.status).toBe(503);
      expect((await missingRes.json()).error.code).toBe("TMDB_NOT_CONFIGURED");

      // Restore token for next endpoint iteration
      process.env.TMDB_READ_ACCESS_TOKEN = TEST_TMDB_TOKEN;
    }
  }, 30_000);
});
