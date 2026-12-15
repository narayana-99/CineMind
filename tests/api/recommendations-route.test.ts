import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { POST } from "@/app/api/recommendations/route";
import { MAX_JSON_BODY_BYTES } from "@/lib/api/body-reader";
import { SlidingWindowRateLimiter } from "@/lib/api/rate-limiter";
import { recommendationApiResponseSchema } from "@/lib/api/recommendations-contract";
import { handleRecommendationsPost } from "@/lib/api/recommendations-service";
import { ServerSecretMissingError } from "@/lib/env.server";
import type { LoadedMlArtifactBundle } from "@/lib/ml/artifacts";
import { DEFAULT_TOKENIZER_CONFIG } from "@/lib/ml/tokenizer";
import { computeSmoothedIdf } from "@/lib/ml/vectorizer";
import { SupabaseAuthServiceError } from "@/lib/supabase/server";
import { TmdbRateLimitError, TmdbTimeoutError } from "@/lib/tmdb/client";
import type { MediaItem } from "@/types/media";

const mockDiscoverMedia = vi.fn();
const mockGetTrendingMovies = vi.fn();
const mockGetTrendingTv = vi.fn();
const mockGetTopRatedMovies = vi.fn();
const mockGetTopRatedTv = vi.fn();
const mockLoadActiveMlArtifactBundle = vi.fn();
const spyWeightedFoldIn = vi.fn();
const spyRegularizedFoldIn = vi.fn();

const mockGetAuthenticatedUser = vi.fn();
const mockCreateSupabaseServerClient = vi.fn();
const mockFetchUserProfile = vi.fn();
const mockFetchSeenMovies = vi.fn();
const mockFetchWatchlist = vi.fn();
const mockFetchRecentRecommendationEvents = vi.fn();
const mockCreateSupabaseAdminClient = vi.fn();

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

vi.mock("@/lib/ml/collaborative", async () => {
  const actual = await vi.importActual<typeof import("@/lib/ml/collaborative")>(
    "@/lib/ml/collaborative",
  );
  return {
    ...actual,
    computeWeightedAverageFoldIn: (
      ...args: Parameters<typeof actual.computeWeightedAverageFoldIn>
    ) => {
      spyWeightedFoldIn(...args);
      return actual.computeWeightedAverageFoldIn(...args);
    },
    computeRegularizedOptimizedFoldIn: (
      ...args: Parameters<typeof actual.computeRegularizedOptimizedFoldIn>
    ) => {
      spyRegularizedFoldIn(...args);
      return actual.computeRegularizedOptimizedFoldIn(...args);
    },
  };
});

vi.mock("@/lib/supabase/server", async () => {
  const actual = await vi.importActual<typeof import("@/lib/supabase/server")>(
    "@/lib/supabase/server",
  );
  return {
    ...actual,
    getAuthenticatedUser: () => mockGetAuthenticatedUser(),
    createSupabaseServerClient: () => mockCreateSupabaseServerClient(),
  };
});

vi.mock("@/lib/supabase/queries", () => ({
  fetchUserProfile: (...args: unknown[]) => mockFetchUserProfile(...args),
  fetchSeenMovies: (...args: unknown[]) => mockFetchSeenMovies(...args),
  fetchWatchlist: (...args: unknown[]) => mockFetchWatchlist(...args),
  fetchRecentRecommendationEvents: (...args: unknown[]) =>
    mockFetchRecentRecommendationEvents(...args),
}));

vi.mock("@/lib/supabase/admin", () => ({
  createSupabaseAdminClient: () => mockCreateSupabaseAdminClient(),
}));

function makeMedia(overrides: Partial<MediaItem> = {}): MediaItem {
  return {
    tmdbId: 100,
    mediaType: "movie",
    title: "Discover Candidate",
    originalTitle: "Discover Candidate",
    overview: "Thrilling sci-fi mystery.",
    posterPath: "/p.jpg",
    backdropPath: null,
    releaseDate: "2023-05-01",
    releaseYear: 2023,
    genreIds: [878],
    originalLanguage: "en",
    voteAverage: 8.1,
    voteCount: 1200,
    popularity: 90,
    ...overrides,
  };
}

function makeBaseBody(overrides: Record<string, unknown> = {}) {
  return {
    filters: {
      mediaType: "all",
      genreIds: [878],
      genreMode: "or",
      language: "all",
      yearFrom: null,
      yearTo: null,
      minRating: null,
      providerId: null,
      region: "IN",
    },
    page: 1,
    pageSize: 20,
    ...overrides,
  };
}

function makePostRequest(
  body: unknown,
  headers: Record<string, string> = { "content-type": "application/json" },
): Request {
  const serialized = typeof body === "string" ? body : JSON.stringify(body);
  return new Request("http://localhost:3000/api/recommendations", {
    method: "POST",
    headers,
    body: serialized,
  });
}

describe("Task 11.4: POST /api/recommendations Integration Tests", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockGetAuthenticatedUser.mockResolvedValue(null);
    mockCreateSupabaseServerClient.mockResolvedValue(null);
    mockLoadActiveMlArtifactBundle.mockResolvedValue({
      status: "unavailable",
      reasonCode: "ARTIFACTS_DIR_NOT_CONFIGURED",
      message: "Local artifacts unset",
    });
    mockDiscoverMedia.mockResolvedValue({
      page: 1,
      totalPages: 1,
      totalResults: 2,
      results: [
        makeMedia({ tmdbId: 101, mediaType: "movie", genreIds: [878] }),
        makeMedia({
          tmdbId: 701,
          mediaType: "tv",
          title: "Sci-Fi Series",
          genreIds: [10765],
        }),
      ],
    });
    mockGetTrendingMovies.mockResolvedValue({
      page: 1,
      totalPages: 1,
      totalResults: 1,
      results: [
        makeMedia({
          tmdbId: 202,
          mediaType: "movie",
          title: "Trending Sci-Fi",
          genreIds: [878],
        }),
      ],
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

  it("serves valid guest request cleanly even without Supabase config, isolating DB reads and enforcing cache headers", async () => {
    const req = makePostRequest(
      makeBaseBody({
        guestContext: {
          preferences: {
            preferredGenres: [878],
            preferredLanguages: ["en"],
            region: "IN",
            onboardingCompleted: true,
          },
          seenHistory: [
            {
              tmdbId: 101, // seen -> MUST BE EXCLUDED from guest recommendations
              mediaType: "movie",
              title: "Seen Sci-Fi",
              posterPath: null,
              genreIds: [878],
              overview: "Space dream",
              originalLanguage: "en",
              voteAverage: 8.5,
              feedback: "like",
              watchedAt: "2026-12-10T10:00:00Z",
            },
          ],
          watchlist: [
            {
              tmdbId: 901,
              mediaType: "tv",
              title: "Watchlisted Show",
              posterPath: null,
              genreIds: [10765],
              addedAt: "2026-12-11T10:00:00Z",
            },
          ],
          interactionSignals: [
            {
              tmdbId: 701,
              mediaType: "tv",
              eventType: "dismiss",
              timestamp: "2026-12-12T08:00:00Z",
            },
          ],
        },
      }),
    );

    const response = await handleRecommendationsPost(req, {
      rateLimiter: new SlidingWindowRateLimiter(),
    });

    expect(response.status).toBe(200);
    expect(response.headers.get("Cache-Control")).toBe("private, no-store");
    expect(response.headers.get("Vary")).toBe("Cookie");

    const json = await response.json();
    expect(json.viewerMode).toBe("guest");
    expect(json.excludedSeenCount).toBe(1);
    expect(json.recommendations.map((r: MediaItem) => r.tmdbId)).not.toContain(
      101,
    );
    expect(json.recommendations.map((r: MediaItem) => r.tmdbId)).toContain(202);
    expect("fallbackReasons" in json).toBe(false);
    expect("artifactPath" in json).toBe(false);

    // Guests must NEVER read Supabase user tables or service_role
    expect(mockFetchUserProfile).not.toHaveBeenCalled();
    expect(mockFetchSeenMovies).not.toHaveBeenCalled();
    expect(mockFetchWatchlist).not.toHaveBeenCalled();
    expect(mockFetchRecentRecommendationEvents).not.toHaveBeenCalled();
    expect(mockCreateSupabaseAdminClient).not.toHaveBeenCalled();
  });

  it("works cleanly via POST route entrypoint without hitting unconfigured Supabase", async () => {
    const response = await POST(makePostRequest(makeBaseBody()));
    expect(response.status).toBe(200);
    const json = await response.json();
    expect(json.viewerMode).toBe("guest");
    expect(json.isColdStart).toBe(true);
    expect(json.recommendations.length).toBeGreaterThan(0);
  });

  it("hydrates authenticated profile, seen history, watchlist, and dismiss events strictly via RLS cookie client", async () => {
    const rlsClientSentinel = { rlsScoped: true };
    mockGetAuthenticatedUser.mockResolvedValue({ id: "auth-user-77" });
    mockCreateSupabaseServerClient.mockResolvedValue(rlsClientSentinel);

    mockFetchUserProfile.mockResolvedValue({
      id: "auth-user-77",
      username: "alice",
      preferred_genres: [878],
      preferred_languages: ["en"],
      region: "IN",
      onboarding_completed: true,
      updated_at: "2026-12-12T00:00:00Z",
    });
    mockFetchSeenMovies.mockResolvedValue([
      {
        id: "s-1",
        user_id: "auth-user-77",
        tmdb_id: 101, // seen movie -> must be excluded cleanly
        media_type: "movie",
        title: "Seen Space Film",
        poster_path: null,
        genre_ids: [878],
        overview: "Space dream",
        original_language: "en",
        vote_average: 8.4,
        feedback: "like",
        watched_at: "2026-12-10T10:00:00Z",
      },
    ]);
    mockFetchWatchlist.mockResolvedValue([
      {
        id: "w-1",
        user_id: "auth-user-77",
        tmdb_id: 202,
        media_type: "movie",
        title: "Trending Sci-Fi",
        poster_path: null,
        genre_ids: [878],
        added_at: "2026-12-11T10:00:00Z",
      },
    ]);
    mockFetchRecentRecommendationEvents.mockResolvedValue([
      {
        id: "e-1",
        user_id: "auth-user-77",
        model_version_id: null,
        tmdb_id: 701,
        media_type: "tv",
        event_type: "dismiss",
        rank_position: 1,
        content_similarity_score: null,
        collaborative_score: null,
        quality_score: null,
        hybrid_score: null,
        match_percentage: null,
        scoring_mode: "content_only_fallback",
        context_filters: {},
        created_at: "2026-12-12T09:00:00Z",
      },
    ]);

    const response = await handleRecommendationsPost(
      makePostRequest(makeBaseBody()),
      { rateLimiter: new SlidingWindowRateLimiter() },
    );

    expect(response.status).toBe(200);
    const json = await response.json();
    expect(json.viewerMode).toBe("authenticated");
    expect(json.isColdStart).toBe(false);
    expect(json.excludedSeenCount).toBe(1);
    expect(json.recommendations.map((r: MediaItem) => r.tmdbId)).not.toContain(
      101,
    );

    // Verify RLS client & verified session ID usage + zero service-role access
    expect(mockFetchUserProfile).toHaveBeenCalledWith(
      rlsClientSentinel,
      "auth-user-77",
    );
    expect(mockFetchSeenMovies).toHaveBeenCalledWith(
      rlsClientSentinel,
      "auth-user-77",
    );
    expect(mockFetchWatchlist).toHaveBeenCalledWith(
      rlsClientSentinel,
      "auth-user-77",
    );
    expect(mockFetchRecentRecommendationEvents).toHaveBeenCalledWith(
      rlsClientSentinel,
      { limit: 200 },
    );
    expect(mockCreateSupabaseAdminClient).not.toHaveBeenCalled();
  });

  it("supports discover_strict without calling secondary trending/top-rated pools and preserves filter-aware behavior", async () => {
    const strictRes = await handleRecommendationsPost(
      makePostRequest(makeBaseBody({ discoverySource: "discover_strict" })),
      { rateLimiter: new SlidingWindowRateLimiter() },
    );
    expect(strictRes.status).toBe(200);
    const strictJson = await strictRes.json();
    expect(mockDiscoverMedia).toHaveBeenCalled();
    expect(mockGetTrendingMovies).not.toHaveBeenCalled();
    expect(mockGetTrendingTv).not.toHaveBeenCalled();
    expect(mockGetTopRatedMovies).not.toHaveBeenCalled();
    expect(mockGetTopRatedTv).not.toHaveBeenCalled();
    expect(strictJson.recommendations.map((r: MediaItem) => r.tmdbId)).not.toContain(
      202,
    );

    // Hybrid mode on broad page 1 preserves supplementary pools
    vi.clearAllMocks();
    mockGetAuthenticatedUser.mockResolvedValue(null);
    mockDiscoverMedia.mockResolvedValue({
      page: 1,
      totalPages: 1,
      totalResults: 1,
      results: [makeMedia({ tmdbId: 101 })],
    });
    mockGetTrendingMovies.mockResolvedValue({
      page: 1,
      totalPages: 1,
      totalResults: 1,
      results: [makeMedia({ tmdbId: 202, genreIds: [878] })],
    });
    const hybridRes = await handleRecommendationsPost(
      makePostRequest(makeBaseBody({ discoverySource: "hybrid" })),
      { rateLimiter: new SlidingWindowRateLimiter() },
    );
    expect(hybridRes.status).toBe(200);
    expect(mockGetTrendingMovies).toHaveBeenCalledTimes(1);
    const hybridJson = await hybridRes.json();
    expect(hybridJson.recommendations.map((r: MediaItem) => r.tmdbId)).toContain(
      202,
    );
  });

  it("rejects spoofed userId, invalid JSON, unsupported content type, oversized body, and invalid schema payloads", async () => {
    const spoofedRes = await handleRecommendationsPost(
      makePostRequest(makeBaseBody({ userId: "admin-user-999" })),
    );
    expect(spoofedRes.status).toBe(400);
    expect(await spoofedRes.json()).toMatchObject({
      error: { code: "INVALID_REQUEST" },
    });

    const badJsonRes = await handleRecommendationsPost(
      makePostRequest("{broken json"),
    );
    expect(badJsonRes.status).toBe(400);
    expect(await badJsonRes.json()).toMatchObject({
      error: { code: "INVALID_JSON" },
    });

    const badTypeRes = await handleRecommendationsPost(
      makePostRequest(makeBaseBody(), { "content-type": "text/plain" }),
    );
    expect(badTypeRes.status).toBe(415);
    expect(await badTypeRes.json()).toMatchObject({
      error: { code: "UNSUPPORTED_MEDIA_TYPE" },
    });

    const overLimitStr = JSON.stringify(
      makeBaseBody({
        guestContext: {
          seenHistory: [
            {
              tmdbId: 1,
              mediaType: "movie",
              title: "Huge",
              posterPath: null,
              genreIds: [],
              overview: "x".repeat(MAX_JSON_BODY_BYTES + 100),
              originalLanguage: "en",
              voteAverage: 7,
              feedback: "like",
              watchedAt: "2026-12-10T10:00:00Z",
            },
          ],
        },
      }),
    );
    const tooBigRes = await handleRecommendationsPost(
      makePostRequest(overLimitStr),
    );
    expect(tooBigRes.status).toBe(413);
    expect(await tooBigRes.json()).toMatchObject({
      error: { code: "PAYLOAD_TOO_LARGE" },
    });

    const badPageRes = await handleRecommendationsPost(
      makePostRequest(makeBaseBody({ page: 0 })),
    );
    expect(badPageRes.status).toBe(400);
  });

  it("enforces separate guest and authenticated rate limits with Retry-After header", async () => {
    const limiter = new SlidingWindowRateLimiter({
      guest: { maxRequests: 1, windowMs: 30_000 },
      authenticated: { maxRequests: 2, windowMs: 30_000 },
      now: () => 500_000,
    });

    // Guest: 1 allowed, 2nd blocked
    const g1 = await handleRecommendationsPost(
      makePostRequest(makeBaseBody()),
      { rateLimiter: limiter },
    );
    expect(g1.status).toBe(200);

    const g2 = await handleRecommendationsPost(
      makePostRequest(makeBaseBody()),
      { rateLimiter: limiter },
    );
    expect(g2.status).toBe(429);
    expect(g2.headers.get("Retry-After")).toBe("30");
    expect(await g2.json()).toMatchObject({ error: { code: "RATE_LIMITED" } });

    // Authenticated user gets separate higher quota (2)
    mockGetAuthenticatedUser.mockResolvedValue({ id: "authed-u1" });
    mockCreateSupabaseServerClient.mockResolvedValue({});
    mockFetchUserProfile.mockResolvedValue(null);
    mockFetchSeenMovies.mockResolvedValue([]);
    mockFetchWatchlist.mockResolvedValue([]);
    mockFetchRecentRecommendationEvents.mockResolvedValue([]);

    expect(
      (
        await handleRecommendationsPost(makePostRequest(makeBaseBody()), {
          rateLimiter: limiter,
        })
      ).status,
    ).toBe(200);
    expect(
      (
        await handleRecommendationsPost(makePostRequest(makeBaseBody()), {
          rateLimiter: limiter,
        })
      ).status,
    ).toBe(200);
    const a3 = await handleRecommendationsPost(
      makePostRequest(makeBaseBody()),
      { rateLimiter: limiter },
    );
    expect(a3.status).toBe(429);
    expect(a3.headers.get("Retry-After")).toBe("30");
  });

  it("maps TMDB failures and real Supabase auth/query errors safely without turning failures into empty recommendations", async () => {
    const spyErr = vi.spyOn(console, "error").mockImplementation(() => {});

    // 1. Primary TMDB discovery failure -> 504 / 429 / 503
    mockDiscoverMedia.mockRejectedValueOnce(new TmdbTimeoutError(8000));
    const timeoutRes = await handleRecommendationsPost(
      makePostRequest(makeBaseBody()),
      { rateLimiter: new SlidingWindowRateLimiter() },
    );
    expect(timeoutRes.status).toBe(504);
    expect(await timeoutRes.json()).toMatchObject({
      error: { code: "TMDB_TIMEOUT" },
    });

    mockDiscoverMedia.mockRejectedValueOnce(new TmdbRateLimitError("429", 3000));
    const tmdbRateRes = await handleRecommendationsPost(
      makePostRequest(makeBaseBody()),
      { rateLimiter: new SlidingWindowRateLimiter() },
    );
    expect(tmdbRateRes.status).toBe(429);
    expect(tmdbRateRes.headers.get("Retry-After")).toBe("3");

    mockDiscoverMedia.mockRejectedValueOnce(
      new ServerSecretMissingError("TMDB_READ_ACCESS_TOKEN"),
    );
    const missingTokenRes = await handleRecommendationsPost(
      makePostRequest(makeBaseBody()),
      { rateLimiter: new SlidingWindowRateLimiter() },
    );
    expect(missingTokenRes.status).toBe(503);
    const missingTokenJson = await missingTokenRes.json();
    expect(missingTokenJson).toMatchObject({
      error: { code: "TMDB_NOT_CONFIGURED" },
    });

    // 2. Real Supabase Auth outage must NOT downgrade silently to guest!
    mockGetAuthenticatedUser.mockRejectedValueOnce(
      new SupabaseAuthServiceError("Upstream Auth 503"),
    );
    const authDownRes = await handleRecommendationsPost(
      makePostRequest(makeBaseBody()),
      { rateLimiter: new SlidingWindowRateLimiter() },
    );
    expect(authDownRes.status).toBe(503);
    expect(await authDownRes.json()).toMatchObject({
      error: { code: "SUPABASE_AUTH_UNAVAILABLE" },
    });

    // 3. Authenticated DB hydration failure does not expose raw PostgREST details
    mockGetAuthenticatedUser.mockResolvedValueOnce({ id: "u-err" });
    mockCreateSupabaseServerClient.mockResolvedValueOnce({});
    mockFetchUserProfile.mockRejectedValueOnce(
      new Error("Failed to load profile: postgres connection pool exhausted at D:\\private\\db"),
    );
    const dbErrRes = await handleRecommendationsPost(
      makePostRequest(makeBaseBody()),
      { rateLimiter: new SlidingWindowRateLimiter() },
    );
    expect(dbErrRes.status).toBe(500);
    const dbErrText = JSON.stringify(await dbErrRes.json());
    expect(dbErrText).not.toContain("postgres");
    expect(dbErrText).not.toContain("private");
    spyErr.mockRestore();
  });

  it("withholds internal artifact hashes/paths when loaded or rejected bundles are returned", async () => {
    mockLoadActiveMlArtifactBundle.mockResolvedValue({
      status: "rejected",
      reasonCode: "CHECKSUM_MISMATCH",
      message: "D:\\CineMind\\ml\\data\\artifacts sha256 mismatch",
    });

    const res = await handleRecommendationsPost(
      makePostRequest(makeBaseBody()),
      { rateLimiter: new SlidingWindowRateLimiter() },
    );
    expect(res.status).toBe(200);
    const jsonText = JSON.stringify(await res.json());
    expect(jsonText).toContain('"artifactStatus":"rejected"');
    expect(jsonText).toContain('"modelVersionTag":null');
    expect(jsonText).not.toContain("CHECKSUM_MISMATCH");
    expect(jsonText).not.toContain("CineMind");
    expect(jsonText).not.toContain("sha256");
    expect(jsonText).not.toContain("fallbackReasons");
  });
});

function makeLoadedBundleFixture(): LoadedMlArtifactBundle {
  const corpusSize = 100;
  return {
    versionTag: "bpr-ml25m-v1.1.0",
    trained: true,
    algorithm: "bpr_mf",
    framework: "pytorch_bpr_mf",
    createdAt: "2026-12-12T16:45:47.128856+00:00",
    itemFactors: {
      versionTag: "bpr-ml25m-v1.1.0",
      embeddingDim: 2,
      itemCount: 4,
      bprScoreMin: -2.0,
      bprScoreMax: 2.0,
      indexByCompositeKey: new Map<string, number>([
        ["movie:100", 0],
        ["movie:101", 1],
        ["movie:200", 2],
        ["movie:201", 3],
      ]),
      factors: new Float32Array([
        1.0, 0.0, 0.1,
        0.9, 0.1, 0.1,
        0.95, 0.05, 0.2,
        -0.9, -0.1, -0.1,
      ]),
    },
    tfidfVocabulary: {
      versionTag: "bpr-ml25m-v1.1.0",
      tokenizerConfig: DEFAULT_TOKENIZER_CONFIG,
      corpusSize,
      terms: {
        thrilling: { df: 4, idf: computeSmoothedIdf(corpusSize, 4) },
        mystery: { df: 6, idf: computeSmoothedIdf(corpusSize, 6) },
        dream: { df: 8, idf: computeSmoothedIdf(corpusSize, 8) },
      },
    },
  };
}

describe("Task 11.11.15: Restrict BPR Collaborative Inference to Authenticated Users", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockGetAuthenticatedUser.mockResolvedValue(null);
    mockCreateSupabaseServerClient.mockResolvedValue(null);
    mockLoadActiveMlArtifactBundle.mockResolvedValue({
      status: "loaded",
      bundle: makeLoadedBundleFixture(),
    });
    mockDiscoverMedia.mockResolvedValue({
      page: 1,
      totalPages: 1,
      totalResults: 2,
      results: [
        makeMedia({
          tmdbId: 200,
          mediaType: "movie",
          title: "Mapped Sci-Fi Candidate",
          overview: "Thrilling mystery dream adventure.",
          genreIds: [878],
        }),
        makeMedia({
          tmdbId: 201,
          mediaType: "movie",
          title: "Secondary Mapped Candidate",
          overview: "Mystery cosmos exploration.",
          genreIds: [878],
        }),
      ],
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

  it("blocks BPR fold-in for guest requests even with enableCollaborative: true and 2+ liked MovieLens-mapped items", async () => {
    const req = makePostRequest(
      makeBaseBody({
        enableCollaborative: true,
        guestContext: {
          preferences: {
            preferredGenres: [878],
            preferredLanguages: ["en"],
            region: "IN",
            onboardingCompleted: true,
          },
          seenHistory: [
            {
              tmdbId: 100,
              mediaType: "movie",
              title: "Liked Movie One",
              posterPath: null,
              genreIds: [878],
              overview: "Thrilling mystery.",
              originalLanguage: "en",
              voteAverage: 8.5,
              feedback: "like",
              watchedAt: "2026-12-10T10:00:00Z",
            },
            {
              tmdbId: 101,
              mediaType: "movie",
              title: "Liked Movie Two",
              posterPath: null,
              genreIds: [878],
              overview: "Dream mystery.",
              originalLanguage: "en",
              voteAverage: 8.6,
              feedback: "like",
              watchedAt: "2026-12-11T10:00:00Z",
            },
          ],
        },
      }),
    );

    const res = await handleRecommendationsPost(req, {
      rateLimiter: new SlidingWindowRateLimiter(),
    });
    expect(res.status).toBe(200);

    const json = await res.json();
    expect(recommendationApiResponseSchema.safeParse(json).success).toBe(true);
    expect(json.viewerMode).toBe("guest");
    expect(json.collaborativeActive).toBe(false);
    expect(json.artifactStatus).toBe("loaded");
    expect(json.modelVersionTag).toBe("bpr-ml25m-v1.1.0");
    expect(json.modelTrained).toBe(true);
    expect(json.usedTextVocabulary).toBe(true);
    expect(json.recommendations.length).toBe(2);
    for (const item of json.recommendations) {
      expect(item.scores.scoringMode).toBe("content_only_fallback");
      expect(item.scores.collaborativeScore).toBeNull();
      expect(item.scores.collaborativeDetails.isEligible).toBe(false);
      expect(item.scores.collaborativeDetails.source).toBe(
        "unavailable_cold_start",
      );
    }
    expect(spyWeightedFoldIn).not.toHaveBeenCalled();
    expect(spyRegularizedFoldIn).not.toHaveBeenCalled();
  });

  it("blocks BPR fold-in for guest requests carrying crafted interactionSignals while preserving content fallback", async () => {
    const req = makePostRequest(
      makeBaseBody({
        enableCollaborative: true,
        guestContext: {
          preferences: {
            preferredGenres: [878],
            preferredLanguages: ["en"],
            region: "IN",
            onboardingCompleted: true,
          },
          interactionSignals: [
            {
              tmdbId: 100,
              mediaType: "movie",
              eventType: "like",
              timestamp: "2026-12-12T08:00:00Z",
            },
            {
              tmdbId: 101,
              mediaType: "movie",
              eventType: "like",
              timestamp: "2026-12-12T09:00:00Z",
            },
            {
              tmdbId: 200,
              mediaType: "movie",
              eventType: "click",
              timestamp: "2026-12-12T10:00:00Z",
            },
          ],
        },
      }),
    );

    const res = await handleRecommendationsPost(req, {
      rateLimiter: new SlidingWindowRateLimiter(),
    });
    expect(res.status).toBe(200);

    const json = await res.json();
    expect(recommendationApiResponseSchema.safeParse(json).success).toBe(true);
    expect(json.viewerMode).toBe("guest");
    expect(json.collaborativeActive).toBe(false);
    expect(json.recommendations.length).toBe(2);
    for (const item of json.recommendations) {
      expect(item.scores.scoringMode).toBe("content_only_fallback");
      expect(item.scores.collaborativeScore).toBeNull();
    }
    expect(spyWeightedFoldIn).not.toHaveBeenCalled();
    expect(spyRegularizedFoldIn).not.toHaveBeenCalled();
  });

  it("supports authenticated BPR fold-in when enabled with 2+ liked items and respects opt-out or insufficient history", async () => {
    const rlsClient = { rlsScoped: true };
    mockGetAuthenticatedUser.mockResolvedValue({ id: "auth-bpr-user" });
    mockCreateSupabaseServerClient.mockResolvedValue(rlsClient);
    mockFetchUserProfile.mockResolvedValue({
      id: "auth-bpr-user",
      username: "viewer",
      preferred_genres: [878],
      preferred_languages: ["en"],
      region: "IN",
      onboarding_completed: true,
      updated_at: "2026-12-12T00:00:00Z",
    });
    mockFetchSeenMovies.mockResolvedValue([
      {
        id: "s-1",
        user_id: "auth-bpr-user",
        tmdb_id: 100,
        media_type: "movie",
        title: "Liked Movie One",
        poster_path: null,
        genre_ids: [878],
        overview: "Thrilling mystery.",
        original_language: "en",
        vote_average: 8.5,
        feedback: "like",
        watched_at: "2026-12-10T10:00:00Z",
      },
      {
        id: "s-2",
        user_id: "auth-bpr-user",
        tmdb_id: 101,
        media_type: "movie",
        title: "Liked Movie Two",
        poster_path: null,
        genre_ids: [878],
        overview: "Dream mystery.",
        original_language: "en",
        vote_average: 8.6,
        feedback: "like",
        watched_at: "2026-12-11T10:00:00Z",
      },
    ]);
    mockFetchWatchlist.mockResolvedValue([]);
    mockFetchRecentRecommendationEvents.mockResolvedValue([]);

    // 1. Authenticated + enableCollaborative: false -> BPR disabled
    const optOutRes = await handleRecommendationsPost(
      makePostRequest(makeBaseBody({ enableCollaborative: false })),
      { rateLimiter: new SlidingWindowRateLimiter() },
    );
    expect(optOutRes.status).toBe(200);
    const optOutJson = await optOutRes.json();
    expect(recommendationApiResponseSchema.safeParse(optOutJson).success).toBe(
      true,
    );
    expect(optOutJson.viewerMode).toBe("authenticated");
    expect(optOutJson.collaborativeActive).toBe(false);
    expect(optOutJson.recommendations[0].scores.scoringMode).toBe(
      "content_only_fallback",
    );
    expect(spyWeightedFoldIn).not.toHaveBeenCalled();

    // 2. Authenticated + enableCollaborative: true + 2 liked mapped items -> BPR fold-in active
    const enabledRes = await handleRecommendationsPost(
      makePostRequest(makeBaseBody({ enableCollaborative: true })),
      { rateLimiter: new SlidingWindowRateLimiter() },
    );
    expect(enabledRes.status).toBe(200);
    const enabledJson = await enabledRes.json();
    expect(recommendationApiResponseSchema.safeParse(enabledJson).success).toBe(
      true,
    );
    expect(enabledJson.viewerMode).toBe("authenticated");
    expect(enabledJson.collaborativeActive).toBe(true);
    expect(enabledJson.modelVersionTag).toBe("bpr-ml25m-v1.1.0");
    expect(enabledJson.modelTrained).toBe(true);
    expect(enabledJson.artifactStatus).toBe("loaded");
    expect(spyWeightedFoldIn).toHaveBeenCalledTimes(1);
    expect(enabledJson.recommendations[0].scores.scoringMode).toBe(
      "hybrid_cf_cb",
    );
    expect(
      enabledJson.recommendations[0].scores.collaborativeDetails.source,
    ).toBe("bpr_mf");
    expect(
      typeof enabledJson.recommendations[0].scores.collaborativeScore,
    ).toBe("number");

    // 3. Authenticated + insufficient liked history (only 1 like) -> clean fallback
    vi.clearAllMocks();
    mockGetAuthenticatedUser.mockResolvedValue({ id: "auth-bpr-user" });
    mockCreateSupabaseServerClient.mockResolvedValue(rlsClient);
    mockLoadActiveMlArtifactBundle.mockResolvedValue({
      status: "loaded",
      bundle: makeLoadedBundleFixture(),
    });
    mockDiscoverMedia.mockResolvedValue({
      page: 1,
      totalPages: 1,
      totalResults: 1,
      results: [makeMedia({ tmdbId: 200, mediaType: "movie", genreIds: [878] })],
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
    mockFetchUserProfile.mockResolvedValue({
      id: "auth-bpr-user",
      username: "viewer",
      preferred_genres: [878],
      preferred_languages: ["en"],
      region: "IN",
      onboarding_completed: true,
      updated_at: "2026-12-12T00:00:00Z",
    });
    mockFetchSeenMovies.mockResolvedValue([
      {
        id: "s-1",
        user_id: "auth-bpr-user",
        tmdb_id: 100,
        media_type: "movie",
        title: "Single Liked Movie",
        poster_path: null,
        genre_ids: [878],
        overview: "Thrilling mystery.",
        original_language: "en",
        vote_average: 8.5,
        feedback: "like",
        watched_at: "2026-12-10T10:00:00Z",
      },
    ]);
    mockFetchWatchlist.mockResolvedValue([]);
    mockFetchRecentRecommendationEvents.mockResolvedValue([]);

    const insufficientRes = await handleRecommendationsPost(
      makePostRequest(makeBaseBody({ enableCollaborative: true })),
      { rateLimiter: new SlidingWindowRateLimiter() },
    );
    expect(insufficientRes.status).toBe(200);
    const insufficientJson = await insufficientRes.json();
    expect(insufficientJson.collaborativeActive).toBe(false);
    expect(insufficientJson.recommendations[0].scores.scoringMode).toBe(
      "content_only_fallback",
    );
  });

  it("keeps click, impression, trailer_play, watchlist_add, and neutral mark_seen ineligible as BPR positives for authenticated users", async () => {
    const rlsClient = { rlsScoped: true };
    mockGetAuthenticatedUser.mockResolvedValue({ id: "auth-telemetry-user" });
    mockCreateSupabaseServerClient.mockResolvedValue(rlsClient);
    mockFetchUserProfile.mockResolvedValue({
      id: "auth-telemetry-user",
      username: "viewer",
      preferred_genres: [878],
      preferred_languages: ["en"],
      region: "IN",
      onboarding_completed: true,
      updated_at: "2026-12-12T00:00:00Z",
    });
    mockFetchSeenMovies.mockResolvedValue([
      {
        id: "s-neutral-1",
        user_id: "auth-telemetry-user",
        tmdb_id: 100,
        media_type: "movie",
        title: "Neutral Seen Movie",
        poster_path: null,
        genre_ids: [878],
        overview: "Thrilling mystery.",
        original_language: "en",
        vote_average: 8.1,
        feedback: "neutral",
        watched_at: "2026-12-10T10:00:00Z",
      },
    ]);
    mockFetchWatchlist.mockResolvedValue([
      {
        id: "w-1",
        user_id: "auth-telemetry-user",
        tmdb_id: 101,
        media_type: "movie",
        title: "Watchlisted Mapped Movie",
        poster_path: null,
        genre_ids: [878],
        added_at: "2026-12-11T10:00:00Z",
      },
    ]);
    const telemetryTypes = [
      "click",
      "impression",
      "trailer_play",
      "watchlist_add",
      "mark_seen",
    ] as const;
    mockFetchRecentRecommendationEvents.mockResolvedValue(
      telemetryTypes.map((eventType, idx) => ({
        id: `ev-${idx}`,
        user_id: "auth-telemetry-user",
        model_version_id: null,
        tmdb_id: idx % 2 === 0 ? 100 : 101,
        media_type: "movie" as const,
        event_type: eventType,
        rank_position: idx + 1,
        content_similarity_score: null,
        collaborative_score: null,
        quality_score: null,
        hybrid_score: null,
        match_percentage: null,
        scoring_mode: "content_only_fallback" as const,
        context_filters: {},
        created_at: `2026-12-12T0${idx}:00:00Z`,
      })),
    );

    const res = await handleRecommendationsPost(
      makePostRequest(makeBaseBody({ enableCollaborative: true })),
      { rateLimiter: new SlidingWindowRateLimiter() },
    );
    expect(res.status).toBe(200);
    const json = await res.json();
    expect(recommendationApiResponseSchema.safeParse(json).success).toBe(true);
    expect(json.viewerMode).toBe("authenticated");
    expect(json.collaborativeActive).toBe(false);
    expect(spyWeightedFoldIn).toHaveBeenCalledTimes(1);
    for (const item of json.recommendations) {
      expect(item.scores.scoringMode).toBe("content_only_fallback");
      expect(item.scores.collaborativeScore).toBeNull();
    }
  });

  it("supports configurable bounded library hydration limits and large histories cleanly", async () => {
    const rlsLargeClient = { client: "large-history-rls" };
    mockGetAuthenticatedUser.mockResolvedValue({ id: "auth-large-user" });
    mockCreateSupabaseServerClient.mockResolvedValue(rlsLargeClient);
    mockFetchUserProfile.mockResolvedValue({
      id: "auth-large-user",
      username: "large_history",
      preferred_genres: [878],
      preferred_languages: ["en"],
      region: "IN",
      onboarding_completed: true,
      updated_at: "2026-12-12T10:00:00Z",
    });

    const largeSeen = Array.from({ length: 500 }, (_, i) => ({
      id: `seen-${i}`,
      user_id: "auth-large-user",
      tmdb_id: 5_000 + i,
      media_type: "movie" as const,
      title: `Seen Movie ${i}`,
      poster_path: null,
      genre_ids: [878],
      overview: "Sci-fi exploration.",
      original_language: "en",
      vote_average: 7.5,
      feedback: i % 5 === 0 ? ("like" as const) : ("neutral" as const),
      watched_at: "2026-12-12T10:00:00Z",
    }));
    const boundedWatchlist = Array.from({ length: 120 }, (_, i) => ({
      id: `wl-${i}`,
      user_id: "auth-large-user",
      tmdb_id: 9_000 + i,
      media_type: "movie" as const,
      title: `Watchlist Movie ${i}`,
      poster_path: null,
      genre_ids: [878],
      added_at: "2026-12-12T10:00:00Z",
    }));
    mockFetchSeenMovies.mockResolvedValue(largeSeen);
    mockFetchWatchlist.mockResolvedValue(boundedWatchlist);
    mockFetchRecentRecommendationEvents.mockResolvedValue([]);

    mockDiscoverMedia.mockResolvedValue({
      page: 1,
      totalPages: 1,
      totalResults: 2,
      results: [
        makeMedia({ tmdbId: 5_000, title: "Already Seen 5000" }),
        makeMedia({ tmdbId: 99_101, title: "Fresh Sci-Fi Pick" }),
      ],
    });

    const res = await handleRecommendationsPost(
      makePostRequest(makeBaseBody({ enableCollaborative: false })),
      {
        rateLimiter: new SlidingWindowRateLimiter(),
        hydrationLimits: { seenLimit: 500, watchlistLimit: 120, eventsLimit: 150 },
      },
    );

    expect(res.status).toBe(200);
    expect(mockFetchSeenMovies).toHaveBeenCalledWith(
      rlsLargeClient,
      "auth-large-user",
      { limit: 500 },
    );
    expect(mockFetchWatchlist).toHaveBeenCalledWith(
      rlsLargeClient,
      "auth-large-user",
      { limit: 120 },
    );
    expect(mockFetchRecentRecommendationEvents).toHaveBeenCalledWith(
      rlsLargeClient,
      { limit: 150 },
    );

    const json = await res.json();
    expect(json.excludedSeenCount).toBe(1);
    expect(json.recommendations.map((r: { tmdbId: number }) => r.tmdbId)).toEqual([
      99_101,
    ]);
  });
});
