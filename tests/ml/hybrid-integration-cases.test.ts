import fs from "node:fs/promises";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearArtifactBundleCache } from "@/lib/ml/artifacts";
import { recommendForUserServer } from "@/lib/ml/recommend-server";
import type {
  DiscoveryFilters,
  MediaItem,
  PublicModelMetadata,
  SeenMediaEntry,
} from "@/types/media";

const mockDiscoverMedia = vi.fn();
const mockGetTrendingMovies = vi.fn();
const mockGetTrendingTv = vi.fn();
const mockGetTopRatedMovies = vi.fn();
const mockGetTopRatedTv = vi.fn();

vi.mock("@/lib/tmdb/catalog", () => ({
  discoverMedia: (...args: unknown[]) => mockDiscoverMedia(...args),
  getTrendingMovies: (...args: unknown[]) => mockGetTrendingMovies(...args),
  getTrendingTv: (...args: unknown[]) => mockGetTrendingTv(...args),
  getTopRatedMovies: (...args: unknown[]) => mockGetTopRatedMovies(...args),
  getTopRatedTv: (...args: unknown[]) => mockGetTopRatedTv(...args),
}));

const ARTIFACTS_ROOT = path.resolve(process.cwd(), "ml/data/artifacts");
const V110_MANIFEST_PATH = path.join(
  ARTIFACTS_ROOT,
  "bpr-ml25m-v1.1.0",
  "manifest.json",
);
const V110_INDEX_PATH = path.join(
  ARTIFACTS_ROOT,
  "bpr-ml25m-v1.1.0",
  "item_index.json",
);

const DEFAULT_FILTERS: DiscoveryFilters = {
  mediaType: "all",
  genreIds: [],
  genreMode: "or",
  language: "all",
  yearFrom: null,
  yearTo: null,
  minRating: null,
  providerId: null,
  region: "IN",
};

function makeMedia(
  tmdbId: number,
  mediaType: "movie" | "tv",
  overrides: Partial<MediaItem> = {},
): MediaItem {
  return {
    tmdbId,
    mediaType,
    title: `${mediaType === "tv" ? "Series" : "Movie"} ${tmdbId}`,
    originalTitle: `${mediaType === "tv" ? "Series" : "Movie"} ${tmdbId}`,
    overview:
      "A compelling science fiction drama about interstellar survival and discovery.",
    posterPath: `/poster-${tmdbId}.jpg`,
    backdropPath: `/backdrop-${tmdbId}.jpg`,
    releaseDate: "2024-05-01",
    releaseYear: 2024,
    genreIds: mediaType === "tv" ? [10765, 18] : [878, 18],
    originalLanguage: "en",
    voteAverage: 8.1,
    voteCount: 3500,
    popularity: 120,
    ...overrides,
  };
}

function makeSeenEntry(
  tmdbId: number,
  mediaType: "movie" | "tv",
  feedback: "like" | "neutral" | "dislike" = "like",
): SeenMediaEntry {
  return {
    tmdbId,
    mediaType,
    title: `Seen ${tmdbId}`,
    posterPath: null,
    genreIds: mediaType === "tv" ? [10765, 18] : [878, 18],
    overview: "Space exploration mission across unknown galaxies.",
    originalLanguage: "en",
    voteAverage: 8.4,
    feedback,
    watchedAt: "2026-12-10T10:00:00Z",
  };
}

describe("Hybrid Movie & TV Recommendation Integration Cases", () => {
  let v110Metadata: PublicModelMetadata;
  let mappedIds: number[];

  beforeEach(async () => {
    vi.clearAllMocks();
    clearArtifactBundleCache();

    const [rawManifest, rawIndex] = await Promise.all([
      fs.readFile(V110_MANIFEST_PATH, "utf-8"),
      fs.readFile(V110_INDEX_PATH, "utf-8"),
    ]);
    const manifest = JSON.parse(rawManifest) as {
      algorithm: string;
      framework: string;
      createdAt: string;
    };
    const indexJson = JSON.parse(rawIndex) as {
      items: Array<{ tmdbId: number }>;
    };
    mappedIds = indexJson.items.slice(0, 6).map((entry) => entry.tmdbId);

    v110Metadata = {
      id: "00000000-0000-4000-8000-000000000110",
      versionTag: "bpr-ml25m-v1.1.0",
      algorithm: manifest.algorithm,
      framework: manifest.framework,
      isActive: true,
      trainedAt: manifest.createdAt,
    };

    const emptyPage = {
      page: 1,
      totalPages: 1,
      totalResults: 0,
      results: [],
    };
    mockGetTrendingMovies.mockResolvedValue(emptyPage);
    mockGetTrendingTv.mockResolvedValue(emptyPage);
    mockGetTopRatedMovies.mockResolvedValue(emptyPage);
    mockGetTopRatedTv.mockResolvedValue(emptyPage);

    mockDiscoverMedia.mockImplementation(
      async (filters: DiscoveryFilters) => {
        const moviePool: MediaItem[] = [
          makeMedia(mappedIds[2]!, "movie", {
            title: "Mapped BPR Candidate 1",
          }),
          makeMedia(mappedIds[3]!, "movie", {
            title: "Mapped BPR Candidate 2",
          }),
          makeMedia(999_000_777, "movie", {
            title: "Unmapped TMDB Discovery Movie",
          }),
          makeMedia(mappedIds[0]!, "movie", {
            title: "Already Seen Movie",
          }),
        ];
        const tvPool: MediaItem[] = [
          makeMedia(999_000_888, "tv", {
            title: "Global Discovery Series",
          }),
          makeMedia(999_000_999, "tv", {
            title: "Dismissed Series",
          }),
        ];

        const results =
          filters.mediaType === "movie"
            ? moviePool
            : filters.mediaType === "tv"
              ? tvPool
              : [...moviePool, ...tvPool];

        return {
          page: 1,
          totalPages: 1,
          totalResults: results.length,
          results,
        };
      },
    );
  });

  afterEach(() => {
    clearArtifactBundleCache();
  });

  it("supports new cold-start users with clear explanations and zero fabricated BPR scores", async () => {
    const result = await recommendForUserServer({
      filters: DEFAULT_FILTERS,
      artifactOptions: {
        artifactsRoot: ARTIFACTS_ROOT,
        activeMetadata: v110Metadata,
      },
    });

    expect(result.isColdStart).toBe(true);
    expect(result.collaborativeActive).toBe(false);
    expect(result.coldStartScenario).toBe("no_history_no_prefs");
    expect(result.recommendations.length).toBeGreaterThan(0);
    for (const item of result.recommendations) {
      expect(item.scores.scoringMode).toBe("cold_start_bayesian");
      expect(item.scores.collaborativeDetails?.rawBprScore ?? null).toBeNull();
      expect(item.explanation.summary.trim().length).toBeGreaterThan(0);
    }
  });

  it("activates real BPR collaborative scoring for existing users while retaining unmapped TMDB titles and excluding seen/dismissed items", async () => {
    const result = await recommendForUserServer({
      filters: DEFAULT_FILTERS,
      seenHistory: [
        makeSeenEntry(mappedIds[0]!, "movie", "like"),
        makeSeenEntry(mappedIds[1]!, "movie", "like"),
      ],
      interactionSignals: [
        {
          tmdbId: 999_000_999,
          mediaType: "tv",
          eventType: "dismiss",
          timestamp: "2026-12-12T10:00:00Z",
        },
      ],
      enableCollaborative: true,
      artifactOptions: {
        artifactsRoot: ARTIFACTS_ROOT,
        activeMetadata: v110Metadata,
      },
    });

    expect(result.artifactStatus).toBe("loaded");
    expect(result.collaborativeActive).toBe(true);
    expect(result.excludedSeenCount).toBe(1);
    expect(result.excludedDismissedCount).toBe(1);

    const ids = result.recommendations.map(
      (r) => `${r.mediaType}:${r.tmdbId}`,
    );
    expect(ids).not.toContain(`movie:${mappedIds[0]}`);
    expect(ids).not.toContain("tv:999000999");
    expect(ids).toContain("movie:999000777");
    expect(ids).toContain("tv:999000888");

    const mappedRec = result.recommendations.find(
      (r) => r.tmdbId === mappedIds[2],
    );
    expect(mappedRec?.scores.scoringMode).toBe("hybrid_cf_cb");
    expect(mappedRec?.scores.collaborativeDetails?.isEligible).toBe(true);
    expect(
      typeof mappedRec?.scores.collaborativeDetails?.rawBprScore,
    ).toBe("number");

    const unmappedRec = result.recommendations.find(
      (r) => r.tmdbId === 999_000_777,
    );
    expect(unmappedRec?.scores.collaborativeDetails?.isEligible).toBe(false);
    expect(unmappedRec?.scores.collaborativeDetails?.rawBprScore).toBeNull();
    expect(unmappedRec?.explanation.summary.trim().length).toBeGreaterThan(0);
  });

  it("handles sparse users (1 like) and unavailable BPR artifacts via content-based fallback for both movies and TV", async () => {
    const sparseResult = await recommendForUserServer({
      filters: { ...DEFAULT_FILTERS, mediaType: "movie" },
      seenHistory: [makeSeenEntry(mappedIds[0]!, "movie", "like")],
      enableCollaborative: true,
      artifactOptions: {
        artifactsRoot: ARTIFACTS_ROOT,
        activeMetadata: v110Metadata,
      },
    });

    expect(sparseResult.collaborativeActive).toBe(false);
    expect(sparseResult.fallbackReasons).toContain(
      "insufficient_collaborative_history",
    );
    expect(
      sparseResult.recommendations.every((r) => r.mediaType === "movie"),
    ).toBe(true);

    const tvUnavailableResult = await recommendForUserServer({
      filters: { ...DEFAULT_FILTERS, mediaType: "tv" },
      seenHistory: [
        makeSeenEntry(mappedIds[0]!, "movie", "like"),
        makeSeenEntry(mappedIds[1]!, "movie", "like"),
      ],
      enableCollaborative: true,
      artifactOptions: {
        artifactsRoot: path.join(ARTIFACTS_ROOT, "does-not-exist"),
        activeMetadata: null,
      },
    });

    expect(tvUnavailableResult.artifactStatus).toBe("unavailable");
    expect(tvUnavailableResult.collaborativeActive).toBe(false);
    expect(tvUnavailableResult.fallbackReasons).toContain(
      "artifact_unavailable",
    );
    expect(tvUnavailableResult.recommendations.length).toBeGreaterThan(0);
    expect(
      tvUnavailableResult.recommendations.every((r) => r.mediaType === "tv"),
    ).toBe(true);
  });
});
