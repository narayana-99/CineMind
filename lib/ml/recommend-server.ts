import "server-only";

import {
  type LoadArtifactOptions,
  loadActiveMlArtifactBundle,
} from "@/lib/ml/artifacts";
import { type UserInteractionSignal } from "@/lib/ml/interactions";
import {
  DEFAULT_MAX_CANDIDATES,
  DEFAULT_PAGE_SIZE,
  HARD_MAX_CANDIDATES,
  type HybridRecommendationResult,
  rankAllHybridRecommendations,
  type RankingWeightsConfig,
  RecommenderValidationError,
  validateRecommenderPagination,
} from "@/lib/ml/recommender";
import {
  discoverMedia,
  getTopRatedMovies,
  getTopRatedTv,
  getTrendingMovies,
  getTrendingTv,
} from "@/lib/tmdb/catalog";
import { resolveGenresForMediaType } from "@/lib/tmdb/genre-map";
import type {
  DiscoveryFilters,
  DiscoverySortBy,
  MediaItem,
  PaginatedMediaResult,
  PublicModelMetadata,
  RecommendationSortBy,
  SeenMediaEntry,
  UserPreferences,
} from "@/types/media";

const TMDB_SINGLE_DISCOVER_PAGE_SIZE = 20;
const TMDB_COMBINED_DISCOVER_PAGE_SIZE = 40;
const MAX_TMDB_DISCOVER_PAGE = 500;

export type DiscoverySourceMode = "hybrid" | "discover_strict";

export interface ServerRecommendRequest {
  readonly filters: DiscoveryFilters;
  readonly preferences?: Partial<UserPreferences>;
  readonly seenHistory?: readonly SeenMediaEntry[];
  readonly interactionSignals?: readonly UserInteractionSignal[];
  readonly enableCollaborative?: boolean;
  readonly discoverySource?: DiscoverySourceMode;
  readonly sortBy?: RecommendationSortBy;
  readonly rankingWeights?: RankingWeightsConfig;
  readonly page?: number;
  readonly pageSize?: number;
  readonly artifactOptions?: LoadArtifactOptions & {
    readonly activeMetadata?: PublicModelMetadata | null;
  };
}

function toTmdbSortBy(
  sortBy: RecommendationSortBy | undefined,
): DiscoverySortBy | undefined {
  switch (sortBy) {
    case "popularity":
      return "popularity.desc";
    case "rating":
      return "vote_average.desc";
    case "newest":
      return "release_date.desc";
    default:
      return undefined;
  }
}

/**
 * Determines whether broad secondary TMDB pools (`trending`, `top_rated`) may
 * supplement `/discover`. Explicitly skipped for `discover_strict`, narrow
 * filters (provider, language, origin country, release year, minimum rating,
 * multi-genre), explicit non-hybrid sort orders, or deeper pages (`page > 1`)
 * to protect TMDB quota and keep strict filter results.
 */
export function shouldIncludeSecondaryCandidatePools(
  filters: DiscoveryFilters,
  page: number,
  discoverySource: DiscoverySourceMode = "hybrid",
  sortBy: RecommendationSortBy = "hybrid",
): boolean {
  if (discoverySource === "discover_strict") {
    return false;
  }
  if (sortBy !== "hybrid") {
    return false;
  }
  if (page > 1) {
    return false;
  }
  if (filters.providerId !== null) {
    return false;
  }
  if (filters.language !== "all") {
    return false;
  }
  if ((filters.originCountry ?? null) !== null) {
    return false;
  }
  if (filters.yearFrom !== null || filters.yearTo !== null) {
    return false;
  }
  if (filters.minRating !== null) {
    return false;
  }
  if (filters.genreIds.length > 1) {
    return false;
  }
  return true;
}

/**
 * Server-only orchestrator connecting page-aware TMDB catalog retrieval,
 * strict filter enforcement, validated ML artifact loading, and Stage A/B ranking.
 */
export async function recommendForUserServer(
  request: ServerRecommendRequest,
): Promise<HybridRecommendationResult> {
  const { filters } = request;
  const { page, pageSize } = validateRecommenderPagination(
    request.page ?? 1,
    request.pageSize ?? DEFAULT_PAGE_SIZE,
  );

  const itemsPerDiscoverCall =
    filters.mediaType === "all"
      ? TMDB_COMBINED_DISCOVER_PAGE_SIZE
      : TMDB_SINGLE_DISCOVER_PAGE_SIZE;

  const globalStart = (page - 1) * pageSize;
  const globalEnd = page * pageSize;
  const firstTmdbPage = Math.floor(globalStart / itemsPerDiscoverCall) + 1;
  const lastTmdbPage = Math.ceil(globalEnd / itemsPerDiscoverCall);

  if (firstTmdbPage > MAX_TMDB_DISCOVER_PAGE) {
    throw new RecommenderValidationError(
      `Requested page "${page}" exceeds TMDB maximum discover page limit (${MAX_TMDB_DISCOVER_PAGE}).`,
    );
  }

  const boundedLastTmdbPage = Math.min(MAX_TMDB_DISCOVER_PAGE, lastTmdbPage);

  // Translate cross-media genres cleanly when querying Movie vs TV TMDB endpoints
  const resolvedGenres = resolveGenresForMediaType(
    filters.genreIds,
    filters.mediaType,
    filters.genreMode,
  );

  const runMovieDiscover =
    (filters.mediaType === "all" || filters.mediaType === "movie") &&
    (filters.genreIds.length === 0 ||
      (resolvedGenres.movie?.mappedIds.length ?? 0) > 0);
  const runTvDiscover =
    (filters.mediaType === "all" || filters.mediaType === "tv") &&
    (filters.genreIds.length === 0 ||
      (resolvedGenres.tv?.mappedIds.length ?? 0) > 0);

  const tmdbSortBy = toTmdbSortBy(request.sortBy) ?? filters.sortBy;
  const movieDiscoveryFilters: DiscoveryFilters = {
    ...filters,
    mediaType: "movie",
    genreIds: resolvedGenres.movie?.mappedIds ?? filters.genreIds,
    ...(tmdbSortBy !== undefined ? { sortBy: tmdbSortBy } : {}),
  };
  const tvDiscoveryFilters: DiscoveryFilters = {
    ...filters,
    mediaType: "tv",
    genreIds: resolvedGenres.tv?.mappedIds ?? filters.genreIds,
    ...(tmdbSortBy !== undefined ? { sortBy: tmdbSortBy } : {}),
  };

  async function fetchDiscoverPage(
    tmdbPage: number,
  ): Promise<PaginatedMediaResult<MediaItem>> {
    if (!runMovieDiscover && !runTvDiscover) {
      return {
        page: tmdbPage,
        totalPages: 0,
        totalResults: 0,
        results: [],
      };
    }

    if (runMovieDiscover && !runTvDiscover) {
      return discoverMedia(movieDiscoveryFilters, tmdbPage);
    }

    if (!runMovieDiscover && runTvDiscover) {
      return discoverMedia(tvDiscoveryFilters, tmdbPage);
    }

    const [movies, tv] = await Promise.all([
      discoverMedia(movieDiscoveryFilters, tmdbPage),
      discoverMedia(tvDiscoveryFilters, tmdbPage),
    ]);

    return {
      page: tmdbPage,
      totalPages: Math.max(movies.totalPages, tv.totalPages),
      totalResults: movies.totalResults + tv.totalResults,
      results: [...movies.results, ...tv.results],
    };
  }

  const sortBy = request.sortBy ?? "hybrid";
  const includeSecondary = shouldIncludeSecondaryCandidatePools(
    filters,
    page,
    request.discoverySource ?? "hybrid",
    sortBy,
  );

  // Fetch initial aligned TMDB discover page + eligible secondary pools + active ML bundle
  const [
    discoverPoolResult,
    trendingMoviesResult,
    trendingTvResult,
    topMoviesResult,
    topTvResult,
    artifactResult,
  ] = await Promise.allSettled([
    fetchDiscoverPage(firstTmdbPage),
    includeSecondary && runMovieDiscover
      ? getTrendingMovies("week", 1)
      : Promise.resolve(null),
    includeSecondary && runTvDiscover
      ? getTrendingTv("week", 1)
      : Promise.resolve(null),
    includeSecondary && runMovieDiscover
      ? getTopRatedMovies(1, filters.region)
      : Promise.resolve(null),
    includeSecondary && runTvDiscover
      ? getTopRatedTv(1)
      : Promise.resolve(null),
    loadActiveMlArtifactBundle(request.artifactOptions),
  ]);

  if (discoverPoolResult.status === "rejected") {
    throw discoverPoolResult.reason;
  }

  const firstDiscover = discoverPoolResult.value;
  const reportedTotalPages = Math.max(0, firstDiscover.totalPages);
  const reportedTotalResults = Math.max(0, firstDiscover.totalResults);

  const outOfRangePage =
    firstTmdbPage > 1 &&
    (reportedTotalPages === 0 || firstTmdbPage > reportedTotalPages);

  const candidatePool: MediaItem[] = outOfRangePage
    ? []
    : [...firstDiscover.results];

  // Fetch any remaining discover pages strictly within reported TMDB bounds
  if (
    !outOfRangePage &&
    boundedLastTmdbPage > firstTmdbPage &&
    reportedTotalPages > firstTmdbPage
  ) {
    const finalDiscoverPage = Math.min(boundedLastTmdbPage, reportedTotalPages);
    const remainingPages: number[] = [];
    for (let p = firstTmdbPage + 1; p <= finalDiscoverPage; p++) {
      remainingPages.push(p);
    }

    const extraResults = await Promise.all(
      remainingPages.map((p) => fetchDiscoverPage(p)),
    );
    for (const extra of extraResults) {
      candidatePool.push(...extra.results);
    }
  }

  if (!outOfRangePage && includeSecondary) {
    for (const secondary of [
      trendingMoviesResult,
      trendingTvResult,
      topMoviesResult,
      topTvResult,
    ]) {
      if (secondary.status === "fulfilled" && secondary.value !== null) {
        candidatePool.push(...secondary.value.results);
      }
    }
  }

  const loadedArtifact =
    artifactResult.status === "fulfilled"
      ? artifactResult.value
      : ({
          status: "unavailable",
          reasonCode: "ARTIFACT_NOT_FOUND",
          message: "ML artifact could not be loaded.",
        } as const);

  const batchBaseOffset = (firstTmdbPage - 1) * itemsPerDiscoverCall;
  const localStart = Math.max(0, globalStart - batchBaseOffset);
  const maxCandidates = Math.min(
    HARD_MAX_CANDIDATES,
    Math.max(DEFAULT_MAX_CANDIDATES, localStart + pageSize),
  );

  const batch = rankAllHybridRecommendations({
    candidates: candidatePool,
    preferences: request.preferences,
    activeFilters: filters,
    seenHistory: request.seenHistory,
    interactionSignals: request.interactionSignals,
    vocabulary:
      loadedArtifact.status === "loaded"
        ? loadedArtifact.bundle.tfidfVocabulary
        : null,
    itemFactorStore:
      loadedArtifact.status === "loaded"
        ? loadedArtifact.bundle.itemFactors
        : null,
    artifactStatus: loadedArtifact.status,
    artifactVersionTag:
      loadedArtifact.status === "loaded"
        ? loadedArtifact.bundle.versionTag
        : null,
    artifactTrained:
      loadedArtifact.status === "loaded"
        ? loadedArtifact.bundle.trained
        : false,
    enableCollaborative: request.enableCollaborative,
    rankingWeights: request.rankingWeights,
    retrievalOptions: {
      enforceActiveFilters: true,
      excludeDismissed: true,
      maxCandidates,
    },
  });

  const orderedItems =
    sortBy === "hybrid"
      ? batch.rankedItems
      : [...batch.rankedItems].sort((a, b) => {
          if (sortBy === "popularity") {
            return (
              b.popularity - a.popularity ||
              b.scores.hybridScore - a.scores.hybridScore ||
              a.tmdbId - b.tmdbId
            );
          }
          if (sortBy === "rating") {
            return (
              b.voteAverage - a.voteAverage ||
              b.voteCount - a.voteCount ||
              b.popularity - a.popularity ||
              a.tmdbId - b.tmdbId
            );
          }
          return (
            (b.releaseYear ?? 0) - (a.releaseYear ?? 0) ||
            b.popularity - a.popularity ||
            a.tmdbId - b.tmdbId
          );
        });

  const paginatedRecommendations = outOfRangePage
    ? []
    : orderedItems.slice(localStart, localStart + pageSize);

  const maxDiscoverTotal = MAX_TMDB_DISCOVER_PAGE * itemsPerDiscoverCall;
  const cappedReportedTotal = Math.min(reportedTotalResults, maxDiscoverTotal);

  const totalItems = outOfRangePage
    ? cappedReportedTotal
    : firstTmdbPage === 1 && reportedTotalPages <= boundedLastTmdbPage
      ? batch.totalCandidatesEvaluated
      : Math.max(batchBaseOffset + batch.totalCandidatesEvaluated, cappedReportedTotal);

  const totalPages = totalItems === 0 ? 0 : Math.ceil(totalItems / pageSize);

  return {
    spotlight:
      firstTmdbPage === 1
        ? (orderedItems[0] ?? null)
        : (paginatedRecommendations[0] ?? null),
    recommendations: paginatedRecommendations,
    totalCandidatesEvaluated: batch.totalCandidatesEvaluated,
    excludedSeenCount: batch.excludedSeenCount,
    isColdStart: batch.isColdStart,
    collaborativeActive: batch.collaborativeActive,
    modelVersionTag: batch.modelVersionTag,
    pagination: {
      page,
      pageSize,
      totalItems,
      totalPages,
    },
    coldStartScenario: batch.coldStartScenario,
    artifactStatus: batch.artifactStatus,
    modelTrained: batch.modelTrained,
    usedTextVocabulary: batch.usedTextVocabulary,
    fallbackReasons: batch.fallbackReasons,
    excludedDismissedCount: batch.excludedDismissedCount,
    invalidCandidateCount: batch.invalidCandidateCount,
    rankingWeightsVersion: batch.rankingWeightsVersion,
  };
}
