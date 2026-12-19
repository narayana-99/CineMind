import {
  DiscoveryHomeClient,
  type DiscoveryInitialCatalog,
  type InitialCatalogRow,
} from "@/components/discovery/DiscoveryHomeClient";
import { getEnvStatus } from "@/lib/env.server";
import {
  getPopularMovies,
  getPopularTv,
  getTopRatedMovies,
  getTopRatedTv,
  getTrendingMovies,
  getTrendingTv,
} from "@/lib/tmdb/catalog";
import { mergeMovieAndTvGenres } from "@/lib/tmdb/genre-map";
import { getMovieGenres, getTvGenres } from "@/lib/tmdb/genres";
import type { GenreOption, MediaItem, PaginatedMediaResult } from "@/types/media";

export const dynamic = "force-dynamic";

const EMPTY_CATALOG: DiscoveryInitialCatalog = {
  trending: { items: [], error: null },
  popularMovies: { items: [], error: null },
  popularTv: { items: [], error: null },
  topRatedMovies: { items: [], error: null },
  topRatedTv: { items: [], error: null },
  movieGenres: [],
  tvGenres: [],
  unifiedGenres: [],
  genresError: null,
};

function interleaveMediaLists(
  movies: readonly MediaItem[],
  tv: readonly MediaItem[],
): MediaItem[] {
  const combined: MediaItem[] = [];
  const seenKeys = new Set<string>();
  const maxLen = Math.max(movies.length, tv.length);

  for (let i = 0; i < maxLen; i += 1) {
    for (const candidate of [movies[i], tv[i]]) {
      if (!candidate) {
        continue;
      }
      const key = `${candidate.mediaType}:${candidate.tmdbId}`;
      if (!seenKeys.has(key)) {
        seenKeys.add(key);
        combined.push(candidate);
      }
    }
  }

  return combined;
}

function excludeDisplayedMedia(
  settled: PromiseSettledResult<PaginatedMediaResult<MediaItem>>,
  excludedCompositeKeys: ReadonlySet<string>,
  fallbackMessage: string,
): InitialCatalogRow {
  if (settled.status !== "fulfilled") {
    return {
      items: [],
      error: fallbackMessage,
    };
  }
  return {
    items: settled.value.results.filter(
      (item) => !excludedCompositeKeys.has(`${item.mediaType}:${item.tmdbId}`),
    ),
    error: null,
  };
}

async function loadInitialCatalog(): Promise<DiscoveryInitialCatalog> {
  const [
    trendingMoviesRes,
    trendingTvRes,
    popularMoviesRes,
    popularTvRes,
    topRatedMoviesRes,
    topRatedTvRes,
    movieGenresRes,
    tvGenresRes,
  ] = await Promise.allSettled([
    getTrendingMovies("week", 1),
    getTrendingTv("week", 1),
    getPopularMovies(1, "IN"),
    getPopularTv(1),
    getTopRatedMovies(1, "IN"),
    getTopRatedTv(1),
    getMovieGenres("en-US"),
    getTvGenres("en-US"),
  ]);

  const trendingMovies =
    trendingMoviesRes.status === "fulfilled"
      ? trendingMoviesRes.value.results
      : [];
  const trendingTv =
    trendingTvRes.status === "fulfilled" ? trendingTvRes.value.results : [];
  const trendingItems = interleaveMediaLists(trendingMovies, trendingTv);
  const trendingError =
    trendingItems.length === 0 &&
    trendingMoviesRes.status === "rejected" &&
    trendingTvRes.status === "rejected"
      ? "Unable to load trending titles right now."
      : null;

  const movieGenres: readonly GenreOption[] =
    movieGenresRes.status === "fulfilled" ? movieGenresRes.value : [];
  const tvGenres: readonly GenreOption[] =
    tvGenresRes.status === "fulfilled" ? tvGenresRes.value : [];
  const unifiedGenres =
    movieGenres.length > 0 || tvGenres.length > 0
      ? mergeMovieAndTvGenres(movieGenres, tvGenres)
      : [];
  const genresError =
    movieGenresRes.status === "rejected" && tvGenresRes.status === "rejected"
      ? "Unable to load genre filters right now."
      : null;

  const displayedHeroAndTrendingKeys = new Set<string>(
    trendingItems.map((item) => `${item.mediaType}:${item.tmdbId}`),
  );
  // Hero falls back to first popular/top-rated movie if trending is empty
  if (trendingItems.length === 0) {
    const heroFallback =
      (popularMoviesRes.status === "fulfilled"
        ? popularMoviesRes.value.results[0]
        : undefined) ??
      (topRatedMoviesRes.status === "fulfilled"
        ? topRatedMoviesRes.value.results[0]
        : undefined);
    if (heroFallback) {
      displayedHeroAndTrendingKeys.add(
        `${heroFallback.mediaType}:${heroFallback.tmdbId}`,
      );
    }
  }

  const popularMoviesRow = excludeDisplayedMedia(
    popularMoviesRes,
    displayedHeroAndTrendingKeys,
    "Unable to load popular movies right now.",
  );
  const popularTvRow = excludeDisplayedMedia(
    popularTvRes,
    displayedHeroAndTrendingKeys,
    "Unable to load popular TV series right now.",
  );

  const topRatedExcludedKeys = new Set<string>(displayedHeroAndTrendingKeys);
  for (const item of [...popularMoviesRow.items, ...popularTvRow.items]) {
    topRatedExcludedKeys.add(`${item.mediaType}:${item.tmdbId}`);
  }

  return {
    trending: {
      items: trendingItems,
      error: trendingError,
    },
    popularMovies: popularMoviesRow,
    popularTv: popularTvRow,
    topRatedMovies: excludeDisplayedMedia(
      topRatedMoviesRes,
      topRatedExcludedKeys,
      "Unable to load top-rated movies right now.",
    ),
    topRatedTv: excludeDisplayedMedia(
      topRatedTvRes,
      topRatedExcludedKeys,
      "Unable to load top-rated TV series right now.",
    ),
    movieGenres,
    tvGenres,
    unifiedGenres,
    genresError,
  };
}

export default async function HomePage() {
  const envStatus = getEnvStatus();
  const initialCatalog = envStatus.tmdbConfigured
    ? await loadInitialCatalog()
    : EMPTY_CATALOG;

  return (
    <DiscoveryHomeClient
      envStatus={envStatus}
      initialCatalog={initialCatalog}
    />
  );
}
