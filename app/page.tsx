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

function resolveCatalogRow(
  settled: PromiseSettledResult<PaginatedMediaResult<MediaItem>>,
  fallbackMessage: string,
): InitialCatalogRow {
  if (settled.status === "fulfilled") {
    return {
      items: settled.value.results,
      error: null,
    };
  }
  return {
    items: [],
    error: fallbackMessage,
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

  return {
    trending: {
      items: trendingItems,
      error: trendingError,
    },
    popularMovies: resolveCatalogRow(
      popularMoviesRes,
      "Unable to load popular movies right now.",
    ),
    popularTv: resolveCatalogRow(
      popularTvRes,
      "Unable to load popular TV series right now.",
    ),
    topRatedMovies: resolveCatalogRow(
      topRatedMoviesRes,
      "Unable to load top-rated movies right now.",
    ),
    topRatedTv: resolveCatalogRow(
      topRatedTvRes,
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
