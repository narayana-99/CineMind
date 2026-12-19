import "server-only";

import { z } from "zod";
import { computeBayesianQualitySignal } from "@/lib/ml/scoring";
import { isUnreleasedTitle } from "@/lib/tmdb/release-utils";
import {
  assertPositiveIntId,
  tmdbFetch,
  type TmdbQueryParams,
  TmdbValidationError,
} from "@/lib/tmdb/client";
import {
  compareMediaDeterministically,
  deduplicateMediaItems,
  normalizeMediaDetails,
  normalizeMovieItem,
  normalizeTvItem,
} from "@/lib/tmdb/normalizers";
import type {
  DiscoveryFilters,
  MediaDetails,
  MediaItem,
  PaginatedMediaResult,
  SupportedRegion,
  TmdbDetailsRaw,
  TmdbMovieRaw,
  TmdbPaginatedResponse,
  TmdbTvRaw,
  TrendingTimeWindow,
} from "@/types/media";

const CATALOG_REVALIDATE_SECONDS = 3_600;
const MAX_TMDB_PAGE = 500;
const DETAILS_LANGUAGE_PATTERN = /^[a-z]{2}(?:-[A-Z]{2})?$/;
export const EXCLUDED_TV_GENRE_IDS: ReadonlySet<number> = new Set([
  10763, // News
  10766, // Soap
  10767, // Talk
]);

export interface TvCatalogFilterOptions {
  readonly includeTalkNewsSoap?: boolean;
}

export interface TmdbDetailsOptions {
  readonly language?: string;
}

const supportedRegionSchema = z.enum([
  "IN",
  "US",
  "GB",
  "CA",
  "AU",
  "JP",
  "KR",
]);

const trendingWindowSchema = z.enum(["day", "week"]);

const discoverySortBySchema = z.enum([
  "popularity.desc",
  "vote_average.desc",
  "release_date.desc",
  "vote_count.desc",
]);

const originCountrySchema = z
  .string()
  .trim()
  .transform((value) => value.toUpperCase())
  .refine((value) => /^[A-Z]{2}$/.test(value), {
    message: "originCountry must be a 2-letter ISO 3166-1 country code.",
  });

const discoveryFiltersSchema = z
  .object({
    mediaType: z.enum(["all", "movie", "tv"]),
    genreIds: z.array(z.number().int().positive()).max(30),
    genreMode: z.enum(["and", "or"]),
    language: z.enum([
      "all",
      "en",
      "hi",
      "te",
      "ta",
      "ml",
      "kn",
      "bn",
      "ko",
      "ja",
      "es",
      "fr",
      "de",
    ]),
    yearFrom: z.number().int().min(1880).max(2100).nullable(),
    yearTo: z.number().int().min(1880).max(2100).nullable(),
    minRating: z.number().min(0).max(10).nullable(),
    providerId: z.number().int().positive().nullable(),
    region: supportedRegionSchema,
    originCountry: originCountrySchema.nullable().optional(),
    sortBy: discoverySortBySchema.optional(),
  })
  .refine(
    (f) => f.yearFrom === null || f.yearTo === null || f.yearFrom <= f.yearTo,
    "yearFrom must be less than or equal to yearTo",
  );

const tmdbPaginatedEnvelopeSchema = z
  .object({
    page: z.number().int().min(1),
    results: z.array(z.unknown()),
    total_pages: z.number().int().min(0),
    total_results: z.number().int().min(0),
  })
  .passthrough();

const tmdbDetailsEnvelopeSchema = z
  .object({
    id: z.number().int().positive(),
    title: z.string().nullish(),
    name: z.string().nullish(),
    overview: z.string().nullish(),
    original_language: z.string().nullish(),
    vote_average: z.number().nullish(),
    vote_count: z.number().nullish(),
    popularity: z.number().nullish(),
  })
  .passthrough();

// ------------------------------------------------------------------------------
// Input Validation Helpers
// ------------------------------------------------------------------------------

function assertValidPage(page: number): number {
  if (!Number.isInteger(page) || page < 1 || page > MAX_TMDB_PAGE) {
    throw new TmdbValidationError(
      `Invalid page "${page}": expected an integer between 1 and ${MAX_TMDB_PAGE}.`,
    );
  }
  return page;
}

function assertValidRegion(region: SupportedRegion): SupportedRegion {
  const parsed = supportedRegionSchema.safeParse(region);
  if (!parsed.success) {
    throw new TmdbValidationError(`Unsupported region "${region}".`);
  }
  return parsed.data;
}

function assertValidTimeWindow(
  timeWindow: TrendingTimeWindow,
): TrendingTimeWindow {
  const parsed = trendingWindowSchema.safeParse(timeWindow);
  if (!parsed.success) {
    throw new TmdbValidationError(
      `Invalid trending timeWindow "${timeWindow}": expected "day" or "week".`,
    );
  }
  return parsed.data;
}

function assertValidFilters(filters: DiscoveryFilters): DiscoveryFilters {
  const parsed = discoveryFiltersSchema.safeParse(filters);
  if (!parsed.success) {
    throw new TmdbValidationError(
      `Invalid discovery filters: ${parsed.error.issues[0]?.message ?? "invalid value"}`,
    );
  }
  return parsed.data;
}

async function fetchMovieList(
  endpointPath: string,
  query: TmdbQueryParams,
  cacheTags: readonly string[],
): Promise<PaginatedMediaResult<MediaItem>> {
  const response = await tmdbFetch<TmdbPaginatedResponse<TmdbMovieRaw>>(
    endpointPath,
    {
      query,
      cachePolicy: "public-cached",
      revalidateSeconds: CATALOG_REVALIDATE_SECONDS,
      cacheTags,
      schema: tmdbPaginatedEnvelopeSchema as unknown as z.ZodType<
        TmdbPaginatedResponse<TmdbMovieRaw>
      >,
    },
  );

  return {
    page: response.page,
    totalPages: response.total_pages,
    totalResults: response.total_results,
    results: deduplicateMediaItems(response.results.map(normalizeMovieItem)),
  };
}

async function fetchTvList(
  endpointPath: string,
  query: TmdbQueryParams,
  cacheTags: readonly string[],
): Promise<PaginatedMediaResult<MediaItem>> {
  const response = await tmdbFetch<TmdbPaginatedResponse<TmdbTvRaw>>(
    endpointPath,
    {
      query,
      cachePolicy: "public-cached",
      revalidateSeconds: CATALOG_REVALIDATE_SECONDS,
      cacheTags,
      schema: tmdbPaginatedEnvelopeSchema as unknown as z.ZodType<
        TmdbPaginatedResponse<TmdbTvRaw>
      >,
    },
  );

  return {
    page: response.page,
    totalPages: response.total_pages,
    totalResults: response.total_results,
    results: deduplicateMediaItems(response.results.map(normalizeTvItem)),
  };
}

// ------------------------------------------------------------------------------
// Movie Catalog Endpoints
// ------------------------------------------------------------------------------

export async function getPopularMovies(
  page = 1,
  region?: SupportedRegion,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validPage = assertValidPage(page);
  const validRegion = region ? assertValidRegion(region) : undefined;
  const pageResult = await fetchMovieList(
    "/movie/popular",
    { page: validPage, region: validRegion },
    ["tmdb:movie:popular"],
  );
  return {
    ...pageResult,
    results: pageResult.results.filter(
      (item) => !isUnreleasedTitle(item.releaseDate),
    ),
  };
}

export async function getTrendingMovies(
  timeWindow: TrendingTimeWindow = "week",
  page = 1,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validWindow = assertValidTimeWindow(timeWindow);
  const validPage = assertValidPage(page);
  return fetchMovieList(
    `/trending/movie/${validWindow}`,
    { page: validPage },
    [`tmdb:movie:trending:${validWindow}`],
  );
}

function sortByBayesianQuality(items: readonly MediaItem[]): MediaItem[] {
  return [...items].sort((a, b) => {
    const scoreDiff =
      computeBayesianQualitySignal(b.voteAverage, b.voteCount) -
      computeBayesianQualitySignal(a.voteAverage, a.voteCount);
    if (Math.abs(scoreDiff) > 1e-12) {
      return scoreDiff;
    }
    return (
      b.voteCount - a.voteCount ||
      b.popularity - a.popularity ||
      a.tmdbId - b.tmdbId
    );
  });
}

export async function getTopRatedMovies(
  page = 1,
  region?: SupportedRegion,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validPage = assertValidPage(page);
  const validRegion = region ? assertValidRegion(region) : undefined;
  const pageResult = await fetchMovieList(
    "/movie/top_rated",
    { page: validPage, region: validRegion },
    ["tmdb:movie:top_rated"],
  );
  return {
    ...pageResult,
    results: sortByBayesianQuality(pageResult.results),
  };
}

export async function getUpcomingMovies(
  page = 1,
  region?: SupportedRegion,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validPage = assertValidPage(page);
  const validRegion = region ? assertValidRegion(region) : undefined;
  return fetchMovieList(
    "/movie/upcoming",
    { page: validPage, region: validRegion },
    ["tmdb:movie:upcoming"],
  );
}

export async function getNowPlayingMovies(
  page = 1,
  region?: SupportedRegion,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validPage = assertValidPage(page);
  const validRegion = region ? assertValidRegion(region) : undefined;
  return fetchMovieList(
    "/movie/now_playing",
    { page: validPage, region: validRegion },
    ["tmdb:movie:now_playing"],
  );
}

function validateDetailsLanguage(language: string | undefined): string | undefined {
  if (language === undefined) {
    return undefined;
  }
  const trimmed = language.trim();
  if (!DETAILS_LANGUAGE_PATTERN.test(trimmed)) {
    throw new TmdbValidationError(
      `Invalid language "${language}": expected ISO code such as "en" or "en-US".`,
    );
  }
  return trimmed;
}

async function fetchMediaDetails(
  mediaType: "movie" | "tv",
  id: number,
  region: SupportedRegion,
  options?: TmdbDetailsOptions,
): Promise<MediaDetails> {
  const validId = assertPositiveIntId(
    id,
    mediaType === "movie" ? "movieId" : "tvId",
  );
  const validRegion = assertValidRegion(region);
  const validLanguage = validateDetailsLanguage(options?.language);

  const raw = await tmdbFetch<TmdbDetailsRaw>(`/${mediaType}/${validId}`, {
    query: {
      append_to_response: "videos,watch/providers,credits,recommendations,similar",
      ...(validLanguage !== undefined ? { language: validLanguage } : {}),
    },
    cachePolicy: "public-cached",
    revalidateSeconds: CATALOG_REVALIDATE_SECONDS,
    cacheTags: [
      `tmdb:${mediaType}:${validId}`,
      `tmdb:region:${validRegion}`,
      ...(validLanguage !== undefined ? [`tmdb:lang:${validLanguage}`] : []),
    ],
    schema: tmdbDetailsEnvelopeSchema as unknown as z.ZodType<TmdbDetailsRaw>,
  });

  return normalizeMediaDetails(raw, mediaType, validRegion);
}

export async function getMovieDetails(
  id: number,
  region: SupportedRegion = "IN",
  options?: TmdbDetailsOptions,
): Promise<MediaDetails> {
  return fetchMediaDetails("movie", id, region, options);
}

export async function getSimilarMovies(
  id: number,
  page = 1,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validId = assertPositiveIntId(id, "movieId");
  const validPage = assertValidPage(page);
  return fetchMovieList(
    `/movie/${validId}/similar`,
    { page: validPage },
    [`tmdb:movie:${validId}:similar`],
  );
}

export async function getMovieRecommendations(
  id: number,
  page = 1,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validId = assertPositiveIntId(id, "movieId");
  const validPage = assertValidPage(page);
  return fetchMovieList(
    `/movie/${validId}/recommendations`,
    { page: validPage },
    [`tmdb:movie:${validId}:recommendations`],
  );
}

// ------------------------------------------------------------------------------
// TV Catalog Endpoints
// ------------------------------------------------------------------------------

function filterExcludedTvGenres(
  items: readonly MediaItem[],
  includeTalkNewsSoap = false,
): MediaItem[] {
  if (includeTalkNewsSoap) {
    return [...items];
  }
  return items.filter(
    (item) => !item.genreIds.some((id) => EXCLUDED_TV_GENRE_IDS.has(id)),
  );
}

export async function getPopularTv(
  page = 1,
  options: TvCatalogFilterOptions = {},
): Promise<PaginatedMediaResult<MediaItem>> {
  const validPage = assertValidPage(page);
  const pageResult = await fetchTvList("/tv/popular", { page: validPage }, [
    "tmdb:tv:popular",
  ]);
  const released = pageResult.results.filter(
    (item) => !isUnreleasedTitle(item.releaseDate),
  );
  return {
    ...pageResult,
    results: filterExcludedTvGenres(released, options.includeTalkNewsSoap),
  };
}

export async function getTrendingTv(
  timeWindow: TrendingTimeWindow = "week",
  page = 1,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validWindow = assertValidTimeWindow(timeWindow);
  const validPage = assertValidPage(page);
  return fetchTvList(
    `/trending/tv/${validWindow}`,
    { page: validPage },
    [`tmdb:tv:trending:${validWindow}`],
  );
}

export async function getTopRatedTv(
  page = 1,
  options: TvCatalogFilterOptions = {},
): Promise<PaginatedMediaResult<MediaItem>> {
  const validPage = assertValidPage(page);
  const pageResult = await fetchTvList("/tv/top_rated", { page: validPage }, [
    "tmdb:tv:top_rated",
  ]);
  return {
    ...pageResult,
    results: sortByBayesianQuality(
      filterExcludedTvGenres(pageResult.results, options.includeTalkNewsSoap),
    ),
  };
}

export async function getAiringTodayTv(
  page = 1,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validPage = assertValidPage(page);
  return fetchTvList("/tv/airing_today", { page: validPage }, [
    "tmdb:tv:airing_today",
  ]);
}

export async function getOnTheAirTv(
  page = 1,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validPage = assertValidPage(page);
  return fetchTvList("/tv/on_the_air", { page: validPage }, [
    "tmdb:tv:on_the_air",
  ]);
}

export async function getTvDetails(
  id: number,
  region: SupportedRegion = "IN",
  options?: TmdbDetailsOptions,
): Promise<MediaDetails> {
  return fetchMediaDetails("tv", id, region, options);
}

export async function getSimilarTv(
  id: number,
  page = 1,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validId = assertPositiveIntId(id, "tvId");
  const validPage = assertValidPage(page);
  return fetchTvList(
    `/tv/${validId}/similar`,
    { page: validPage },
    [`tmdb:tv:${validId}:similar`],
  );
}

export async function getTvRecommendations(
  id: number,
  page = 1,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validId = assertPositiveIntId(id, "tvId");
  const validPage = assertValidPage(page);
  return fetchTvList(
    `/tv/${validId}/recommendations`,
    { page: validPage },
    [`tmdb:tv:${validId}:recommendations`],
  );
}

// ------------------------------------------------------------------------------
// Multi-Faceted Discovery (Movie, TV, and Combined Deterministic Merge)
// ------------------------------------------------------------------------------

function buildCommonDiscoverQuery(
  filters: DiscoveryFilters,
  page: number,
  sortBy: string,
): Record<string, string | number | boolean | undefined> {
  const genreSeparator = filters.genreMode === "and" ? "," : "|";
  const withGenres =
    filters.genreIds.length > 0
      ? filters.genreIds.join(genreSeparator)
      : undefined;

  return {
    page,
    sort_by: sortBy,
    include_adult: false,
    with_genres: withGenres,
    with_original_language:
      filters.language !== "all" ? filters.language : undefined,
    with_origin_country: filters.originCountry ?? undefined,
    "vote_average.gte": filters.minRating ?? undefined,
    "vote_count.gte": filters.minRating !== null ? 20 : undefined,
    with_watch_providers: filters.providerId ?? undefined,
    watch_region: filters.providerId !== null ? filters.region : undefined,
  };
}

export async function discoverMovies(
  filters: DiscoveryFilters,
  page = 1,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validFilters = assertValidFilters(filters);
  const validPage = assertValidPage(page);
  const tmdbSortBy =
    validFilters.sortBy === "release_date.desc"
      ? "primary_release_date.desc"
      : (validFilters.sortBy ?? "popularity.desc");

  const query: TmdbQueryParams = {
    ...buildCommonDiscoverQuery(validFilters, validPage, tmdbSortBy),
    region: validFilters.region,
    "primary_release_date.gte":
      validFilters.yearFrom !== null ? `${validFilters.yearFrom}-01-01` : undefined,
    "primary_release_date.lte":
      validFilters.yearTo !== null ? `${validFilters.yearTo}-12-31` : undefined,
  };

  return fetchMovieList("/discover/movie", query, ["tmdb:discover:movie"]);
}

export async function discoverTv(
  filters: DiscoveryFilters,
  page = 1,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validFilters = assertValidFilters(filters);
  const validPage = assertValidPage(page);
  const tmdbSortBy =
    validFilters.sortBy === "release_date.desc"
      ? "first_air_date.desc"
      : (validFilters.sortBy ?? "popularity.desc");

  const query: TmdbQueryParams = {
    ...buildCommonDiscoverQuery(validFilters, validPage, tmdbSortBy),
    "first_air_date.gte":
      validFilters.yearFrom !== null ? `${validFilters.yearFrom}-01-01` : undefined,
    "first_air_date.lte":
      validFilters.yearTo !== null ? `${validFilters.yearTo}-12-31` : undefined,
  };

  return fetchTvList("/discover/tv", query, ["tmdb:discover:tv"]);
}

function compareCombinedDiscoverItems(
  a: MediaItem,
  b: MediaItem,
  sortBy: DiscoveryFilters["sortBy"],
): number {
  if (sortBy === "vote_average.desc") {
    return (
      b.voteAverage - a.voteAverage ||
      b.voteCount - a.voteCount ||
      compareMediaDeterministically(a, b)
    );
  }
  if (sortBy === "release_date.desc") {
    return (
      (b.releaseYear ?? 0) - (a.releaseYear ?? 0) ||
      compareMediaDeterministically(a, b)
    );
  }
  if (sortBy === "vote_count.desc") {
    return b.voteCount - a.voteCount || compareMediaDeterministically(a, b);
  }
  return compareMediaDeterministically(a, b);
}

/**
 * Combined Movie + TV discovery when `filters.mediaType === "all"`.
 * Queries both `/discover/movie` and `/discover/tv` for `page`, deduplicates
 * by `(mediaType, tmdbId)`, sorts deterministically by the selected sort mode,
 * and preserves page items without dropping titles across page boundaries.
 */
export async function discoverMedia(
  filters: DiscoveryFilters,
  page = 1,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validFilters = assertValidFilters(filters);
  const validPage = assertValidPage(page);

  if (validFilters.mediaType === "movie") {
    return discoverMovies(validFilters, validPage);
  }

  if (validFilters.mediaType === "tv") {
    return discoverTv(validFilters, validPage);
  }

  const [moviesResult, tvResult] = await Promise.all([
    discoverMovies(validFilters, validPage),
    discoverTv(validFilters, validPage),
  ]);

  const combined = deduplicateMediaItems([
    ...moviesResult.results,
    ...tvResult.results,
  ]).sort((a, b) => compareCombinedDiscoverItems(a, b, validFilters.sortBy));

  return {
    page: validPage,
    totalPages: Math.max(moviesResult.totalPages, tvResult.totalPages),
    totalResults: moviesResult.totalResults + tvResult.totalResults,
    results: combined,
  };
}
