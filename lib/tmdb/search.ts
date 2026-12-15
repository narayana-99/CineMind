import "server-only";

import { z } from "zod";
import { tmdbFetch, TmdbValidationError } from "@/lib/tmdb/client";
import {
  deduplicateMediaItems,
  deduplicateSearchResults,
  normalizeMovieItem,
  normalizeMultiSearchItem,
  normalizeTvItem,
} from "@/lib/tmdb/normalizers";
import { validateProviderRegion } from "@/lib/tmdb/providers";
import type {
  MediaItem,
  PaginatedMediaResult,
  SearchResultItem,
  SupportedRegion,
  TmdbMovieRaw,
  TmdbMultiSearchRaw,
  TmdbPaginatedResponse,
  TmdbTvRaw,
} from "@/types/media";

const MAX_TMDB_SEARCH_PAGE = 500;
const MAX_SEARCH_QUERY_LENGTH = 200;
const SEARCH_LANGUAGE_PATTERN = /^[a-z]{2}(?:-[A-Z]{2})?$/;

export interface TmdbSearchOptions {
  readonly language?: string;
  readonly region?: SupportedRegion;
}

const tmdbSearchEnvelopeSchema = z
  .object({
    page: z.number().int().min(1),
    results: z.array(z.unknown()),
    total_pages: z.number().int().min(0),
    total_results: z.number().int().min(0),
  })
  .passthrough();

function normalizeAndValidateQuery(rawQuery: string): string {
  if (typeof rawQuery !== "string") {
    throw new TmdbValidationError("Search query must be a string.");
  }

  const trimmed = rawQuery.trim();
  if (trimmed.length === 0) {
    throw new TmdbValidationError("Search query cannot be empty.");
  }

  if (trimmed.length > MAX_SEARCH_QUERY_LENGTH) {
    throw new TmdbValidationError(
      `Search query exceeds maximum length of ${MAX_SEARCH_QUERY_LENGTH} characters.`,
    );
  }

  return trimmed;
}

function validateAndClampPage(rawPage: number): number {
  if (typeof rawPage !== "number" || !Number.isInteger(rawPage)) {
    throw new TmdbValidationError(
      `Invalid search page "${rawPage}": expected an integer.`,
    );
  }

  return Math.min(MAX_TMDB_SEARCH_PAGE, Math.max(1, rawPage));
}

function validateOptionalSearchOptions(options?: TmdbSearchOptions): {
  readonly language?: string;
  readonly region?: SupportedRegion;
} {
  if (!options) {
    return {};
  }

  let validatedLanguage: string | undefined;
  if (options.language !== undefined) {
    if (typeof options.language !== "string") {
      throw new TmdbValidationError("Search language must be a string.");
    }
    const trimmed = options.language.trim();
    if (!SEARCH_LANGUAGE_PATTERN.test(trimmed)) {
      throw new TmdbValidationError(
        `Invalid search language "${options.language}": expected ISO code such as "en" or "en-US".`,
      );
    }
    validatedLanguage = trimmed;
  }

  const validatedRegion =
    options.region !== undefined
      ? validateProviderRegion(options.region)
      : undefined;

  return {
    ...(validatedLanguage !== undefined
      ? { language: validatedLanguage }
      : {}),
    ...(validatedRegion !== undefined ? { region: validatedRegion } : {}),
  };
}

/**
 * Searches TMDB movies using `no-store` caching so arbitrary user-entered
 * search queries never enter shared server Data Cache entries.
 */
export async function searchMovies(
  query: string,
  page = 1,
  options?: TmdbSearchOptions,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validQuery = normalizeAndValidateQuery(query);
  const clampedPage = validateAndClampPage(page);
  const validOptions = validateOptionalSearchOptions(options);

  const response = await tmdbFetch<TmdbPaginatedResponse<TmdbMovieRaw>>(
    "/search/movie",
    {
      query: {
        query: validQuery,
        page: clampedPage,
        include_adult: false,
        ...(validOptions.language !== undefined
          ? { language: validOptions.language }
          : {}),
        ...(validOptions.region !== undefined
          ? { region: validOptions.region }
          : {}),
      },
      cachePolicy: "no-store",
      schema: tmdbSearchEnvelopeSchema as unknown as z.ZodType<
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

/**
 * Searches TMDB TV series using `no-store` caching so arbitrary user-entered
 * search queries never enter shared server Data Cache entries.
 */
export async function searchTv(
  query: string,
  page = 1,
  options?: TmdbSearchOptions,
): Promise<PaginatedMediaResult<MediaItem>> {
  const validQuery = normalizeAndValidateQuery(query);
  const clampedPage = validateAndClampPage(page);
  const validOptions = validateOptionalSearchOptions(options);

  const response = await tmdbFetch<TmdbPaginatedResponse<TmdbTvRaw>>(
    "/search/tv",
    {
      query: {
        query: validQuery,
        page: clampedPage,
        include_adult: false,
        ...(validOptions.language !== undefined
          ? { language: validOptions.language }
          : {}),
      },
      cachePolicy: "no-store",
      schema: tmdbSearchEnvelopeSchema as unknown as z.ZodType<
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

/**
 * Performs multi-entity search across movies, TV series, and people using
 * `no-store` caching to keep user search queries out of shared cache entries.
 */
export async function searchMulti(
  query: string,
  page = 1,
  options?: TmdbSearchOptions,
): Promise<PaginatedMediaResult<SearchResultItem>> {
  const validQuery = normalizeAndValidateQuery(query);
  const clampedPage = validateAndClampPage(page);
  const validOptions = validateOptionalSearchOptions(options);

  const response = await tmdbFetch<TmdbPaginatedResponse<TmdbMultiSearchRaw>>(
    "/search/multi",
    {
      query: {
        query: validQuery,
        page: clampedPage,
        include_adult: false,
        ...(validOptions.language !== undefined
          ? { language: validOptions.language }
          : {}),
      },
      cachePolicy: "no-store",
      schema: tmdbSearchEnvelopeSchema as unknown as z.ZodType<
        TmdbPaginatedResponse<TmdbMultiSearchRaw>
      >,
    },
  );

  const normalized: SearchResultItem[] = [];
  for (const rawItem of response.results) {
    const mapped = normalizeMultiSearchItem(rawItem);
    if (mapped !== null) {
      normalized.push(mapped);
    }
  }

  return {
    page: response.page,
    totalPages: response.total_pages,
    totalResults: response.total_results,
    results: deduplicateSearchResults(normalized),
  };
}
