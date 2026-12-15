import "server-only";

import { z } from "zod";
import {
  assertPositiveIntId,
  tmdbFetch,
  TmdbValidationError,
} from "@/lib/tmdb/client";
import {
  normalizeWatchProvidersForRegion as normalizeWatchProvidersPure,
  type RawWatchProvidersInput,
} from "@/lib/tmdb/normalizers";
import type {
  MediaType,
  OttProvider,
  RegionalWatchProviders,
  SupportedRegion,
  TmdbWatchProviderRaw,
  TmdbWatchProviderRegionRaw,
} from "@/types/media";

const PROVIDER_CATALOG_REVALIDATE_SECONDS = 86_400;
const MEDIA_PROVIDERS_REVALIDATE_SECONDS = 3_600;

const supportedRegionSchema = z.enum([
  "IN",
  "US",
  "GB",
  "CA",
  "AU",
  "JP",
  "KR",
]);

const tmdbProviderItemSchema = z
  .object({
    provider_id: z.number().int().positive(),
    provider_name: z.string(),
    logo_path: z.string().nullable().optional(),
    display_priority: z.number().optional(),
    display_priorities: z.record(z.string(), z.number()).optional(),
  })
  .passthrough();

const tmdbProviderCatalogEnvelopeSchema = z
  .object({
    results: z.array(tmdbProviderItemSchema),
  })
  .passthrough();

const tmdbMediaWatchProvidersEnvelopeSchema = z
  .object({
    id: z.number().int().positive().optional(),
    results: z.record(z.string(), z.unknown()),
  })
  .passthrough();

/**
 * Validates and normalizes ISO 3166-1 alpha-2 region codes supported by CineMind.
 * Rejects malformed or unsupported codes with `TmdbValidationError`.
 */
export function validateProviderRegion(region: string): SupportedRegion {
  if (typeof region !== "string") {
    throw new TmdbValidationError("Region code must be a string.");
  }

  const normalized = region.trim().toUpperCase();
  if (!/^[A-Z]{2}$/.test(normalized)) {
    throw new TmdbValidationError(
      `Invalid ISO 3166-1 region code "${region}": expected a 2-letter code.`,
    );
  }

  const parsed = supportedRegionSchema.safeParse(normalized);
  if (!parsed.success) {
    throw new TmdbValidationError(
      `Unsupported region code "${region}": expected one of IN, US, GB, CA, AU, JP, KR.`,
    );
  }

  return parsed.data;
}

function normalizeCatalogProviderList(
  rawList: readonly TmdbWatchProviderRaw[],
  mediaType: MediaType,
  region: SupportedRegion,
): readonly OttProvider[] {
  const deduped = new Map<number, OttProvider>();

  for (const raw of rawList) {
    if (deduped.has(raw.provider_id)) {
      continue;
    }

    deduped.set(raw.provider_id, {
      providerId: raw.provider_id,
      providerName: raw.provider_name,
      logoPath: raw.logo_path ?? null,
      displayPriority:
        raw.display_priorities?.[region] ?? raw.display_priority ?? 999,
      categories: ["stream"],
      supportedMediaTypes: [mediaType],
    });
  }

  return Array.from(deduped.values()).sort((a, b) => {
    if (a.displayPriority !== b.displayPriority) {
      return a.displayPriority - b.displayPriority;
    }
    const byName = a.providerName.localeCompare(b.providerName);
    return byName !== 0 ? byName : a.providerId - b.providerId;
  });
}

/**
 * Fetches dynamic TMDB movie watch providers for `region` (24h cache,
 * keyed and tagged by region and media type). Never fabricates providers.
 */
export async function getMovieWatchProviders(
  region: SupportedRegion | string = "IN",
): Promise<readonly OttProvider[]> {
  const validRegion = validateProviderRegion(region);

  const response = await tmdbFetch<{
    readonly results: readonly TmdbWatchProviderRaw[];
  }>("/watch/providers/movie", {
    query: { watch_region: validRegion },
    cachePolicy: "public-cached",
    revalidateSeconds: PROVIDER_CATALOG_REVALIDATE_SECONDS,
    cacheTags: [
      "tmdb:providers:movie",
      `tmdb:providers:movie:${validRegion}`,
      `tmdb:region:${validRegion}`,
    ],
    schema: tmdbProviderCatalogEnvelopeSchema as unknown as z.ZodType<{
      readonly results: readonly TmdbWatchProviderRaw[];
    }>,
  });

  return normalizeCatalogProviderList(response.results, "movie", validRegion);
}

/**
 * Fetches dynamic TMDB TV watch providers for `region` (24h cache,
 * keyed and tagged by region and media type). Never fabricates providers.
 */
export async function getTvWatchProviders(
  region: SupportedRegion | string = "IN",
): Promise<readonly OttProvider[]> {
  const validRegion = validateProviderRegion(region);

  const response = await tmdbFetch<{
    readonly results: readonly TmdbWatchProviderRaw[];
  }>("/watch/providers/tv", {
    query: { watch_region: validRegion },
    cachePolicy: "public-cached",
    revalidateSeconds: PROVIDER_CATALOG_REVALIDATE_SECONDS,
    cacheTags: [
      "tmdb:providers:tv",
      `tmdb:providers:tv:${validRegion}`,
      `tmdb:region:${validRegion}`,
    ],
    schema: tmdbProviderCatalogEnvelopeSchema as unknown as z.ZodType<{
      readonly results: readonly TmdbWatchProviderRaw[];
    }>,
  });

  return normalizeCatalogProviderList(response.results, "tv", validRegion);
}

/**
 * Fetches and merges movie + TV watch providers for `region`, preserving
 * actual TMDB `providerId` values and tracking `supportedMediaTypes`.
 */
export async function getUnifiedWatchProviders(
  region: SupportedRegion | string = "IN",
): Promise<readonly OttProvider[]> {
  const validRegion = validateProviderRegion(region);

  const [movieProviders, tvProviders] = await Promise.all([
    getMovieWatchProviders(validRegion),
    getTvWatchProviders(validRegion),
  ]);

  const merged = new Map<number, OttProvider>();

  for (const provider of [...movieProviders, ...tvProviders]) {
    const existing = merged.get(provider.providerId);
    if (!existing) {
      merged.set(provider.providerId, provider);
      continue;
    }

    const mediaTypes = Array.from(
      new Set([
        ...existing.supportedMediaTypes,
        ...provider.supportedMediaTypes,
      ]),
    );

    merged.set(provider.providerId, {
      ...existing,
      logoPath: existing.logoPath ?? provider.logoPath,
      displayPriority: Math.min(
        existing.displayPriority,
        provider.displayPriority,
      ),
      supportedMediaTypes: mediaTypes,
    });
  }

  return Array.from(merged.values()).sort((a, b) => {
    if (a.displayPriority !== b.displayPriority) {
      return a.displayPriority - b.displayPriority;
    }
    const byName = a.providerName.localeCompare(b.providerName);
    return byName !== 0 ? byName : a.providerId - b.providerId;
  });
}

/**
 * Fetches per-title watch provider availability (`/movie/{id}/watch/providers`
 * or `/tv/{id}/watch/providers`) and normalizes Stream, Rent, and Buy options
 * for the requested `region`.
 */
export async function getMediaWatchProviders(
  mediaType: MediaType,
  tmdbId: number,
  region: SupportedRegion | string = "IN",
): Promise<RegionalWatchProviders> {
  if (mediaType !== "movie" && mediaType !== "tv") {
    throw new TmdbValidationError(
      `Invalid mediaType "${String(mediaType)}": expected "movie" or "tv".`,
    );
  }

  const validId = assertPositiveIntId(tmdbId, `${mediaType}Id`);
  const validRegion = validateProviderRegion(region);

  const response = await tmdbFetch<{
    readonly results: Readonly<Record<string, TmdbWatchProviderRegionRaw>>;
  }>(`/${mediaType}/${validId}/watch/providers`, {
    cachePolicy: "public-cached",
    revalidateSeconds: MEDIA_PROVIDERS_REVALIDATE_SECONDS,
    cacheTags: [
      `tmdb:${mediaType}:${validId}:providers`,
      `tmdb:region:${validRegion}`,
    ],
    schema: tmdbMediaWatchProvidersEnvelopeSchema as unknown as z.ZodType<{
      readonly results: Readonly<Record<string, TmdbWatchProviderRegionRaw>>;
    }>,
  });

  return normalizeWatchProvidersPure(response.results, validRegion, mediaType);
}

/**
 * Normalizes raw TMDB `watch/providers` results for a validated ISO region.
 */
export function normalizeWatchProvidersForRegion(
  rawResults: RawWatchProvidersInput,
  region: SupportedRegion | string,
  mediaType?: MediaType,
): RegionalWatchProviders {
  const validRegion = validateProviderRegion(region);
  return normalizeWatchProvidersPure(rawResults, validRegion, mediaType);
}

/**
 * Checks whether a TMDB `providerId` is available within a region's catalog
 * or a title's `RegionalWatchProviders` (`stream`, `rent`, or `buy`).
 */
export function isProviderAvailableInRegion(
  providerId: number,
  regionProviders: readonly OttProvider[] | RegionalWatchProviders,
): boolean {
  if (!Number.isInteger(providerId) || providerId <= 0) {
    return false;
  }

  if (Array.isArray(regionProviders)) {
    return regionProviders.some((p) => p.providerId === providerId);
  }

  const regional = regionProviders as RegionalWatchProviders;
  return (
    regional.stream.some((p) => p.providerId === providerId) ||
    regional.rent.some((p) => p.providerId === providerId) ||
    regional.buy.some((p) => p.providerId === providerId)
  );
}

/**
 * Clears stale provider filter selections when switching regions if the
 * previously selected provider is unavailable in the new region.
 */
export function reconcileProviderSelectionForRegion(
  selectedProviderId: number | null,
  regionProviders: readonly OttProvider[] | RegionalWatchProviders,
): number | null {
  if (selectedProviderId === null) {
    return null;
  }
  return isProviderAvailableInRegion(selectedProviderId, regionProviders)
    ? selectedProviderId
    : null;
}
