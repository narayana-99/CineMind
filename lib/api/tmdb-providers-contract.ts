import { z } from "zod";
import {
  mediaTypeSchema,
  supportedRegionSchema,
} from "@/lib/api/recommendations-contract";
import {
  parseStrictUrlQueryParams,
  tmdbPositiveIntFromQuerySchema,
  tmdbPositiveIntIdSchema,
  tmdbRegionSchema,
} from "@/lib/api/tmdb-query-utils";
import type { MediaType, RegionalWatchProviders } from "@/types/media";

export const DEFAULT_PROVIDERS_REGION = "IN" as const;
export const MAX_PROVIDERS_PER_CATEGORY = 50;

export const tmdbProvidersRegionSchema = tmdbRegionSchema;

export const tmdbProvidersQuerySchema = z
  .object({
    id: tmdbPositiveIntFromQuerySchema,
    type: mediaTypeSchema,
    region: tmdbProvidersRegionSchema
      .optional()
      .default(DEFAULT_PROVIDERS_REGION),
  })
  .strict();

export type TmdbProvidersQuery = z.infer<typeof tmdbProvidersQuerySchema>;

export const normalizedOttProviderSchema = z
  .object({
    providerId: tmdbPositiveIntIdSchema,
    providerName: z.string().max(200),
    logoPath: z.string().max(300).nullable(),
    displayPriority: z.number().finite(),
    categories: z.array(z.enum(["stream", "rent", "buy"])).max(3),
    supportedMediaTypes: z.array(mediaTypeSchema).max(2),
  })
  .strict();

export const tmdbProvidersApiResponseSchema = z
  .object({
    tmdbId: tmdbPositiveIntIdSchema,
    mediaType: mediaTypeSchema,
    region: supportedRegionSchema,
    link: z.string().max(1_000).nullable(),
    stream: z
      .array(normalizedOttProviderSchema)
      .max(MAX_PROVIDERS_PER_CATEGORY),
    rent: z
      .array(normalizedOttProviderSchema)
      .max(MAX_PROVIDERS_PER_CATEGORY),
    buy: z
      .array(normalizedOttProviderSchema)
      .max(MAX_PROVIDERS_PER_CATEGORY),
  })
  .strict();

export type TmdbProvidersApiResponse = z.infer<
  typeof tmdbProvidersApiResponseSchema
>;

/**
 * Extracts and strictly validates URL query parameters for `GET /api/tmdb/providers`.
 * Rejects missing, malformed, duplicate, and unexpected query parameters.
 */
export function parseTmdbProvidersQueryParams(url: URL): TmdbProvidersQuery {
  return parseStrictUrlQueryParams(url, tmdbProvidersQuerySchema);
}

/**
 * Projects normalized `RegionalWatchProviders` onto the bounded public API response contract.
 */
export function toPublicTmdbProvidersResponse(
  tmdbId: number,
  mediaType: MediaType,
  providers: RegionalWatchProviders,
): TmdbProvidersApiResponse {
  return tmdbProvidersApiResponseSchema.parse({
    tmdbId,
    mediaType,
    region: providers.region,
    link: providers.link,
    stream: providers.stream.slice(0, MAX_PROVIDERS_PER_CATEGORY),
    rent: providers.rent.slice(0, MAX_PROVIDERS_PER_CATEGORY),
    buy: providers.buy.slice(0, MAX_PROVIDERS_PER_CATEGORY),
  });
}
