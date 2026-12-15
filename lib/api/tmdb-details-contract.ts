import { z } from "zod";
import {
  mediaTypeSchema,
  supportedRegionSchema,
} from "@/lib/api/recommendations-contract";
import {
  parseStrictUrlQueryParams,
  tmdbLanguageSchema,
  tmdbPositiveIntFromQuerySchema,
  tmdbPositiveIntIdSchema,
  tmdbRegionSchema,
} from "@/lib/api/tmdb-query-utils";
import type { MediaDetails } from "@/types/media";

export const DEFAULT_DETAILS_REGION = "IN" as const;
export const MAX_DETAILS_CAST = 12;
export const MAX_DETAILS_CREATORS = 20;
export const MAX_DETAILS_GENRES = 25;
export const MAX_DETAILS_RELATED = 20;
export const MAX_DETAILS_COMBINED_RELATED = 40;
export const MAX_DETAILS_PROVIDERS_PER_CATEGORY = 50;

export const tmdbDetailsLanguageSchema = tmdbLanguageSchema;
export const tmdbDetailsRegionSchema = tmdbRegionSchema;

export const tmdbDetailsQuerySchema = z
  .object({
    id: tmdbPositiveIntFromQuerySchema,
    type: mediaTypeSchema,
    language: tmdbDetailsLanguageSchema.optional(),
    region: tmdbDetailsRegionSchema.optional().default(DEFAULT_DETAILS_REGION),
  })
  .strict();

export type TmdbDetailsQuery = z.infer<typeof tmdbDetailsQuerySchema>;

const mediaItemSummarySchema = z
  .object({
    tmdbId: tmdbPositiveIntIdSchema,
    mediaType: mediaTypeSchema,
    title: z.string().max(500),
    originalTitle: z.string().max(500),
    overview: z.string().max(10_000),
    posterPath: z.string().max(300).nullable(),
    backdropPath: z.string().max(300).nullable(),
    releaseDate: z.string().max(32).nullable(),
    releaseYear: z.number().int().min(1800).max(2100).nullable(),
    genreIds: z.array(tmdbPositiveIntIdSchema).max(MAX_DETAILS_GENRES),
    originalLanguage: z.string().max(32),
    voteAverage: z.number().finite().min(0).max(10),
    voteCount: z.number().int().min(0),
    popularity: z.number().finite().min(0),
  })
  .strict();

const ottProviderSchema = z
  .object({
    providerId: tmdbPositiveIntIdSchema,
    providerName: z.string().max(200),
    logoPath: z.string().max(300).nullable(),
    displayPriority: z.number().finite(),
    categories: z.array(z.enum(["stream", "rent", "buy"])).max(3),
    supportedMediaTypes: z.array(mediaTypeSchema).max(2),
  })
  .strict();

const regionalWatchProvidersSchema = z
  .object({
    region: supportedRegionSchema,
    link: z.string().max(1_000).nullable(),
    stream: z
      .array(ottProviderSchema)
      .max(MAX_DETAILS_PROVIDERS_PER_CATEGORY),
    rent: z.array(ottProviderSchema).max(MAX_DETAILS_PROVIDERS_PER_CATEGORY),
    buy: z.array(ottProviderSchema).max(MAX_DETAILS_PROVIDERS_PER_CATEGORY),
  })
  .strict();

const trailerInfoSchema = z
  .object({
    key: z.string().min(1).max(64),
    name: z.string().max(500),
    embedUrl: z.string().min(1).max(500),
    official: z.boolean(),
    videoType: z.string().max(64),
  })
  .strict();

const castMemberSchema = z
  .object({
    id: tmdbPositiveIntIdSchema,
    name: z.string().max(200),
    character: z.string().max(300),
    profilePath: z.string().max(300).nullable(),
    order: z.number().finite().min(0),
  })
  .strict();

export const tmdbDetailsApiResponseSchema = mediaItemSummarySchema
  .extend({
    tagline: z.string().max(1_000).nullable(),
    runtimeMinutes: z.number().finite().min(0).nullable(),
    numberOfSeasons: z.number().int().min(0).nullable(),
    numberOfEpisodes: z.number().int().min(0).nullable(),
    status: z.string().max(100).nullable(),
    genres: z
      .array(
        z
          .object({
            id: tmdbPositiveIntIdSchema,
            name: z.string().max(100),
          })
          .strict(),
      )
      .max(MAX_DETAILS_GENRES),
    trailer: trailerInfoSchema.nullable(),
    watchProviders: regionalWatchProvidersSchema,
    cast: z.array(castMemberSchema).max(MAX_DETAILS_CAST),
    directorsAndCreators: z
      .array(z.string().max(200))
      .max(MAX_DETAILS_CREATORS),
    similarTitles: z.array(mediaItemSummarySchema).max(MAX_DETAILS_RELATED),
    recommendations: z.array(mediaItemSummarySchema).max(MAX_DETAILS_RELATED),
    similarRecommendations: z
      .array(mediaItemSummarySchema)
      .max(MAX_DETAILS_COMBINED_RELATED),
  })
  .strict();

export type TmdbDetailsApiResponse = z.infer<
  typeof tmdbDetailsApiResponseSchema
>;

/**
 * Extracts and strictly validates URL query parameters for `GET /api/tmdb/details`.
 * Rejects duplicate parameters, unexpected parameters, and invalid values.
 */
export function parseTmdbDetailsQueryParams(url: URL): TmdbDetailsQuery {
  return parseStrictUrlQueryParams(url, tmdbDetailsQuerySchema);
}

/**
 * Bounds normalized `MediaDetails` arrays to safe payload limits without
 * fabricating missing metadata, then validates the strict public response shape.
 */
export function toPublicTmdbDetailsResponse(
  details: MediaDetails,
): TmdbDetailsApiResponse {
  return tmdbDetailsApiResponseSchema.parse({
    ...details,
    genreIds: details.genreIds.slice(0, MAX_DETAILS_GENRES),
    genres: details.genres.slice(0, MAX_DETAILS_GENRES),
    cast: details.cast.slice(0, MAX_DETAILS_CAST),
    directorsAndCreators: details.directorsAndCreators.slice(
      0,
      MAX_DETAILS_CREATORS,
    ),
    watchProviders: {
      region: details.watchProviders.region,
      link: details.watchProviders.link,
      stream: details.watchProviders.stream.slice(
        0,
        MAX_DETAILS_PROVIDERS_PER_CATEGORY,
      ),
      rent: details.watchProviders.rent.slice(
        0,
        MAX_DETAILS_PROVIDERS_PER_CATEGORY,
      ),
      buy: details.watchProviders.buy.slice(
        0,
        MAX_DETAILS_PROVIDERS_PER_CATEGORY,
      ),
    },
    similarTitles: details.similarTitles
      .slice(0, MAX_DETAILS_RELATED)
      .map((item) => ({
        ...item,
        genreIds: item.genreIds.slice(0, MAX_DETAILS_GENRES),
      })),
    recommendations: details.recommendations
      .slice(0, MAX_DETAILS_RELATED)
      .map((item) => ({
        ...item,
        genreIds: item.genreIds.slice(0, MAX_DETAILS_GENRES),
      })),
    similarRecommendations: details.similarRecommendations
      .slice(0, MAX_DETAILS_COMBINED_RELATED)
      .map((item) => ({
        ...item,
        genreIds: item.genreIds.slice(0, MAX_DETAILS_GENRES),
      })),
  });
}
