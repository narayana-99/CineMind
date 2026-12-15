import "server-only";

import type { Metadata } from "next";
import { cache } from "react";
import { getPublicEnv } from "@/lib/env";
import { getEnvStatus } from "@/lib/env.server";
import { getMovieDetails, getTvDetails } from "@/lib/tmdb/catalog";
import { TmdbNotFoundError } from "@/lib/tmdb/client";
import type {
  EnvStatus,
  MediaDetails,
  MediaType,
  SupportedRegion,
} from "@/types/media";

const TMDB_MAX_INT32_ID = 2_147_483_647;
const TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p";

export type ServerMediaDetailsResult =
  | {
      readonly status: "ok";
      readonly tmdbId: number;
      readonly mediaType: MediaType;
      readonly details: MediaDetails;
    }
  | {
      readonly status: "invalid_id";
      readonly mediaType: MediaType;
    }
  | {
      readonly status: "not_found";
      readonly tmdbId: number;
      readonly mediaType: MediaType;
    }
  | {
      readonly status: "unconfigured";
      readonly tmdbId: number;
      readonly mediaType: MediaType;
      readonly envStatus: EnvStatus;
    }
  | {
      readonly status: "error";
      readonly tmdbId: number;
      readonly mediaType: MediaType;
      readonly errorMessage: string;
    };

export function parsePositiveTmdbRouteId(rawId: string): number | null {
  const trimmed = rawId.trim();
  if (!/^\d+$/.test(trimmed)) {
    return null;
  }
  const parsed = Number(trimmed);
  if (
    !Number.isSafeInteger(parsed) ||
    parsed < 1 ||
    parsed > TMDB_MAX_INT32_ID
  ) {
    return null;
  }
  return parsed;
}

function truncateDescription(text: string, maxLen = 160): string {
  const trimmed = text.trim();
  if (trimmed.length === 0) {
    return "Explore synopsis, cast, trailers, and regional streaming availability on CineMind.";
  }
  if (trimmed.length <= maxLen) {
    return trimmed;
  }
  return `${trimmed.slice(0, maxLen - 1).trimEnd()}…`;
}

/**
 * Per-request deduplicated server loader shared between `generateMetadata` and
 * `/movie/[id]` / `/tv/[id]` page components so only one TMDB request runs.
 */
export const loadServerMediaDetails = cache(
  async (
    mediaType: MediaType,
    rawId: string,
    region: SupportedRegion = "IN",
  ): Promise<ServerMediaDetailsResult> => {
    const tmdbId = parsePositiveTmdbRouteId(rawId);
    if (tmdbId === null) {
      return {
        status: "invalid_id",
        mediaType,
      };
    }

    const envStatus = getEnvStatus();
    if (!envStatus.tmdbConfigured) {
      return {
        status: "unconfigured",
        tmdbId,
        mediaType,
        envStatus,
      };
    }

    try {
      const details =
        mediaType === "movie"
          ? await getMovieDetails(tmdbId, region)
          : await getTvDetails(tmdbId, region);

      return {
        status: "ok",
        tmdbId,
        mediaType,
        details,
      };
    } catch (error) {
      if (error instanceof TmdbNotFoundError) {
        return {
          status: "not_found",
          tmdbId,
          mediaType,
        };
      }

      return {
        status: "error",
        tmdbId,
        mediaType,
        errorMessage:
          error instanceof Error && error.message.trim().length > 0
            ? "Unable to load catalog details from TMDB right now. Please retry shortly."
            : "Unable to load catalog details right now.",
      };
    }
  },
);

export async function buildMediaDetailsMetadata(
  mediaType: MediaType,
  rawId: string,
): Promise<Metadata> {
  const result = await loadServerMediaDetails(mediaType, rawId);
  const publicEnv = getPublicEnv();
  const typeLabel = mediaType === "tv" ? "TV Series" : "Movie";

  if (result.status === "invalid_id" || result.status === "not_found") {
    return {
      title: "Title Not Found — CineMind",
      description:
        "The requested movie or TV series could not be found on CineMind.",
      robots: {
        index: false,
        follow: false,
      },
    };
  }

  if (result.status !== "ok") {
    return {
      title: `${typeLabel} Details — CineMind`,
      description: `Explore ${typeLabel.toLowerCase()} details, cast, trailers, and regional OTT availability on CineMind.`,
      alternates: {
        canonical: `${publicEnv.siteUrl}/${mediaType}/${result.tmdbId}`,
      },
    };
  }

  const { details } = result;
  const pageTitle = `${details.title}${details.releaseYear ? ` (${details.releaseYear})` : ""} — CineMind`;
  const description = truncateDescription(details.overview);
  const canonicalUrl = `${publicEnv.siteUrl}/${mediaType}/${details.tmdbId}`;
  const ogImagePath = details.backdropPath ?? details.posterPath;
  const ogImageUrl = ogImagePath
    ? `${TMDB_IMAGE_BASE}/${details.backdropPath ? "w1280" : "w500"}${ogImagePath.startsWith("/") ? ogImagePath : `/${ogImagePath}`}`
    : null;

  return {
    title: pageTitle,
    description,
    alternates: {
      canonical: canonicalUrl,
    },
    openGraph: {
      title: pageTitle,
      description,
      url: canonicalUrl,
      type: mediaType === "movie" ? "video.movie" : "video.tv_show",
      ...(ogImageUrl
        ? {
            images: [
              {
                url: ogImageUrl,
                alt: `${details.title} artwork`,
              },
            ],
          }
        : {}),
    },
  };
}
