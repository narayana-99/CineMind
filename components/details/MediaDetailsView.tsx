"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { MediaDetailsSkeleton } from "@/components/details/MediaDetailsSkeleton";
import {
  type DiscoveryCardItem,
  MediaCard,
} from "@/components/discovery/MediaCard";
import {
  buildTmdbImageUrl,
  MediaPosterImage,
} from "@/components/discovery/MediaPosterImage";
import {
  BookmarkFilledIcon,
  BookmarkIcon,
  CheckIcon,
  FilmIcon,
  PlayIcon,
  RefreshIcon,
  StarIcon,
} from "@/components/ui/Icons";
import { useUserLibrary } from "@/hooks/use-user-library";
import type { TmdbDetailsApiResponse } from "@/lib/api/tmdb-details-contract";
import type { TmdbProvidersApiResponse } from "@/lib/api/tmdb-providers-contract";
import type {
  MediaDetails,
  MediaType,
  OttProvider,
  RegionalWatchProviders,
  SupportedRegion,
} from "@/types/media";

export type InitialDetailsPageState =
  | {
      readonly status: "ok";
      readonly details: MediaDetails;
    }
  | {
      readonly status: "unconfigured";
    }
  | {
      readonly status: "error";
      readonly errorMessage: string;
    };

export interface MediaDetailsViewProps {
  readonly mediaType: MediaType;
  readonly tmdbId: number;
  readonly initialState: InitialDetailsPageState;
  readonly initialRegion?: SupportedRegion;
}

const SUPPORTED_REGIONS: readonly SupportedRegion[] = [
  "IN",
  "US",
  "GB",
  "CA",
  "AU",
  "JP",
  "KR",
];

function isTrustedYouTubeEmbedUrl(url: string): boolean {
  return /^https:\/\/www\.youtube-nocookie\.com\/embed\/[a-zA-Z0-9_-]{6,20}(?:\?.*)?$/.test(
    url,
  );
}

function isSafeExternalHttpUrl(url: string | null): url is string {
  if (!url) {
    return false;
  }
  return url.startsWith("https://") || url.startsWith("http://");
}

function ProviderBadge({
  provider,
  categoryLabel,
}: {
  readonly provider: OttProvider;
  readonly categoryLabel: string;
}) {
  const logoSrc = buildTmdbImageUrl(provider.logoPath, "poster");
  return (
    <div className="inline-flex items-center gap-2 rounded-xl border border-slate-700/80 bg-[#070A12] px-3 py-2 text-xs text-slate-100">
      {logoSrc ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          src={logoSrc}
          alt={`${provider.providerName} logo`}
          width={24}
          height={24}
          className="h-6 w-6 rounded-md object-cover"
        />
      ) : (
        <span className="flex h-6 w-6 items-center justify-center rounded-md bg-slate-800 text-[10px] font-bold text-slate-300">
          {provider.providerName.slice(0, 2).toUpperCase()}
        </span>
      )}
      <div className="leading-tight">
        <p className="font-semibold text-white">{provider.providerName}</p>
        <p className="text-[10px] text-slate-400">{categoryLabel}</p>
      </div>
    </div>
  );
}

export function MediaDetailsView({
  mediaType,
  tmdbId,
  initialState,
  initialRegion = "IN",
}: MediaDetailsViewProps) {
  const {
    isAuthenticated,
    error: libraryError,
    seenHistory,
    addToWatchlist,
    removeFromWatchlist,
    markAsSeen,
    removeFromSeen,
    isInWatchlist,
    isSeen,
    clearError,
  } = useUserLibrary();

  const [details, setDetails] = useState<MediaDetails | null>(
    initialState.status === "ok" ? initialState.details : null,
  );
  const [detailsLoading, setDetailsLoading] = useState(false);
  const [detailsError, setDetailsError] = useState<string | null>(
    initialState.status === "error" ? initialState.errorMessage : null,
  );
  const [isUnconfigured, setIsUnconfigured] = useState(
    initialState.status === "unconfigured",
  );

  const [region, setRegion] = useState<SupportedRegion>(initialRegion);
  const [providers, setProviders] = useState<RegionalWatchProviders | null>(
    initialState.status === "ok" ? initialState.details.watchProviders : null,
  );
  const providerCacheRef = useRef<
    Partial<Record<SupportedRegion, RegionalWatchProviders>>
  >(
    initialState.status === "ok"
      ? {
          [initialState.details.watchProviders.region]:
            initialState.details.watchProviders,
        }
      : {},
  );
  const [providersLoading, setProvidersLoading] = useState(false);
  const [providersError, setProvidersError] = useState<string | null>(null);
  const [showTrailerPlayer, setShowTrailerPlayer] = useState(false);

  const retryLoadDetails = useCallback(async () => {
    setDetailsLoading(true);
    setDetailsError(null);
    try {
      const res = await fetch(
        `/api/tmdb/details?id=${tmdbId}&type=${mediaType}&region=${region}`,
        { method: "GET", cache: "no-store" },
      );
      const body = (await res.json()) as
        | TmdbDetailsApiResponse
        | { readonly error?: { readonly code?: string; readonly message?: string } };
      if (!res.ok) {
        if (
          "error" in body &&
          body.error?.code === "TMDB_NOT_CONFIGURED"
        ) {
          setIsUnconfigured(true);
          return;
        }
        throw new Error(
          "error" in body && body.error?.message
            ? body.error.message
            : `Failed to load details (HTTP ${res.status}).`,
        );
      }
      const loaded = body as TmdbDetailsApiResponse;
      setIsUnconfigured(false);
      setDetails(loaded);
      setProviders(loaded.watchProviders);
      setProvidersError(null);
    } catch (err) {
      setDetailsError(
        err instanceof Error ? err.message : "Failed to load title details.",
      );
    } finally {
      setDetailsLoading(false);
    }
  }, [mediaType, region, tmdbId]);

  const fetchProvidersForRegion = useCallback(
    async (targetRegion: SupportedRegion, signal?: AbortSignal) => {
      setProvidersLoading(true);
      setProvidersError(null);
      try {
        const res = await fetch(
          `/api/tmdb/providers?id=${tmdbId}&type=${mediaType}&region=${targetRegion}`,
          { method: "GET", cache: "no-store", signal },
        );
        const body = (await res.json()) as
          | TmdbProvidersApiResponse
          | { readonly error?: { readonly message?: string } };
        if (!res.ok) {
          throw new Error(
            "error" in body && body.error?.message
              ? body.error.message
              : `Failed to load watch providers (HTTP ${res.status}).`,
          );
        }
        const parsed = body as TmdbProvidersApiResponse;
        if (!signal?.aborted) {
          const normalizedProviders: RegionalWatchProviders = {
            region: parsed.region,
            link: parsed.link,
            stream: parsed.stream,
            rent: parsed.rent,
            buy: parsed.buy,
          };
          providerCacheRef.current[parsed.region] = normalizedProviders;
          setProviders(normalizedProviders);
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        if (!signal?.aborted) {
          setProvidersError(
            err instanceof Error
              ? err.message
              : "Unable to load regional providers right now.",
          );
        }
      } finally {
        if (!signal?.aborted) {
          setProvidersLoading(false);
        }
      }
    },
    [mediaType, tmdbId],
  );

  // Sync providers when region changes away from currently loaded provider region
  useEffect(() => {
    if (!details) {
      return;
    }
    if (providers && providers.region === region) {
      return;
    }
    const cachedForRegion = providerCacheRef.current[region];
    if (cachedForRegion) {
      setProvidersError(null);
      setProviders(cachedForRegion);
      return;
    }
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      void fetchProvidersForRegion(region, controller.signal);
    }, 0);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [details, fetchProvidersForRegion, providers, region]);

  const handleToggleWatchlist = useCallback(
    (item: {
      readonly tmdbId: number;
      readonly mediaType: MediaType;
      readonly title: string;
      readonly posterPath: string | null;
      readonly genreIds?: readonly number[];
    }) => {
      if (isInWatchlist(item.tmdbId, item.mediaType)) {
        void removeFromWatchlist(
          { tmdbId: item.tmdbId, mediaType: item.mediaType },
          isAuthenticated ? { telemetry: {} } : undefined,
        );
      } else {
        void addToWatchlist({
          tmdbId: item.tmdbId,
          mediaType: item.mediaType,
          title: item.title,
          posterPath: item.posterPath,
          genreIds: item.genreIds,
          ...(isAuthenticated ? { telemetry: {} } : {}),
        });
      }
    },
    [addToWatchlist, isAuthenticated, isInWatchlist, removeFromWatchlist],
  );

  const handleToggleSeen = useCallback(() => {
    if (!details) {
      return;
    }
    if (isSeen(details.tmdbId, details.mediaType)) {
      void removeFromSeen({
        tmdbId: details.tmdbId,
        mediaType: details.mediaType,
      });
    } else {
      void markAsSeen({
        tmdbId: details.tmdbId,
        mediaType: details.mediaType,
        title: details.title,
        posterPath: details.posterPath,
        genreIds: details.genreIds,
        overview: details.overview,
        originalLanguage: details.originalLanguage,
        voteAverage: details.voteAverage,
        ...(isAuthenticated ? { telemetry: {} } : {}),
      });
    }
  }, [details, isAuthenticated, isSeen, markAsSeen, removeFromSeen]);

  const currentFeedback = useMemo(() => {
    if (!details) {
      return null;
    }
    return (
      seenHistory.find(
        (entry) =>
          entry.tmdbId === details.tmdbId &&
          entry.mediaType === details.mediaType,
      )?.feedback ?? null
    );
  }, [details, seenHistory]);

  const handleSetFeedback = useCallback(
    (targetFeedback: "like" | "dislike") => {
      if (!details) {
        return;
      }
      const nextFeedback =
        currentFeedback === targetFeedback ? "neutral" : targetFeedback;
      void markAsSeen({
        tmdbId: details.tmdbId,
        mediaType: details.mediaType,
        title: details.title,
        posterPath: details.posterPath,
        genreIds: details.genreIds,
        overview: details.overview,
        originalLanguage: details.originalLanguage,
        voteAverage: details.voteAverage,
        feedback: nextFeedback,
        ...(isAuthenticated ? { telemetry: {} } : {}),
      });
    },
    [currentFeedback, details, isAuthenticated, markAsSeen],
  );

  const similarCards = useMemo<DiscoveryCardItem[]>(() => {
    if (!details) {
      return [];
    }
    const merged = [
      ...details.similarRecommendations,
      ...details.recommendations,
      ...details.similarTitles,
    ];
    const unique = new Map<string, DiscoveryCardItem>();
    for (const item of merged) {
      if (
        item.tmdbId === details.tmdbId &&
        item.mediaType === details.mediaType
      ) {
        continue;
      }
      const key = `${item.mediaType}:${item.tmdbId}`;
      if (!unique.has(key)) {
        unique.set(key, {
          tmdbId: item.tmdbId,
          mediaType: item.mediaType,
          title: item.title,
          posterPath: item.posterPath,
          releaseYear: item.releaseYear,
          voteAverage: item.voteAverage,
          genreIds: item.genreIds,
          overview: item.overview,
        });
      }
      if (unique.size >= 12) {
        break;
      }
    }
    return Array.from(unique.values());
  }, [details]);

  if (detailsLoading) {
    return <MediaDetailsSkeleton />;
  }

  if (isUnconfigured) {
    return (
      <main className="mx-auto w-full max-w-4xl space-y-6 px-4 py-12 sm:px-6">
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 text-sm font-semibold text-amber-300 hover:text-amber-200"
        >
          ← Back to Discovery
        </Link>
        <section
          aria-label="TMDB Configuration Unavailable"
          className="rounded-2xl border border-amber-500/30 bg-[#0F1624] p-8"
        >
          <h1 className="text-2xl font-bold text-white">
            TMDB Catalog Not Configured
          </h1>
          <p className="mt-2 text-sm text-slate-300">
            Configure{" "}
            <code className="text-amber-300">TMDB_READ_ACCESS_TOKEN</code> on
            the server to load details for{" "}
            {mediaType === "tv" ? "TV series" : "movie"} #{tmdbId}.
          </p>
          <div className="mt-5 flex flex-wrap gap-3">
            <button
              type="button"
              onClick={() => void retryLoadDetails()}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl bg-[#E50914] px-4 py-2 text-xs font-semibold text-white hover:bg-red-700"
            >
              <RefreshIcon className="h-3.5 w-3.5" />
              Retry
            </button>
            <Link
              href="/"
              className="rounded-xl border border-slate-700 bg-[#070A12] px-4 py-2 text-xs font-semibold text-slate-200 hover:border-slate-500"
            >
              Return Home
            </Link>
          </div>
        </section>
      </main>
    );
  }

  if (!details || detailsError) {
    return (
      <main className="mx-auto w-full max-w-4xl space-y-6 px-4 py-12 sm:px-6">
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 text-sm font-semibold text-amber-300 hover:text-amber-200"
        >
          ← Back to Discovery
        </Link>
        <section
          role="alert"
          className="rounded-2xl border border-red-500/30 bg-[#0F1624] p-8"
        >
          <h1 className="text-2xl font-bold text-white">
            Unable to Load {mediaType === "tv" ? "TV Series" : "Movie"} Details
          </h1>
          <p className="mt-2 text-sm text-red-200">
            {detailsError ?? "Upstream details request failed."}
          </p>
          <div className="mt-5 flex flex-wrap gap-3">
            <button
              type="button"
              onClick={() => void retryLoadDetails()}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl bg-[#E50914] px-4 py-2 text-xs font-semibold text-white hover:bg-red-700"
            >
              <RefreshIcon className="h-3.5 w-3.5" />
              Retry
            </button>
            <Link
              href="/"
              className="rounded-xl border border-slate-700 bg-[#070A12] px-4 py-2 text-xs font-semibold text-slate-200 hover:border-slate-500"
            >
              Return Home
            </Link>
          </div>
        </section>
      </main>
    );
  }

  const savedInWatchlist = isInWatchlist(details.tmdbId, details.mediaType);
  const markedAsSeen = isSeen(details.tmdbId, details.mediaType);
  const activeProviders = providers ?? details.watchProviders;
  const hasAnyProviders =
    activeProviders.stream.length > 0 ||
    activeProviders.rent.length > 0 ||
    activeProviders.buy.length > 0;
  const safeTrailerUrl =
    details.trailer && isTrustedYouTubeEmbedUrl(details.trailer.embedUrl)
      ? details.trailer.embedUrl
      : null;

  return (
    <main className="mx-auto w-full max-w-7xl space-y-10 px-4 py-6 sm:px-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-[#0F1624] px-3.5 py-1.5 text-xs font-semibold text-slate-200 transition-colors hover:border-slate-600 hover:text-white"
        >
          ← Back to Discovery
        </Link>
        <span className="text-xs font-medium text-slate-400">
          TMDB {details.mediaType === "tv" ? "TV" : "Movie"} ID: {details.tmdbId}
        </span>
      </div>

      {libraryError && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/30 bg-amber-950/30 px-4 py-3 text-xs text-amber-200"
        >
          <span>{libraryError}</span>
          <button
            type="button"
            onClick={clearError}
            className="cursor-pointer rounded border border-amber-400/40 px-2 py-1 font-semibold hover:bg-amber-500/20"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Hero Banner & Primary Details */}
      <section
        aria-label={`${details.title} Overview`}
        className="relative overflow-hidden rounded-2xl border border-slate-800 bg-[#0F1624] shadow-2xl"
      >
        <div className="absolute inset-0">
          <MediaPosterImage
            path={details.backdropPath ?? details.posterPath}
            alt={`${details.title} backdrop`}
            title={details.title}
            mediaType={details.mediaType}
            variant="backdrop"
            priority
            sizes="(max-width: 1280px) 100vw, 1248px"
            className="opacity-35"
          />
          <div className="absolute inset-0 bg-gradient-to-r from-[#070A12] via-[#070A12]/90 to-[#0F1624]/80" />
        </div>

        <div className="relative z-10 grid gap-6 p-6 sm:p-8 md:grid-cols-[220px_1fr] lg:grid-cols-[260px_1fr]">
          <div className="relative mx-auto aspect-[2/3] w-44 overflow-hidden rounded-xl border border-slate-700/80 bg-slate-900 shadow-xl md:w-full">
            <MediaPosterImage
              path={details.posterPath}
              alt={`${details.title} poster`}
              title={details.title}
              mediaType={details.mediaType}
              priority
              sizes="(max-width: 768px) 176px, 260px"
            />
          </div>

          <div className="flex flex-col justify-between gap-5">
            <div className="space-y-3">
              <div className="flex flex-wrap items-center gap-2 text-xs font-semibold">
                <span className="rounded-md bg-[#E50914] px-2.5 py-0.5 text-white">
                  {details.mediaType === "tv" ? "TV Series" : "Movie"}
                </span>
                {details.status && (
                  <span className="rounded-md border border-slate-700 bg-[#070A12]/80 px-2.5 py-0.5 text-slate-200">
                    {details.status}
                  </span>
                )}
                {details.releaseDate && (
                  <span className="text-slate-300">{details.releaseDate}</span>
                )}
                {details.runtimeMinutes !== null && (
                  <span className="text-slate-300">
                    {details.runtimeMinutes} min
                  </span>
                )}
                {details.numberOfSeasons !== null && (
                  <span className="text-slate-300">
                    {details.numberOfSeasons} Season
                    {details.numberOfSeasons === 1 ? "" : "s"}
                    {details.numberOfEpisodes !== null
                      ? ` • ${details.numberOfEpisodes} Episodes`
                      : ""}
                  </span>
                )}
                {details.originalLanguage && (
                  <span className="rounded bg-slate-800 px-2 py-0.5 uppercase text-slate-300">
                    {details.originalLanguage}
                  </span>
                )}
              </div>

              <div>
                <h1 className="text-3xl font-extrabold tracking-tight text-white sm:text-4xl">
                  {details.title}
                </h1>
                {details.originalTitle &&
                  details.originalTitle !== details.title && (
                    <p className="mt-1 text-sm text-slate-400">
                      Original title: {details.originalTitle}
                    </p>
                  )}
                {details.tagline && (
                  <p className="mt-1.5 text-sm italic text-amber-200/90">
                    &ldquo;{details.tagline}&rdquo;
                  </p>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-4 text-sm">
                <span className="inline-flex items-center gap-1.5 font-bold text-amber-300">
                  <StarIcon className="h-4 w-4" />
                  {details.voteAverage > 0
                    ? `${details.voteAverage.toFixed(1)} / 10`
                    : "Not rated"}
                </span>
                <span className="text-xs text-slate-400">
                  {details.voteCount.toLocaleString()} TMDB votes
                </span>
              </div>

              {details.genres.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {details.genres.map((genre) => (
                    <span
                      key={genre.id}
                      className="rounded-full border border-slate-700 bg-[#070A12]/80 px-3 py-1 text-xs text-slate-200"
                    >
                      {genre.name}
                    </span>
                  ))}
                </div>
              )}

              <p className="max-w-3xl text-sm leading-relaxed text-slate-200 sm:text-base">
                {details.overview || "No overview available for this title."}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                aria-pressed={savedInWatchlist}
                onClick={() =>
                  handleToggleWatchlist({
                    tmdbId: details.tmdbId,
                    mediaType: details.mediaType,
                    title: details.title,
                    posterPath: details.posterPath,
                    genreIds: details.genreIds,
                  })
                }
                className={`inline-flex cursor-pointer items-center gap-2 rounded-xl px-5 py-2.5 text-sm font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 ${
                  savedInWatchlist
                    ? "bg-[#E50914] text-white hover:bg-red-700"
                    : "border border-slate-600 bg-[#070A12]/90 text-white hover:border-slate-400"
                }`}
              >
                {savedInWatchlist ? (
                  <BookmarkFilledIcon className="h-4 w-4" />
                ) : (
                  <BookmarkIcon className="h-4 w-4" />
                )}
                {savedInWatchlist ? "In Watchlist" : "Add to Watchlist"}
              </button>

              <button
                type="button"
                aria-pressed={markedAsSeen}
                onClick={handleToggleSeen}
                className={`inline-flex cursor-pointer items-center gap-2 rounded-xl border px-5 py-2.5 text-sm font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 ${
                  markedAsSeen
                    ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300 hover:bg-emerald-500/25"
                    : "border-slate-600 bg-[#070A12]/90 text-slate-100 hover:border-slate-400"
                }`}
              >
                <CheckIcon className="h-4 w-4" />
                {markedAsSeen ? "Seen (Click to Remove)" : "Mark as Seen"}
              </button>

              <button
                type="button"
                aria-pressed={currentFeedback === "like"}
                onClick={() => handleSetFeedback("like")}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-xl border px-4 py-2.5 text-sm font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 ${
                  currentFeedback === "like"
                    ? "border-amber-400/60 bg-amber-500/20 text-amber-200 hover:bg-amber-500/30"
                    : "border-slate-600 bg-[#070A12]/90 text-slate-100 hover:border-slate-400"
                }`}
              >
                Like
              </button>

              <button
                type="button"
                aria-pressed={currentFeedback === "dislike"}
                onClick={() => handleSetFeedback("dislike")}
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-xl border px-4 py-2.5 text-sm font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 ${
                  currentFeedback === "dislike"
                    ? "border-red-500/60 bg-red-500/20 text-red-200 hover:bg-red-500/30"
                    : "border-slate-600 bg-[#070A12]/90 text-slate-100 hover:border-slate-400"
                }`}
              >
                Dislike
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* Credits + Trailer */}
      <div className="grid gap-6 lg:grid-cols-3">
        {/* Cast & Directors/Creators */}
        <section
          aria-labelledby="cast-credits-heading"
          className="space-y-4 rounded-2xl border border-slate-800 bg-[#0F1624] p-6 lg:col-span-2"
        >
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2
              id="cast-credits-heading"
              className="text-lg font-bold text-white"
            >
              Cast &amp; Credits
            </h2>
            {details.directorsAndCreators.length > 0 && (
              <p className="text-xs text-slate-300">
                <span className="font-semibold text-amber-300">
                  {details.mediaType === "tv" ? "Creators: " : "Director: "}
                </span>
                {details.directorsAndCreators.join(", ")}
              </p>
            )}
          </div>

          {details.cast.length === 0 ? (
            <p className="rounded-xl border border-slate-800 bg-[#070A12] px-4 py-5 text-sm text-slate-400">
              No cast information is available for this title.
            </p>
          ) : (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4">
              {details.cast.slice(0, 12).map((member) => (
                <article
                  key={`${member.id}:${member.order}`}
                  className="overflow-hidden rounded-xl border border-slate-800 bg-[#070A12]"
                >
                  <div className="relative aspect-[3/4] w-full bg-slate-900">
                    <MediaPosterImage
                      path={member.profilePath}
                      alt={`${member.name} portrait`}
                      title={member.name}
                      mediaType="person"
                      sizes="(max-width: 640px) 45vw, 180px"
                    />
                  </div>
                  <div className="p-2.5">
                    <p className="line-clamp-1 text-xs font-semibold text-white">
                      {member.name}
                    </p>
                    <p className="mt-0.5 line-clamp-1 text-[11px] text-slate-400">
                      {member.character || "Role unavailable"}
                    </p>
                  </div>
                </article>
              ))}
            </div>
          )}
        </section>

        {/* Official Trailer */}
        <section
          aria-labelledby="trailer-heading"
          className="space-y-4 rounded-2xl border border-slate-800 bg-[#0F1624] p-6"
        >
          <h2 id="trailer-heading" className="text-lg font-bold text-white">
            Official Trailer
          </h2>

          {details.trailer && safeTrailerUrl ? (
            <div className="space-y-3">
              <p className="text-xs text-slate-300">
                {details.trailer.name}{" "}
                <span className="text-slate-500">
                  ({details.trailer.official ? "Official" : "Video"} •{" "}
                  {details.trailer.videoType})
                </span>
              </p>

              {showTrailerPlayer ? (
                <div className="relative aspect-video w-full overflow-hidden rounded-xl border border-slate-700 bg-black">
                  <iframe
                    src={safeTrailerUrl}
                    title={`${details.title} — ${details.trailer.name}`}
                    allow="encrypted-media; picture-in-picture"
                    allowFullScreen
                    className="h-full w-full border-0"
                  />
                </div>
              ) : (
                <button
                  type="button"
                  onClick={() => setShowTrailerPlayer(true)}
                  className="flex w-full cursor-pointer items-center justify-center gap-2 rounded-xl border border-amber-500/40 bg-amber-500/15 px-4 py-3 text-sm font-semibold text-amber-300 transition-colors hover:bg-amber-500/25 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
                >
                  <PlayIcon className="h-4 w-4" />
                  Play Trailer
                </button>
              )}

              <a
                href={`https://www.youtube.com/watch?v=${details.trailer.key}`}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-300 underline-offset-2 hover:text-white hover:underline"
              >
                Open on YouTube
              </a>
            </div>
          ) : (
            <div className="flex flex-col items-center justify-center rounded-xl border border-slate-800 bg-[#070A12] px-4 py-8 text-center text-xs text-slate-400">
              <FilmIcon className="mb-2 h-7 w-7 text-slate-600" />
              <p>No official trailer is currently available for this title.</p>
            </div>
          )}
        </section>
      </div>

      {/* Regional OTT Availability (GET /api/tmdb/providers) */}
      <section
        aria-labelledby="ott-providers-heading"
        className="space-y-4 rounded-2xl border border-slate-800 bg-[#0F1624] p-6"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2
              id="ott-providers-heading"
              className="text-lg font-bold text-white"
            >
              Where to Watch
            </h2>
            <p className="text-xs text-slate-400">
              Regional streaming, rent, and buy availability via TMDB &amp;
              JustWatch.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <label
              htmlFor="details-region-select"
              className="text-xs font-semibold text-slate-300"
            >
              Region
            </label>
            <select
              id="details-region-select"
              aria-label="Select watch provider region"
              value={region}
              onChange={(e) => setRegion(e.target.value as SupportedRegion)}
              className="rounded-lg border border-slate-700 bg-[#070A12] px-3 py-1.5 text-xs font-semibold text-white focus:border-amber-400 focus:outline-none"
            >
              {SUPPORTED_REGIONS.map((code) => (
                <option key={code} value={code}>
                  {code}
                </option>
              ))}
            </select>
          </div>
        </div>

        {providersLoading ? (
          <div
            aria-label="Loading regional watch providers"
            className="flex flex-wrap gap-3"
          >
            {Array.from({ length: 4 }, (_, idx) => (
              <div
                key={idx}
                className="h-12 w-36 animate-pulse rounded-xl bg-slate-800/70"
              />
            ))}
          </div>
        ) : providersError ? (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-500/30 bg-red-950/25 px-4 py-3 text-xs text-red-200"
          >
            <span>{providersError}</span>
            <button
              type="button"
              onClick={() => void fetchProvidersForRegion(region)}
              className="cursor-pointer rounded border border-red-400/40 px-2.5 py-1 font-semibold hover:bg-red-500/20"
            >
              Retry Providers
            </button>
          </div>
        ) : !hasAnyProviders ? (
          <p className="rounded-xl border border-slate-800 bg-[#070A12] px-4 py-5 text-sm text-slate-400">
            No streaming, rent, or purchase providers listed in{" "}
            {activeProviders.region} for this title.
          </p>
        ) : (
          <div className="space-y-4">
            {activeProviders.stream.length > 0 && (
              <div className="space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-amber-300">
                  Stream ({activeProviders.region})
                </h3>
                <div className="flex flex-wrap gap-2.5">
                  {activeProviders.stream.map((provider) => (
                    <ProviderBadge
                      key={`stream:${provider.providerId}`}
                      provider={provider}
                      categoryLabel="Stream"
                    />
                  ))}
                </div>
              </div>
            )}

            {activeProviders.rent.length > 0 && (
              <div className="space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Rent ({activeProviders.region})
                </h3>
                <div className="flex flex-wrap gap-2.5">
                  {activeProviders.rent.map((provider) => (
                    <ProviderBadge
                      key={`rent:${provider.providerId}`}
                      provider={provider}
                      categoryLabel="Rent"
                    />
                  ))}
                </div>
              </div>
            )}

            {activeProviders.buy.length > 0 && (
              <div className="space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Buy ({activeProviders.region})
                </h3>
                <div className="flex flex-wrap gap-2.5">
                  {activeProviders.buy.map((provider) => (
                    <ProviderBadge
                      key={`buy:${provider.providerId}`}
                      provider={provider}
                      categoryLabel="Buy"
                    />
                  ))}
                </div>
              </div>
            )}

            {isSafeExternalHttpUrl(activeProviders.link) && (
              <p className="text-xs">
                <a
                  href={activeProviders.link}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="font-semibold text-amber-300 underline-offset-2 hover:text-amber-200 hover:underline"
                >
                  View availability details on TMDB / JustWatch
                </a>
              </p>
            )}
          </div>
        )}
      </section>

      {/* Similar Titles & TMDB Recommendations */}
      <section
        aria-labelledby="similar-titles-heading"
        className="space-y-4"
      >
        <div>
          <h2
            id="similar-titles-heading"
            className="text-lg font-bold text-white sm:text-xl"
          >
            Similar &amp; Recommended {details.mediaType === "tv" ? "Series" : "Movies"}
          </h2>
          <p className="text-xs text-slate-400">
            Related TMDB titles matching this {details.mediaType === "tv" ? "series" : "film"}.
          </p>
        </div>

        {similarCards.length === 0 ? (
          <p className="rounded-xl border border-slate-800 bg-[#0F1624]/60 px-4 py-6 text-center text-sm text-slate-400">
            No similar titles available for this selection yet.
          </p>
        ) : (
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
            {similarCards.map((item) => (
              <MediaCard
                key={`${item.mediaType}:${item.tmdbId}`}
                item={item}
                inWatchlist={isInWatchlist(item.tmdbId, item.mediaType)}
                isSeen={isSeen(item.tmdbId, item.mediaType)}
                onToggleWatchlist={handleToggleWatchlist}
              />
            ))}
          </div>
        )}
      </section>
    </main>
  );
}
