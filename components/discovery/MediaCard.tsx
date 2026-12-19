"use client";

import Link from "next/link";
import { MediaPosterImage } from "@/components/discovery/MediaPosterImage";
import {
  BookmarkFilledIcon,
  BookmarkIcon,
  CheckIcon,
  CloseIcon,
  StarIcon,
} from "@/components/ui/Icons";
import { isUnreleasedTitle } from "@/lib/tmdb/release-utils";
import type { MediaType } from "@/types/media";

export interface DiscoveryCardItem {
  readonly tmdbId: number;
  readonly mediaType: MediaType;
  readonly title: string;
  readonly posterPath: string | null;
  readonly releaseDate?: string | null;
  readonly releaseYear: number | null;
  readonly voteAverage: number | null;
  readonly originalLanguage?: string;
  readonly genreIds?: readonly number[];
  readonly overview?: string;
  readonly matchPercentage?: number;
  readonly explanationSummary?: string;
}

export interface MediaCardProps {
  readonly item: DiscoveryCardItem;
  readonly inWatchlist: boolean;
  readonly isSeen: boolean;
  readonly onToggleWatchlist: (item: DiscoveryCardItem) => void;
  readonly onDismiss?: (item: DiscoveryCardItem) => void;
  readonly onNavigate?: (item: DiscoveryCardItem) => void;
  readonly genreLookup?: ReadonlyMap<number, string>;
  readonly className?: string;
}

export function MediaCard({
  item,
  inWatchlist,
  isSeen,
  onToggleWatchlist,
  onDismiss,
  onNavigate,
  genreLookup,
  className = "",
}: MediaCardProps) {
  const mediaLabel = item.mediaType === "tv" ? "TV Series" : "Movie";
  const detailHref = `/${item.mediaType}/${item.tmdbId}`;
  const isComingSoon = isUnreleasedTitle(item.releaseDate);
  const hasRating = item.voteAverage !== null && item.voteAverage > 0;
  const ratingText = hasRating ? `${item.voteAverage!.toFixed(1)} / 10` : null;
  const languageLabel =
    item.originalLanguage && item.originalLanguage.trim().length > 0
      ? item.originalLanguage.trim().toUpperCase()
      : null;
  const genreNames = (item.genreIds ?? [])
    .map((id) => genreLookup?.get(id))
    .filter((name): name is string => Boolean(name))
    .slice(0, 2);

  return (
    <article
      className={`group relative flex flex-col overflow-hidden rounded-xl border border-slate-800/90 bg-[#0F1624] transition-all duration-200 hover:-translate-y-0.5 hover:border-slate-600/80 hover:shadow-xl hover:shadow-black/40 ${className}`}
    >
      <div className="relative aspect-[2/3] w-full overflow-hidden bg-slate-900">
        <Link
          href={detailHref}
          onClick={() => onNavigate?.(item)}
          aria-label={`View details for ${item.title} (${mediaLabel})`}
          className="relative block h-full w-full text-left focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-amber-400"
        >
          <MediaPosterImage
            path={item.posterPath}
            alt={`${item.title} poster`}
            title={item.title}
            mediaType={item.mediaType}
            className="transition-transform duration-300 group-hover:scale-105"
          />
          <div className="pointer-events-none absolute inset-x-0 bottom-0 h-24 bg-gradient-to-t from-[#0F1624] via-[#0F1624]/40 to-transparent" />
        </Link>

        {/* Top badges: media type + upcoming / ML match fit */}
        <div className="pointer-events-none absolute inset-x-2.5 top-2.5 flex items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1">
            <span className="rounded-md bg-[#070A12]/85 px-2 py-0.5 text-[11px] font-semibold tracking-wide text-slate-200 backdrop-blur-sm">
              {mediaLabel}
            </span>
            {isComingSoon && (
              <span className="rounded-md border border-sky-400/40 bg-sky-500/20 px-2 py-0.5 text-[10px] font-bold text-sky-200 backdrop-blur-sm">
                Coming soon
              </span>
            )}
          </div>
          {typeof item.matchPercentage === "number" &&
            item.matchPercentage >= 72 &&
            item.matchPercentage <= 99 && (
              <span className="rounded-md border border-amber-500/40 bg-amber-500/20 px-2 py-0.5 text-[11px] font-bold text-amber-300 backdrop-blur-sm">
                {item.matchPercentage}% Fit
              </span>
            )}
        </div>

        {/* Top-bottom action buttons */}
        <button
          type="button"
          aria-pressed={inWatchlist}
          aria-label={
            inWatchlist
              ? `Remove ${item.title} from watchlist`
              : `Add ${item.title} to watchlist`
          }
          onClick={() => onToggleWatchlist(item)}
          className={`absolute right-2.5 bottom-2.5 inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-full border transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 ${
            inWatchlist
              ? "border-[#E50914] bg-[#E50914] text-white hover:bg-red-700"
              : "border-slate-700 bg-[#070A12]/85 text-slate-200 backdrop-blur-sm hover:border-slate-500 hover:bg-slate-800"
          }`}
        >
          {inWatchlist ? (
            <BookmarkFilledIcon className="h-4 w-4" />
          ) : (
            <BookmarkIcon className="h-4 w-4" />
          )}
        </button>

        {isSeen && (
          <span
            title="Marked as seen"
            className="pointer-events-none absolute bottom-2.5 left-2.5 inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-950/85 px-2 py-0.5 text-[10px] font-semibold text-emerald-300"
          >
            <CheckIcon className="h-3 w-3" />
            Seen
          </span>
        )}
      </div>

      <div className="flex flex-1 flex-col justify-between gap-2 p-3">
        <div>
          <Link
            href={detailHref}
            onClick={() => onNavigate?.(item)}
            className="block text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
          >
            <h3 className="line-clamp-1 text-sm font-semibold text-white transition-colors group-hover:text-amber-300">
              {item.title}
            </h3>
          </Link>

          <div className="mt-1.5 flex flex-wrap items-center justify-between gap-1.5 text-xs text-slate-400">
            <div className="flex items-center gap-1.5">
              <span>{item.releaseYear ?? "TBD"}</span>
              {languageLabel && (
                <span className="rounded border border-slate-700 bg-[#070A12] px-1.5 py-0.5 text-[10px] font-semibold text-slate-300">
                  {languageLabel}
                </span>
              )}
            </div>
            {ratingText ? (
              <span className="inline-flex items-center gap-1 rounded border border-slate-800 bg-[#070A12] px-1.5 py-0.5 font-medium text-slate-200">
                <StarIcon className="h-3 w-3 text-amber-400" />
                {ratingText}
              </span>
            ) : !isComingSoon ? (
              <span className="text-[11px] text-slate-500">Not rated</span>
            ) : null}
          </div>

          {genreNames.length > 0 && (
            <p className="mt-1.5 line-clamp-1 text-[11px] text-slate-400">
              {genreNames.join(" • ")}
            </p>
          )}
        </div>

        {item.explanationSummary && (
          <p className="line-clamp-2 rounded-md border border-amber-500/20 bg-amber-500/5 px-2 py-1 text-[11px] leading-snug text-amber-200/90">
            {item.explanationSummary}
          </p>
        )}

        {onDismiss && (
          <button
            type="button"
            aria-label={`Dismiss ${item.title}`}
            onClick={() => onDismiss(item)}
            className="mt-1 inline-flex cursor-pointer items-center justify-center gap-1 rounded-lg border border-slate-800 bg-[#070A12] px-2 py-1 text-[11px] font-medium text-slate-400 transition-colors hover:border-slate-600 hover:text-slate-200 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
          >
            <CloseIcon className="h-3 w-3" />
            Not interested
          </button>
        )}
      </div>
    </article>
  );
}
