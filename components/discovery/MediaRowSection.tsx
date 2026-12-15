"use client";

import type { ReactNode } from "react";
import {
  type DiscoveryCardItem,
  MediaCard,
} from "@/components/discovery/MediaCard";
import { RefreshIcon } from "@/components/ui/Icons";
import type { MediaType } from "@/types/media";

export interface MediaRowSectionProps {
  readonly id?: string;
  readonly title: string;
  readonly subtitle?: string;
  readonly badge?: ReactNode;
  readonly items: readonly DiscoveryCardItem[];
  readonly isLoading?: boolean;
  readonly error?: string | null;
  readonly emptyMessage?: string;
  readonly onRetry?: () => void;
  readonly isInWatchlist: (tmdbId: number, mediaType: MediaType) => boolean;
  readonly isSeen: (tmdbId: number, mediaType: MediaType) => boolean;
  readonly onToggleWatchlist: (item: DiscoveryCardItem) => void;
  readonly onDismiss?: (item: DiscoveryCardItem) => void;
  readonly onNavigate?: (item: DiscoveryCardItem) => void;
  readonly genreLookup?: ReadonlyMap<number, string>;
  readonly layout?: "row" | "grid";
}

export function MediaRowSection({
  id,
  title,
  subtitle,
  badge,
  items,
  isLoading = false,
  error = null,
  emptyMessage = "No titles available right now.",
  onRetry,
  isInWatchlist,
  isSeen,
  onToggleWatchlist,
  onDismiss,
  onNavigate,
  genreLookup,
  layout = "row",
}: MediaRowSectionProps) {
  return (
    <section
      id={id}
      aria-labelledby={id ? `${id}-heading` : undefined}
      className="space-y-4"
    >
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h2
              id={id ? `${id}-heading` : undefined}
              className="text-lg font-bold tracking-tight text-white sm:text-xl"
            >
              {title}
            </h2>
            {badge}
          </div>
          {subtitle && (
            <p className="mt-0.5 text-xs text-slate-400 sm:text-sm">
              {subtitle}
            </p>
          )}
        </div>
      </div>

      {isLoading ? (
        <div
          aria-label={`Loading ${title}`}
          className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6"
        >
          {Array.from({ length: 6 }, (_, idx) => (
            <div
              key={idx}
              className="overflow-hidden rounded-xl border border-slate-800/80 bg-[#0F1624]"
            >
              <div className="aspect-[2/3] w-full animate-pulse bg-slate-800/70" />
              <div className="space-y-2 p-3">
                <div className="h-4 w-3/4 animate-pulse rounded bg-slate-800" />
                <div className="h-3 w-1/2 animate-pulse rounded bg-slate-800/70" />
              </div>
            </div>
          ))}
        </div>
      ) : error ? (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-500/30 bg-red-950/20 px-4 py-3.5 text-sm text-red-200"
        >
          <span>{error}</span>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-red-400/40 bg-red-500/20 px-3 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-red-500/30 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
            >
              <RefreshIcon className="h-3.5 w-3.5" />
              Retry
            </button>
          )}
        </div>
      ) : items.length === 0 ? (
        <div className="rounded-xl border border-slate-800 bg-[#0F1624]/60 px-4 py-6 text-center text-sm text-slate-400">
          {emptyMessage}
        </div>
      ) : layout === "grid" ? (
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6">
          {items.map((item) => (
            <MediaCard
              key={`${item.mediaType}:${item.tmdbId}`}
              item={item}
              inWatchlist={isInWatchlist(item.tmdbId, item.mediaType)}
              isSeen={isSeen(item.tmdbId, item.mediaType)}
              onToggleWatchlist={onToggleWatchlist}
              onDismiss={onDismiss}
              onNavigate={onNavigate}
              genreLookup={genreLookup}
            />
          ))}
        </div>
      ) : (
        <div className="flex gap-4 overflow-x-auto pb-3 [scrollbar-color:theme(colors.slate.700)_transparent] [scrollbar-width:thin]">
          {items.map((item) => (
            <MediaCard
              key={`${item.mediaType}:${item.tmdbId}`}
              item={item}
              inWatchlist={isInWatchlist(item.tmdbId, item.mediaType)}
              isSeen={isSeen(item.tmdbId, item.mediaType)}
              onToggleWatchlist={onToggleWatchlist}
              onDismiss={onDismiss}
              onNavigate={onNavigate}
              genreLookup={genreLookup}
              className="w-[155px] shrink-0 sm:w-[175px] md:w-[190px]"
            />
          ))}
        </div>
      )}
    </section>
  );
}
