"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useAuth } from "@/components/auth/AuthProvider";
import {
  type DiscoveryCardItem,
  MediaCard,
} from "@/components/discovery/MediaCard";
import { MyLibrarySkeleton } from "@/components/library/MyLibrarySkeleton";
import { OnboardingModal } from "@/components/onboarding/OnboardingModal";
import {
  BookmarkFilledIcon,
  CheckIcon,
  RefreshIcon,
  SearchIcon,
  SlidersIcon,
} from "@/components/ui/Icons";
import {
  type UpdatePreferencesInput,
  useUserLibrary,
} from "@/hooks/use-user-library";
import type {
  DiscoveryMediaFilter,
  FeedbackType,
  SeenMediaEntry,
  WatchlistEntry,
} from "@/types/media";

export interface MyLibraryClientProps {
  readonly initialGenreLookup?: readonly (readonly [number, string])[];
}

type LibraryViewTab = "all" | "watchlist" | "seen";
type WatchlistSortOption = "recent" | "oldest" | "title_asc" | "title_desc";
type SeenSortOption = "recent" | "oldest" | "title_asc" | "rating_desc";

const FEEDBACK_OPTIONS: readonly {
  readonly value: FeedbackType;
  readonly label: string;
}[] = [
  { value: "like", label: "Liked" },
  { value: "neutral", label: "Neutral" },
  { value: "dislike", label: "Disliked" },
];

const MEDIA_TYPE_OPTIONS: readonly {
  readonly value: DiscoveryMediaFilter;
  readonly label: string;
}[] = [
  { value: "all", label: "All" },
  { value: "movie", label: "Movies" },
  { value: "tv", label: "TV Series" },
];

function useDebouncedValue(value: string, delayMs = 150): string {
  const [debounced, setDebounced] = useState(value);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebounced(value);
    }, delayMs);
    return () => window.clearTimeout(timer);
  }, [delayMs, value]);

  return debounced;
}

function parseIsoMillis(isoDate: string): number {
  const parsed = Date.parse(isoDate);
  return Number.isFinite(parsed) ? parsed : 0;
}

function formatStoredDate(isoDate: string): string | null {
  const ms = parseIsoMillis(isoDate);
  if (ms <= 0) {
    return null;
  }
  try {
    return new Date(ms).toLocaleDateString("en-US", {
      year: "numeric",
      month: "short",
      day: "numeric",
    });
  } catch {
    return null;
  }
}

function matchesTitleAndType(
  entry: { readonly title: string; readonly mediaType: "movie" | "tv" },
  normalizedQuery: string,
  mediaFilter: DiscoveryMediaFilter,
): boolean {
  if (mediaFilter !== "all" && entry.mediaType !== mediaFilter) {
    return false;
  }
  if (
    normalizedQuery.length > 0 &&
    !entry.title.toLowerCase().includes(normalizedQuery)
  ) {
    return false;
  }
  return true;
}

function sortWatchlistEntries(
  items: readonly WatchlistEntry[],
  sortBy: WatchlistSortOption,
): WatchlistEntry[] {
  return [...items].sort((a, b) => {
    if (sortBy === "title_asc") {
      return a.title.localeCompare(b.title);
    }
    if (sortBy === "title_desc") {
      return b.title.localeCompare(a.title);
    }
    if (sortBy === "oldest") {
      return parseIsoMillis(a.addedAt) - parseIsoMillis(b.addedAt);
    }
    return parseIsoMillis(b.addedAt) - parseIsoMillis(a.addedAt);
  });
}

function sortSeenEntries(
  items: readonly SeenMediaEntry[],
  sortBy: SeenSortOption,
): SeenMediaEntry[] {
  return [...items].sort((a, b) => {
    if (sortBy === "title_asc") {
      return a.title.localeCompare(b.title);
    }
    if (sortBy === "rating_desc") {
      return (
        b.voteAverage - a.voteAverage ||
        parseIsoMillis(b.watchedAt) - parseIsoMillis(a.watchedAt)
      );
    }
    if (sortBy === "oldest") {
      return parseIsoMillis(a.watchedAt) - parseIsoMillis(b.watchedAt);
    }
    return parseIsoMillis(b.watchedAt) - parseIsoMillis(a.watchedAt);
  });
}

function feedbackBadgeStyle(feedback: FeedbackType): string {
  if (feedback === "like") {
    return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
  }
  if (feedback === "dislike") {
    return "border-red-500/40 bg-red-500/15 text-red-300";
  }
  return "border-slate-700 bg-slate-800/80 text-slate-300";
}

function formatFeedbackLabel(feedback: FeedbackType): string {
  if (feedback === "like") return "Liked";
  if (feedback === "dislike") return "Disliked";
  return "Neutral";
}

export function MyLibraryClient({
  initialGenreLookup = [],
}: MyLibraryClientProps) {
  const { user } = useAuth();
  const {
    watchlist,
    seenHistory,
    preferences,
    isLoading,
    isSyncing,
    syncStatus,
    error,
    isAuthenticated,
    storageAvailable,
    addToWatchlist,
    removeFromWatchlist,
    markAsSeen,
    removeFromSeen,
    updatePreferences,
    isInWatchlist,
    isSeen,
    syncGuestData,
    refreshLibrary,
    clearError,
  } = useUserLibrary();

  const [activeTab, setActiveTab] = useState<LibraryViewTab>("all");
  const [preferencesModalOpen, setPreferencesModalOpen] = useState(false);
  const [preferencesNotice, setPreferencesNotice] = useState<string | null>(
    null,
  );

  // Independent Watchlist controls
  const [watchlistQuery, setWatchlistQuery] = useState("");
  const [watchlistMediaFilter, setWatchlistMediaFilter] =
    useState<DiscoveryMediaFilter>("all");
  const [watchlistSort, setWatchlistSort] =
    useState<WatchlistSortOption>("recent");
  const debouncedWatchlistQuery = useDebouncedValue(watchlistQuery, 150)
    .trim()
    .toLowerCase();

  // Independent Seen History controls
  const [seenQuery, setSeenQuery] = useState("");
  const [seenMediaFilter, setSeenMediaFilter] =
    useState<DiscoveryMediaFilter>("all");
  const [seenSort, setSeenSort] = useState<SeenSortOption>("recent");
  const debouncedSeenQuery = useDebouncedValue(seenQuery, 150)
    .trim()
    .toLowerCase();

  const genreLookup = useMemo(
    () => new Map<number, string>(initialGenreLookup),
    [initialGenreLookup],
  );

  const tasteSummary = useMemo(() => {
    let likedCount = 0;
    let dislikedCount = 0;
    let movieCount = 0;
    let tvCount = 0;
    const genreCounts = new Map<string, number>();

    for (const entry of seenHistory) {
      if (entry.feedback === "like") likedCount += 1;
      if (entry.feedback === "dislike") dislikedCount += 1;
      if (entry.mediaType === "movie") movieCount += 1;
      else tvCount += 1;

      const weight = entry.feedback === "like" ? 2 : 1;
      for (const gid of entry.genreIds) {
        const label = genreLookup.get(gid);
        if (label) {
          genreCounts.set(label, (genreCounts.get(label) ?? 0) + weight);
        }
      }
    }

    for (const entry of watchlist) {
      if (entry.mediaType === "movie") movieCount += 1;
      else tvCount += 1;
      for (const gid of entry.genreIds) {
        const label = genreLookup.get(gid);
        if (label) {
          genreCounts.set(label, (genreCounts.get(label) ?? 0) + 1);
        }
      }
    }

    const topGenres = Array.from(genreCounts.entries())
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .slice(0, 4)
      .map(([name]) => name);

    return {
      likedCount,
      dislikedCount,
      movieCount,
      tvCount,
      topGenres,
    };
  }, [genreLookup, seenHistory, watchlist]);

  const handleSavePreferences = useCallback(
    async (next: UpdatePreferencesInput) => {
      const result = await updatePreferences({
        ...next,
        onboardingCompleted: true,
      });
      if (result.ok) {
        setPreferencesNotice(
          isAuthenticated
            ? "Taste preferences saved to your CineMind profile."
            : "Taste preferences saved locally for guest recommendations.",
        );
      }
      return result;
    },
    [isAuthenticated, updatePreferences],
  );

  const filteredWatchlist = useMemo(() => {
    const filtered = watchlist.filter((entry) =>
      matchesTitleAndType(entry, debouncedWatchlistQuery, watchlistMediaFilter),
    );
    return sortWatchlistEntries(filtered, watchlistSort);
  }, [debouncedWatchlistQuery, watchlist, watchlistMediaFilter, watchlistSort]);

  const filteredSeenHistory = useMemo(() => {
    const filtered = seenHistory.filter((entry) =>
      matchesTitleAndType(entry, debouncedSeenQuery, seenMediaFilter),
    );
    return sortSeenEntries(filtered, seenSort);
  }, [debouncedSeenQuery, seenHistory, seenMediaFilter, seenSort]);

  const handleToggleWatchlist = useCallback(
    (item: DiscoveryCardItem) => {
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

  const handleMarkWatchlistItemSeen = useCallback(
    (entry: WatchlistEntry) => {
      void markAsSeen({
        tmdbId: entry.tmdbId,
        mediaType: entry.mediaType,
        title: entry.title,
        posterPath: entry.posterPath,
        genreIds: entry.genreIds,
        // Keep consumption-only neutral default; never promote mark_seen to like
        feedback: "neutral",
        ...(isAuthenticated ? { telemetry: {} } : {}),
      });
    },
    [isAuthenticated, markAsSeen],
  );

  const handleUpdateSeenFeedback = useCallback(
    (entry: SeenMediaEntry, feedback: FeedbackType) => {
      if (entry.feedback === feedback) {
        return;
      }
      void markAsSeen({
        tmdbId: entry.tmdbId,
        mediaType: entry.mediaType,
        title: entry.title,
        posterPath: entry.posterPath,
        genreIds: entry.genreIds,
        overview: entry.overview,
        originalLanguage: entry.originalLanguage,
        voteAverage: entry.voteAverage,
        feedback,
        watchedAt: entry.watchedAt,
        ...(isAuthenticated ? { telemetry: {} } : {}),
      });
    },
    [isAuthenticated, markAsSeen],
  );

  if (isLoading) {
    return <MyLibrarySkeleton />;
  }

  const showWatchlist = activeTab === "all" || activeTab === "watchlist";
  const showSeen = activeTab === "all" || activeTab === "seen";

  return (
    <main className="mx-auto w-full max-w-7xl space-y-8 px-4 py-6 sm:px-6">
      {/* Header & Navigation */}
      <section className="space-y-4 rounded-2xl border border-slate-800/90 bg-[#0F1624] p-6 shadow-xl">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <Link
            href="/"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#070A12] px-3.5 py-1.5 text-xs font-semibold text-slate-200 transition-colors hover:border-slate-500 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
          >
            ← Back to Discovery
          </Link>

          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded-full border border-slate-700 bg-[#070A12] px-3 py-1 text-xs font-medium text-slate-200">
              {isAuthenticated
                ? `Cloud Library (${syncStatus})`
                : "Guest Library (Local Storage)"}
            </span>
            {isAuthenticated && (
              <button
                type="button"
                disabled={isSyncing}
                onClick={() => void refreshLibrary()}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 bg-[#070A12] px-3 py-1 text-xs font-semibold text-slate-200 transition-colors hover:border-slate-500 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <RefreshIcon className="h-3.5 w-3.5" />
                Refresh
              </button>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="text-2xl font-extrabold tracking-tight text-white sm:text-3xl">
              My Library
            </h1>
            <p className="mt-1 text-sm text-slate-300">
              {isAuthenticated
                ? "Manage your saved watchlist and watched titles synchronized with your CineMind account."
                : "Manage your locally saved watchlist and watched titles. Sign in anytime to sync them across devices."}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs font-semibold">
            {isAuthenticated && user?.email && (
              <span className="max-w-[220px] truncate rounded-xl border border-slate-700 bg-[#070A12] px-3 py-1.5 text-slate-300">
                {user.email}
              </span>
            )}
            <span className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-[#070A12] px-3 py-1.5 text-slate-100">
              <BookmarkFilledIcon className="h-3.5 w-3.5 text-[#E50914]" />
              Watchlist: {watchlist.length}
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-[#070A12] px-3 py-1.5 text-slate-100">
              <CheckIcon className="h-3.5 w-3.5 text-emerald-400" />
              Seen History: {seenHistory.length}
            </span>
            <button
              type="button"
              onClick={() => setPreferencesModalOpen(true)}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-1.5 text-amber-200 transition-colors hover:bg-amber-500/20 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
            >
              <SlidersIcon className="h-3.5 w-3.5" />
              Edit Taste Preferences
            </button>
          </div>
        </div>

        {/* View Switcher */}
        <div
          role="tablist"
          aria-label="Library sections"
          className="flex flex-wrap gap-2 border-t border-slate-800/80 pt-4"
        >
          {(
            [
              {
                id: "all",
                label: `All (${watchlist.length + seenHistory.length})`,
              },
              {
                id: "watchlist",
                label: `Watchlist (${watchlist.length})`,
              },
              {
                id: "seen",
                label: `Seen History (${seenHistory.length})`,
              },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={activeTab === tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`cursor-pointer rounded-xl px-4 py-2 text-xs font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 ${
                activeTab === tab.id
                  ? "bg-[#E50914] text-white"
                  : "border border-slate-700 bg-[#070A12] text-slate-300 hover:border-slate-500 hover:text-white"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </section>

      {/* Taste Analytics & Preference Summary */}
      <section
        aria-label="Taste Analytics"
        className="grid gap-3 rounded-2xl border border-slate-800/90 bg-[#0F1624]/80 p-4 sm:grid-cols-4"
      >
        <div className="rounded-xl border border-slate-800 bg-[#070A12] p-3">
          <p className="text-[11px] font-medium text-slate-400">Feedback</p>
          <p className="mt-1 text-sm font-semibold text-white">
            {tasteSummary.likedCount} Liked · {tasteSummary.dislikedCount}{" "}
            Disliked
          </p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#070A12] p-3">
          <p className="text-[11px] font-medium text-slate-400">Media Mix</p>
          <p className="mt-1 text-sm font-semibold text-white">
            {tasteSummary.movieCount} Movies · {tasteSummary.tvCount} TV
          </p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#070A12] p-3 sm:col-span-2">
          <p className="text-[11px] font-medium text-slate-400">Top Genres</p>
          <p className="mt-1 truncate text-sm font-semibold text-amber-200">
            {tasteSummary.topGenres.length > 0
              ? tasteSummary.topGenres.join(", ")
              : "Mark titles or set preferences to build your taste profile"}
          </p>
        </div>
      </section>

      {preferencesNotice && (
        <div
          role="status"
          className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/35 bg-emerald-950/25 px-4 py-3 text-xs text-emerald-200"
        >
          <span>{preferencesNotice}</span>
          <button
            type="button"
            onClick={() => setPreferencesNotice(null)}
            className="cursor-pointer rounded border border-emerald-400/40 px-2.5 py-1 font-semibold hover:bg-emerald-500/20"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Storage unavailable notice for strict private browsing / no storage */}
      {!isAuthenticated && !storageAvailable && (
        <div
          role="status"
          className="rounded-xl border border-amber-500/35 bg-amber-950/25 px-4 py-3 text-xs text-amber-200"
        >
          Browser storage is unavailable in this environment. Library updates
          remain active in memory for this session only.
        </div>
      )}

      {/* Partial / failed sync recovery or API error banner */}
      {error && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-500/40 bg-red-950/30 px-4 py-3 text-xs text-red-200"
        >
          <span>{error}</span>
          <div className="flex flex-wrap items-center gap-2">
            {isAuthenticated &&
              (syncStatus === "failed" ||
                syncStatus === "partial" ||
                syncStatus === "verification_failed") && (
                <button
                  type="button"
                  disabled={isSyncing}
                  onClick={() => void syncGuestData()}
                  className="cursor-pointer rounded-lg border border-amber-400/50 bg-amber-500/15 px-3 py-1 font-semibold text-amber-200 hover:bg-amber-500/25"
                >
                  Retry Sync
                </button>
              )}
            <button
              type="button"
              onClick={() => void refreshLibrary()}
              className="cursor-pointer rounded-lg border border-red-400/50 px-3 py-1 font-semibold hover:bg-red-500/20"
            >
              Retry
            </button>
            <button
              type="button"
              onClick={clearError}
              className="cursor-pointer rounded-lg border border-slate-600 px-3 py-1 font-semibold text-slate-200 hover:bg-slate-800"
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      {/* Section A: Watchlist */}
      {showWatchlist && (
        <section
          aria-labelledby="watchlist-section-heading"
          className="space-y-5 rounded-2xl border border-slate-800/90 bg-[#0F1624]/80 p-6"
        >
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2
                id="watchlist-section-heading"
                className="text-xl font-bold text-white"
              >
                Watchlist
              </h2>
              <p className="text-xs text-slate-400">
                Movies and TV series saved to watch later.
              </p>
            </div>
            <span className="text-xs font-semibold text-amber-300">
              Showing {filteredWatchlist.length} of {watchlist.length}
            </span>
          </div>

          {/* Watchlist Independent Search, Filter & Sort */}
          <div className="grid gap-3 rounded-xl border border-slate-800 bg-[#070A12] p-3.5 md:grid-cols-[1fr_auto_auto]">
            <label className="relative flex items-center">
              <span className="sr-only">Search watchlist by title</span>
              <SearchIcon className="pointer-events-none absolute left-3 h-4 w-4 text-slate-400" />
              <input
                type="search"
                value={watchlistQuery}
                onChange={(e) => setWatchlistQuery(e.target.value)}
                placeholder="Search watchlist by title..."
                aria-label="Search watchlist by title"
                className="w-full rounded-lg border border-slate-700 bg-[#0F1624] py-1.5 pr-3 pl-9 text-xs text-white placeholder:text-slate-500 focus:border-amber-400 focus:outline-none"
              />
            </label>

            <div
              role="group"
              aria-label="Filter watchlist media type"
              className="flex flex-wrap items-center gap-1.5"
            >
              {MEDIA_TYPE_OPTIONS.map((option) => (
                <button
                  key={option.value}
                  type="button"
                  aria-pressed={watchlistMediaFilter === option.value}
                  onClick={() => setWatchlistMediaFilter(option.value)}
                  className={`cursor-pointer rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 ${
                    watchlistMediaFilter === option.value
                      ? "bg-[#E50914] text-white"
                      : "border border-slate-700 bg-[#0F1624] text-slate-300 hover:border-slate-500"
                  }`}
                >
                  {option.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2">
              <label
                htmlFor="watchlist-sort-select"
                className="text-xs font-semibold text-slate-300"
              >
                Sort
              </label>
              <select
                id="watchlist-sort-select"
                aria-label="Sort watchlist"
                value={watchlistSort}
                onChange={(e) =>
                  setWatchlistSort(e.target.value as WatchlistSortOption)
                }
                className="rounded-lg border border-slate-700 bg-[#0F1624] px-3 py-1.5 text-xs font-semibold text-white focus:border-amber-400 focus:outline-none"
              >
                <option value="recent">Recently Added</option>
                <option value="oldest">Oldest Added</option>
                <option value="title_asc">Title (A–Z)</option>
                <option value="title_desc">Title (Z–A)</option>
              </select>
            </div>
          </div>

          {watchlist.length === 0 ? (
            <div className="rounded-xl border border-slate-800 bg-[#070A12] px-6 py-10 text-center">
              <p className="text-sm font-semibold text-slate-200">
                Your watchlist is empty.
              </p>
              <p className="mt-1 text-xs text-slate-400">
                Save movies or TV series from Discovery or any title page to see
                them here.
              </p>
              <Link
                href="/"
                className="mt-4 inline-flex rounded-xl bg-[#E50914] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-red-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
              >
                Explore Discovery
              </Link>
            </div>
          ) : filteredWatchlist.length === 0 ? (
            <div className="rounded-xl border border-slate-800 bg-[#070A12] px-6 py-8 text-center">
              <p className="text-sm font-medium text-slate-300">
                No watchlist titles match your current search or filter.
              </p>
              <button
                type="button"
                onClick={() => {
                  setWatchlistQuery("");
                  setWatchlistMediaFilter("all");
                }}
                className="mt-3 cursor-pointer rounded-lg border border-slate-700 bg-[#0F1624] px-3.5 py-1.5 text-xs font-semibold text-amber-300 hover:border-amber-400"
              >
                Clear Watchlist Filters
              </button>
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
              {filteredWatchlist.map((entry) => {
                const formattedAdded = formatStoredDate(entry.addedAt);
                const alreadySeen = isSeen(entry.tmdbId, entry.mediaType);
                return (
                  <div
                    key={`wl:${entry.mediaType}:${entry.tmdbId}`}
                    className="flex flex-col overflow-hidden rounded-xl border border-slate-800/80 bg-[#070A12]"
                  >
                    <MediaCard
                      item={{
                        tmdbId: entry.tmdbId,
                        mediaType: entry.mediaType,
                        title: entry.title,
                        posterPath: entry.posterPath,
                        releaseYear: null,
                        voteAverage: null,
                        genreIds: entry.genreIds,
                      }}
                      inWatchlist
                      isSeen={alreadySeen}
                      onToggleWatchlist={handleToggleWatchlist}
                      genreLookup={genreLookup}
                      className="flex-1 rounded-b-none border-0"
                    />
                    <div className="space-y-2 border-t border-slate-800/80 p-3 text-[11px]">
                      {formattedAdded && (
                        <p className="text-slate-400">
                          Added {formattedAdded}
                        </p>
                      )}
                      <div className="flex flex-wrap gap-1.5">
                        {!alreadySeen && (
                          <button
                            type="button"
                            onClick={() => handleMarkWatchlistItemSeen(entry)}
                            className="cursor-pointer rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-1 font-semibold text-emerald-300 transition-colors hover:bg-emerald-500/20 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
                          >
                            Mark as Seen
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() =>
                            void removeFromWatchlist(
                              {
                                tmdbId: entry.tmdbId,
                                mediaType: entry.mediaType,
                              },
                              isAuthenticated ? { telemetry: {} } : undefined,
                            )
                          }
                          className="cursor-pointer rounded-lg border border-red-500/35 bg-red-500/10 px-2.5 py-1 font-semibold text-red-300 transition-colors hover:bg-red-500/20 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
                        >
                          Remove
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      )}

      {/* Section B: Seen History */}
      {showSeen && (
        <section
          aria-labelledby="seen-history-section-heading"
          className="space-y-5 rounded-2xl border border-slate-800/90 bg-[#0F1624]/80 p-6"
        >
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2
                id="seen-history-section-heading"
                className="text-xl font-bold text-white"
              >
                Seen History
              </h2>
              <p className="text-xs text-slate-400">
                Watched movies and TV series with your stored preference
                feedback (Liked, Neutral, or Disliked).
              </p>
            </div>
            <span className="text-xs font-semibold text-amber-300">
              Showing {filteredSeenHistory.length} of {seenHistory.length}
            </span>
          </div>

          {/* Seen History Independent Search, Filter & Sort */}
          <div className="grid gap-3 rounded-xl border border-slate-800 bg-[#070A12] p-3.5 md:grid-cols-[1fr_auto_auto]">
            <label className="relative flex items-center">
              <span className="sr-only">Search seen history by title</span>
              <SearchIcon className="pointer-events-none absolute left-3 h-4 w-4 text-slate-400" />
              <input
                type="search"
                value={seenQuery}
                onChange={(e) => setSeenQuery(e.target.value)}
                placeholder="Search seen history by title..."
                aria-label="Search seen history by title"
                className="w-full rounded-lg border border-slate-700 bg-[#0F1624] py-1.5 pr-3 pl-9 text-xs text-white placeholder:text-slate-500 focus:border-amber-400 focus:outline-none"
              />
            </label>

            <div
              role="group"
              aria-label="Filter seen history media type"
              className="flex flex-wrap items-center gap-1.5"
            >
              {MEDIA_TYPE_OPTIONS.map((option) => (
                <button
                  key={option.value}
                  type="button"
                  aria-pressed={seenMediaFilter === option.value}
                  onClick={() => setSeenMediaFilter(option.value)}
                  className={`cursor-pointer rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 ${
                    seenMediaFilter === option.value
                      ? "bg-[#E50914] text-white"
                      : "border border-slate-700 bg-[#0F1624] text-slate-300 hover:border-slate-500"
                  }`}
                >
                  {option.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2">
              <label
                htmlFor="seen-sort-select"
                className="text-xs font-semibold text-slate-300"
              >
                Sort
              </label>
              <select
                id="seen-sort-select"
                aria-label="Sort seen history"
                value={seenSort}
                onChange={(e) =>
                  setSeenSort(e.target.value as SeenSortOption)
                }
                className="rounded-lg border border-slate-700 bg-[#0F1624] px-3 py-1.5 text-xs font-semibold text-white focus:border-amber-400 focus:outline-none"
              >
                <option value="recent">Recently Watched</option>
                <option value="oldest">Oldest Watched</option>
                <option value="title_asc">Title (A–Z)</option>
                <option value="rating_desc">Highest Rated</option>
              </select>
            </div>
          </div>

          {seenHistory.length === 0 ? (
            <div className="rounded-xl border border-slate-800 bg-[#070A12] px-6 py-10 text-center">
              <p className="text-sm font-semibold text-slate-200">
                No titles marked as seen yet.
              </p>
              <p className="mt-1 text-xs text-slate-400">
                Mark movies or series you have watched from their details page
                or watchlist to exclude them from recommendations and tune your
                feedback.
              </p>
              <Link
                href="/"
                className="mt-4 inline-flex rounded-xl bg-[#E50914] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-red-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
              >
                Discover Titles
              </Link>
            </div>
          ) : filteredSeenHistory.length === 0 ? (
            <div className="rounded-xl border border-slate-800 bg-[#070A12] px-6 py-8 text-center">
              <p className="text-sm font-medium text-slate-300">
                No seen-history titles match your current search or filter.
              </p>
              <button
                type="button"
                onClick={() => {
                  setSeenQuery("");
                  setSeenMediaFilter("all");
                }}
                className="mt-3 cursor-pointer rounded-lg border border-slate-700 bg-[#0F1624] px-3.5 py-1.5 text-xs font-semibold text-amber-300 hover:border-amber-400"
              >
                Clear Seen History Filters
              </button>
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
              {filteredSeenHistory.map((entry) => {
                const formattedWatched = formatStoredDate(entry.watchedAt);
                return (
                  <div
                    key={`seen:${entry.mediaType}:${entry.tmdbId}`}
                    className="flex flex-col overflow-hidden rounded-xl border border-slate-800/80 bg-[#070A12]"
                  >
                    <MediaCard
                      item={{
                        tmdbId: entry.tmdbId,
                        mediaType: entry.mediaType,
                        title: entry.title,
                        posterPath: entry.posterPath,
                        releaseYear: null,
                        voteAverage:
                          entry.voteAverage > 0 ? entry.voteAverage : null,
                        genreIds: entry.genreIds,
                      }}
                      inWatchlist={isInWatchlist(entry.tmdbId, entry.mediaType)}
                      isSeen
                      onToggleWatchlist={handleToggleWatchlist}
                      genreLookup={genreLookup}
                      className="flex-1 rounded-b-none border-0"
                    />
                    <div className="space-y-2.5 border-t border-slate-800/80 p-3 text-[11px]">
                      <div className="flex flex-wrap items-center justify-between gap-1.5">
                        <span
                          className={`rounded-md border px-2 py-0.5 font-semibold ${feedbackBadgeStyle(entry.feedback)}`}
                        >
                          {formatFeedbackLabel(entry.feedback)}
                        </span>
                        {formattedWatched && (
                          <span className="text-slate-400">
                            {formattedWatched}
                          </span>
                        )}
                      </div>

                      <div
                        role="group"
                        aria-label={`Feedback for ${entry.title}`}
                        className="flex flex-wrap gap-1"
                      >
                        {FEEDBACK_OPTIONS.map((option) => {
                          const selected = entry.feedback === option.value;
                          return (
                            <button
                              key={option.value}
                              type="button"
                              aria-pressed={selected}
                              onClick={() =>
                                handleUpdateSeenFeedback(entry, option.value)
                              }
                              className={`cursor-pointer rounded-md border px-2 py-1 text-[10px] font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 ${
                                selected
                                  ? "border-amber-400 bg-amber-500/20 text-amber-200"
                                  : "border-slate-700 bg-[#0F1624] text-slate-300 hover:border-slate-500"
                              }`}
                            >
                              {option.label}
                            </button>
                          );
                        })}
                      </div>

                      <button
                        type="button"
                        onClick={() =>
                          void removeFromSeen({
                            tmdbId: entry.tmdbId,
                            mediaType: entry.mediaType,
                          })
                        }
                        className="w-full cursor-pointer rounded-lg border border-slate-700 bg-[#0F1624] px-2.5 py-1 font-semibold text-slate-300 transition-colors hover:border-red-400/50 hover:text-red-300 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
                      >
                        Remove from Seen
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      )}

      <OnboardingModal
        isOpen={preferencesModalOpen}
        mode="edit"
        initialPreferences={preferences}
        isAuthenticated={isAuthenticated}
        onSave={handleSavePreferences}
        onSkip={async () => ({
          ok: true,
          preferences,
          error: null,
        })}
        onClose={() => setPreferencesModalOpen(false)}
      />
    </main>
  );
}
