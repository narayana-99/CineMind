"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useAuth } from "@/components/auth/AuthProvider";
import {
  type DiscoveryCardItem,
  MediaCard,
} from "@/components/discovery/MediaCard";
import { MediaPosterImage } from "@/components/discovery/MediaPosterImage";
import { MediaRowSection } from "@/components/discovery/MediaRowSection";
import { OnboardingModal } from "@/components/onboarding/OnboardingModal";
import {
  BookmarkFilledIcon,
  BookmarkIcon,
  CheckIcon,
  CloseIcon,
  RefreshIcon,
  SearchIcon,
  SlidersIcon,
  SparklesIcon,
  StarIcon,
} from "@/components/ui/Icons";
import {
  type UpdatePreferencesInput,
  useUserLibrary,
} from "@/hooks/use-user-library";
import { isUnreleasedTitle } from "@/lib/tmdb/release-utils";
import type { RecommendationApiResponse } from "@/lib/api/recommendations-contract";
import type {
  TmdbSearchApiResponse,
  TmdbSearchType,
} from "@/lib/api/tmdb-search-contract";
import type {
  DiscoveryMediaFilter,
  EnvStatus,
  GenreMatchMode,
  GenreOption,
  MediaItem,
  RecommendationSortBy,
  SupportedLanguageCode,
  SupportedRegion,
} from "@/types/media";

export interface InitialCatalogRow {
  readonly items: readonly MediaItem[];
  readonly error: string | null;
}

export interface DiscoveryInitialCatalog {
  readonly trending: InitialCatalogRow;
  readonly popularMovies: InitialCatalogRow;
  readonly popularTv: InitialCatalogRow;
  readonly topRatedMovies: InitialCatalogRow;
  readonly topRatedTv: InitialCatalogRow;
  readonly movieGenres: readonly GenreOption[];
  readonly tvGenres: readonly GenreOption[];
  readonly unifiedGenres: readonly GenreOption[];
  readonly genresError: string | null;
}

export interface DiscoveryHomeClientProps {
  readonly envStatus: EnvStatus;
  readonly initialCatalog: DiscoveryInitialCatalog;
}

const SUPPORTED_LANGUAGES: readonly {
  readonly code: SupportedLanguageCode;
  readonly label: string;
}[] = [
  { code: "all", label: "All Languages" },
  { code: "en", label: "English" },
  { code: "hi", label: "Hindi" },
  { code: "te", label: "Telugu" },
  { code: "ta", label: "Tamil" },
  { code: "ml", label: "Malayalam" },
  { code: "kn", label: "Kannada" },
  { code: "bn", label: "Bengali" },
  { code: "ko", label: "Korean" },
  { code: "ja", label: "Japanese" },
  { code: "es", label: "Spanish" },
  { code: "fr", label: "French" },
  { code: "de", label: "German" },
];

const SUPPORTED_REGIONS: readonly SupportedRegion[] = [
  "IN",
  "US",
  "GB",
  "CA",
  "AU",
  "JP",
  "KR",
];

const YEAR_OPTIONS: readonly number[] = [
  2026, 2025, 2024, 2020, 2015, 2010, 2000, 1990, 1980,
];

const ORIGIN_COUNTRIES: readonly {
  readonly code: string;
  readonly label: string;
}[] = [
  { code: "IN", label: "India (IN)" },
  { code: "US", label: "United States (US)" },
  { code: "GB", label: "United Kingdom (GB)" },
  { code: "JP", label: "Japan (JP)" },
  { code: "KR", label: "South Korea (KR)" },
  { code: "FR", label: "France (FR)" },
  { code: "DE", label: "Germany (DE)" },
  { code: "ES", label: "Spain (ES)" },
  { code: "IT", label: "Italy (IT)" },
  { code: "CA", label: "Canada (CA)" },
  { code: "AU", label: "Australia (AU)" },
  { code: "BR", label: "Brazil (BR)" },
  { code: "MX", label: "Mexico (MX)" },
  { code: "TH", label: "Thailand (TH)" },
];

const MIN_RATING_OPTIONS: readonly number[] = [6, 7, 8];

function toCardItem(item: MediaItem): DiscoveryCardItem {
  return {
    tmdbId: item.tmdbId,
    mediaType: item.mediaType,
    title: item.title,
    posterPath: item.posterPath,
    releaseDate: item.releaseDate,
    releaseYear: item.releaseYear,
    voteAverage: item.voteAverage,
    originalLanguage: item.originalLanguage,
    genreIds: item.genreIds,
    overview: item.overview,
  };
}

function truncateText(text: string, maxLength = 220): string {
  const trimmed = text.trim();
  if (trimmed.length <= maxLength) {
    return trimmed;
  }
  return `${trimmed.slice(0, maxLength).trimEnd()}…`;
}

export function DiscoveryHomeClient({
  envStatus,
  initialCatalog,
}: DiscoveryHomeClientProps) {
  const router = useRouter();
  const { status: authStatus } = useAuth();
  const library = useUserLibrary({ includeProfile: true });
  const {
    watchlist,
    seenHistory,
    preferences,
    preferencesLoaded,
    preferencesLoading,
    preferencesError,
    isLoading,
    isAuthenticated,
    error: libraryError,
    syncStatus,
    addToWatchlist,
    removeFromWatchlist,
    removeFromSeen,
    updatePreferences,
    isInWatchlist,
    isSeen,
    trackEvent,
    trackEventsBatch,
    clearError: clearLibraryError,
  } = library;

  // Discovery filters state (server-backed via POST /api/recommendations + GET /api/tmdb/genres)
  const [mediaTypeFilter, setMediaTypeFilter] =
    useState<DiscoveryMediaFilter>("all");
  const [selectedGenreIds, setSelectedGenreIds] = useState<readonly number[]>(
    [],
  );
  const [genreMode, setGenreMode] = useState<GenreMatchMode>("or");
  const [languageOverride, setLanguageOverride] =
    useState<SupportedLanguageCode | null>(null);
  const [originCountry, setOriginCountry] = useState<string | null>(null);
  const [yearFrom, setYearFrom] = useState<number | null>(null);
  const [yearTo, setYearTo] = useState<number | null>(null);
  const [minRating, setMinRating] = useState<number | null>(null);
  const [sortBy, setSortBy] = useState<RecommendationSortBy>("hybrid");
  const [recPage, setRecPage] = useState(1);
  const [showAllGenres, setShowAllGenres] = useState(false);
  const [includeTalkNewsSoap, setIncludeTalkNewsSoap] = useState(false);
  const [unfilteredPopularTv, setUnfilteredPopularTv] = useState<
    readonly MediaItem[] | null
  >(null);
  const [unfilteredTopRatedTv, setUnfilteredTopRatedTv] = useState<
    readonly MediaItem[] | null
  >(null);
  const [regionOverride, setRegionOverride] = useState<SupportedRegion | null>(
    null,
  );
  const region = regionOverride ?? preferences.region;

  const supportedLanguageSet = useMemo(
    () => new Set<string>(SUPPORTED_LANGUAGES.map((l) => l.code)),
    [],
  );
  const languageFilter: SupportedLanguageCode = useMemo(() => {
    if (languageOverride !== null) {
      return languageOverride;
    }
    if (preferencesLoaded && preferences.preferredLanguages.length > 0) {
      const savedPrimary = preferences.preferredLanguages[0];
      if (
        savedPrimary &&
        savedPrimary !== "all" &&
        supportedLanguageSet.has(savedPrimary)
      ) {
        return savedPrimary as SupportedLanguageCode;
      }
    }
    return "all";
  }, [
    languageOverride,
    preferences.preferredLanguages,
    preferencesLoaded,
    supportedLanguageSet,
  ]);

  // Genres state
  const [movieGenres, setMovieGenres] = useState<readonly GenreOption[]>(
    initialCatalog.movieGenres,
  );
  const [tvGenres, setTvGenres] = useState<readonly GenreOption[]>(
    initialCatalog.tvGenres,
  );
  const [unifiedGenres, setUnifiedGenres] = useState<readonly GenreOption[]>(
    initialCatalog.unifiedGenres,
  );
  const [genresLoading, setGenresLoading] = useState(false);
  const [genresError, setGenresError] = useState<string | null>(
    initialCatalog.genresError,
  );

  // Personalized / Cold-start recommendations state
  const [recResponse, setRecResponse] =
    useState<RecommendationApiResponse | null>(null);
  const [recsLoading, setRecsLoading] = useState<boolean>(
    envStatus.tmdbConfigured,
  );
  const [recsError, setRecsError] = useState<string | null>(null);

  // Search state
  const [searchQuery, setSearchQuery] = useState("");
  const [searchType, setSearchType] = useState<TmdbSearchType>("multi");
  const [searchPage, setSearchPage] = useState(1);
  const [searchResults, setSearchResults] =
    useState<TmdbSearchApiResponse | null>(null);
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [searchNonce, setSearchNonce] = useState(0);
  const [dismissedSignals, setDismissedSignals] = useState<
    readonly {
      readonly tmdbId: number;
      readonly mediaType: "movie" | "tv";
      readonly eventType: "dismiss";
      readonly timestamp: string;
    }[]
  >([]);

  // UI overlays & onboarding
  const [libraryDrawerOpen, setLibraryDrawerOpen] = useState(false);
  const [onboardingModalMode, setOnboardingModalMode] = useState<
    "onboarding" | "edit" | null
  >(null);
  const [onboardingPromptDismissed, setOnboardingPromptDismissed] =
    useState(false);
  const [preferencesSavedNotice, setPreferencesSavedNotice] = useState<
    string | null
  >(null);

  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const inflightRecsKeyRef = useRef<string | null>(null);
  const lastCompletedRecsKeyRef = useRef<string | null>(null);
  const lastTrackedImpressionBatchRef = useRef<string | null>(null);
  const latestGuestLibraryRef = useRef({
    seenHistory,
    watchlist,
    preferences,
  });
  const latestDismissedSignalsRef = useRef(dismissedSignals);

  useEffect(() => {
    latestGuestLibraryRef.current = { seenHistory, watchlist, preferences };
    latestDismissedSignalsRef.current = dismissedSignals;
  }, [dismissedSignals, preferences, seenHistory, watchlist]);

  const genreLookup = useMemo(() => {
    const map = new Map<number, string>();
    for (const genre of [...unifiedGenres, ...movieGenres, ...tvGenres]) {
      if (!map.has(genre.id)) {
        map.set(genre.id, genre.name);
      }
    }
    return map;
  }, [movieGenres, tvGenres, unifiedGenres]);

  const activeGenreOptions = useMemo(() => {
    if (mediaTypeFilter === "movie") {
      return movieGenres;
    }
    if (mediaTypeFilter === "tv") {
      return tvGenres;
    }
    return unifiedGenres;
  }, [mediaTypeFilter, movieGenres, tvGenres, unifiedGenres]);

  const heroMedia = useMemo<MediaItem | null>(() => {
    const trending = initialCatalog.trending.items;
    const withBackdrop = trending.find((item) => item.backdropPath !== null);
    return (
      withBackdrop ??
      trending[0] ??
      initialCatalog.popularMovies.items[0] ??
      initialCatalog.topRatedMovies.items[0] ??
      null
    );
  }, [initialCatalog]);

  const heroGenres = useMemo(() => {
    if (!heroMedia) {
      return [];
    }
    return heroMedia.genreIds
      .map((id) => genreLookup.get(id))
      .filter((name): name is string => Boolean(name))
      .slice(0, 3);
  }, [genreLookup, heroMedia]);

  const reloadGenres = useCallback(async () => {
    setGenresLoading(true);
    setGenresError(null);
    try {
      const res = await fetch("/api/tmdb/genres?type=both", {
        method: "GET",
        cache: "no-store",
      });
      const body = await res.json();
      if (!res.ok) {
        throw new Error(
          body?.error?.message ?? `Unable to load genres (HTTP ${res.status}).`,
        );
      }
      setMovieGenres(body.movieGenres ?? []);
      setTvGenres(body.tvGenres ?? []);
      setUnifiedGenres(body.unifiedGenres ?? []);
    } catch (err) {
      setGenresError(
        err instanceof Error ? err.message : "Failed to load genres.",
      );
    } finally {
      setGenresLoading(false);
    }
  }, []);

  const fetchRecommendations = useCallback(
    async (force = false) => {
      if (!envStatus.tmdbConfigured && !force) {
        return;
      }

      const normalizedYearFrom =
        yearFrom !== null && yearTo !== null && yearFrom > yearTo
          ? yearTo
          : yearFrom;
      const normalizedYearTo =
        yearFrom !== null && yearTo !== null && yearFrom > yearTo
          ? yearFrom
          : yearTo;

      const requestKey = JSON.stringify({
        authStatus,
        isAuthenticated,
        mediaTypeFilter,
        selectedGenreIds,
        genreMode,
        languageFilter,
        originCountry,
        normalizedYearFrom,
        normalizedYearTo,
        minRating,
        sortBy,
        recPage,
        region,
        preferredGenres: preferences.preferredGenres,
        preferredLanguages: preferences.preferredLanguages,
        preferredRegion: preferences.region,
        onboardingCompleted: preferences.onboardingCompleted,
      });

      if (
        !force &&
        (inflightRecsKeyRef.current === requestKey ||
          lastCompletedRecsKeyRef.current === requestKey)
      ) {
        return;
      }

      inflightRecsKeyRef.current = requestKey;
      try {
        await Promise.resolve();
        setRecsLoading(true);
        setRecsError(null);

        const payload = {
          filters: {
            mediaType: mediaTypeFilter,
            genreIds: [...selectedGenreIds],
            genreMode,
            language: languageFilter,
            yearFrom: normalizedYearFrom,
            yearTo: normalizedYearTo,
            minRating,
            providerId: null,
            region,
            ...(originCountry !== null ? { originCountry } : {}),
          },
          page: recPage,
          pageSize: 12,
          discoverySource: "hybrid" as const,
          ...(sortBy !== "hybrid" ? { sortBy } : {}),
          enableCollaborative: true,
          ...(!isAuthenticated
            ? {
                guestContext: {
                  preferences: latestGuestLibraryRef.current.preferences,
                  seenHistory: latestGuestLibraryRef.current.seenHistory.slice(
                    0,
                    50,
                  ),
                  watchlist: latestGuestLibraryRef.current.watchlist.slice(0, 50),
                  ...(latestDismissedSignalsRef.current.length > 0
                    ? {
                        interactionSignals:
                          latestDismissedSignalsRef.current.slice(-50),
                      }
                    : {}),
                },
              }
            : {}),
        };

        const res = await fetch("/api/recommendations", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
          cache: "no-store",
        });

        const body = await res.json();
        if (!res.ok) {
          throw new Error(
            body?.error?.message ??
              `Failed to load recommendations (HTTP ${res.status}).`,
          );
        }

        lastCompletedRecsKeyRef.current = requestKey;
        setRecResponse(body as RecommendationApiResponse);
      } catch (err) {
        setRecsError(
          err instanceof Error
            ? err.message
            : "Unable to load personalized recommendations.",
        );
      } finally {
        if (inflightRecsKeyRef.current === requestKey) {
          inflightRecsKeyRef.current = null;
        }
        setRecsLoading(false);
      }
    },
    [
      authStatus,
      envStatus.tmdbConfigured,
      genreMode,
      isAuthenticated,
      languageFilter,
      mediaTypeFilter,
      minRating,
      originCountry,
      preferences.onboardingCompleted,
      preferences.preferredGenres,
      preferences.preferredLanguages,
      preferences.region,
      recPage,
      region,
      selectedGenreIds,
      sortBy,
      yearFrom,
      yearTo,
    ],
  );

  // Trigger recommendations once auth + preference state settle
  useEffect(() => {
    if (authStatus === "loading" || (!preferencesLoaded && !preferencesError)) {
      return;
    }
    const timer = window.setTimeout(() => {
      void fetchRecommendations(false);
    }, 0);
    return () => window.clearTimeout(timer);
  }, [authStatus, fetchRecommendations, preferencesError, preferencesLoaded]);

  const handleSaveOnboardingPreferences = useCallback(
    async (next: UpdatePreferencesInput) => {
      const result = await updatePreferences({
        ...next,
        onboardingCompleted: true,
      });
      if (result.ok) {
        setRegionOverride(null);
        setOnboardingPromptDismissed(true);
        setPreferencesSavedNotice(
          isAuthenticated
            ? "Taste preferences saved to your CineMind profile."
            : "Taste preferences saved locally. Recommendations refreshed.",
        );
      }
      return result;
    },
    [isAuthenticated, updatePreferences],
  );

  const handleSkipOnboarding = useCallback(async () => {
    const result = await updatePreferences({ onboardingCompleted: true });
    if (result.ok) {
      setOnboardingPromptDismissed(true);
    }
    return result;
  }, [updatePreferences]);

  // Emit deduplicated recommendation impressions only when recommendations render
  useEffect(() => {
    if (!recResponse || recResponse.recommendations.length === 0) {
      return;
    }
    const batchKey = recResponse.recommendations
      .map((item, idx) => `${idx + 1}:${item.mediaType}:${item.tmdbId}`)
      .join("|");
    if (lastTrackedImpressionBatchRef.current === batchKey) {
      return;
    }
    lastTrackedImpressionBatchRef.current = batchKey;

    if (!isAuthenticated) {
      return;
    }

    void trackEventsBatch(
      recResponse.recommendations.slice(0, 12).map((item, idx) => ({
        tmdbId: item.tmdbId,
        mediaType: item.mediaType,
        eventType: "impression" as const,
        rankPosition: idx + 1,
        contentSimilarityScore: item.scores.contentSimilarityScore,
        collaborativeScore: item.scores.collaborativeScore,
        qualityScore: item.scores.qualityScore,
        hybridScore: item.scores.hybridScore,
        matchPercentage: item.scores.matchPercentage,
        scoringMode: item.scores.scoringMode,
      })),
    );
  }, [isAuthenticated, recResponse, trackEventsBatch]);

  // Debounced TMDB search (>= 2 trimmed chars avoids unnecessary calls)
  useEffect(() => {
    const trimmed = searchQuery.trim();
    if (trimmed.length < 2) {
      return;
    }

    const controller = new AbortController();

    const timer = window.setTimeout(async () => {
      setSearchLoading(true);
      setSearchError(null);
      try {
        const res = await fetch(
          `/api/tmdb/search?query=${encodeURIComponent(trimmed)}&type=${searchType}&page=${searchPage}&region=${region}`,
          {
            method: "GET",
            cache: "no-store",
            signal: controller.signal,
          },
        );
        const body = await res.json();
        if (!res.ok) {
          throw new Error(
            body?.error?.message ?? `Search failed (HTTP ${res.status}).`,
          );
        }
        setSearchResults(body as TmdbSearchApiResponse);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        setSearchError(
          err instanceof Error ? err.message : "Failed to search TMDB.",
        );
      } finally {
        if (!controller.signal.aborted) {
          setSearchLoading(false);
        }
      }
    }, 300);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [region, searchNonce, searchPage, searchQuery, searchType]);

  const handleToggleWatchlist = useCallback(
    (item: {
      readonly tmdbId: number;
      readonly mediaType: "movie" | "tv";
      readonly title: string;
      readonly posterPath: string | null;
      readonly genreIds?: readonly number[];
    }) => {
      if (isInWatchlist(item.tmdbId, item.mediaType)) {
        void removeFromWatchlist(
          { tmdbId: item.tmdbId, mediaType: item.mediaType },
          isAuthenticated
            ? { telemetry: {} }
            : undefined,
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

  const handleRecommendationNavigate = useCallback(
    (item: DiscoveryCardItem) => {
      if (isAuthenticated) {
        void trackEvent({
          tmdbId: item.tmdbId,
          mediaType: item.mediaType,
          eventType: "click",
        });
      }
    },
    [isAuthenticated, trackEvent],
  );

  const handleDismissRecommendation = useCallback(
    (item: DiscoveryCardItem) => {
      setDismissedSignals((prev) => {
        if (
          prev.some(
            (s) => s.tmdbId === item.tmdbId && s.mediaType === item.mediaType,
          )
        ) {
          return prev;
        }
        return [
          ...prev,
          {
            tmdbId: item.tmdbId,
            mediaType: item.mediaType,
            eventType: "dismiss",
            timestamp: new Date().toISOString(),
          },
        ];
      });
      if (isAuthenticated) {
        void trackEvent({
          tmdbId: item.tmdbId,
          mediaType: item.mediaType,
          eventType: "dismiss",
        });
      }
    },
    [isAuthenticated, trackEvent],
  );

  const toggleGenreSelection = useCallback((genreId: number) => {
    setSelectedGenreIds((prev) =>
      prev.includes(genreId)
        ? prev.filter((id) => id !== genreId)
        : prev.length >= 10
          ? prev
          : [...prev, genreId],
    );
  }, []);

  const handleFilterShortcut = useCallback((targetType: DiscoveryMediaFilter) => {
    setMediaTypeFilter(targetType);
    setSelectedGenreIds([]);
    const section = document.getElementById("recommendations-section");
    section?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, []);

  const dismissedKeySet = useMemo(
    () =>
      new Set(dismissedSignals.map((s) => `${s.mediaType}:${s.tmdbId}`)),
    [dismissedSignals],
  );

  const recommendationCards = useMemo<DiscoveryCardItem[]>(() => {
    if (!recResponse) {
      return [];
    }
    return recResponse.recommendations
      .filter((rec) => !dismissedKeySet.has(`${rec.mediaType}:${rec.tmdbId}`))
      .map((rec) => ({
        tmdbId: rec.tmdbId,
        mediaType: rec.mediaType,
        title: rec.title,
        posterPath: rec.posterPath,
        releaseDate: rec.releaseDate,
        releaseYear: rec.releaseYear,
        voteAverage: rec.voteAverage,
        originalLanguage: rec.originalLanguage,
        genreIds: rec.genreIds,
        overview: rec.overview,
        matchPercentage: rec.scores.matchPercentage,
        explanationSummary: rec.explanation.summary,
      }));
  }, [dismissedKeySet, recResponse]);

  const trimmedSearch = searchQuery.trim();

  return (
    <main id="discover" className="mx-auto w-full max-w-7xl space-y-10 px-4 py-6 sm:px-6">
      {/* Discovery Sub-Navigation & Quick Library Access */}
      <nav
        aria-label="Discovery shortcuts and library access"
        className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800/90 bg-[#0F1624]/90 px-4 py-3 shadow-lg"
      >
        <div className="flex flex-wrap items-center gap-2">
          <a
            href="#discover"
            className="rounded-lg bg-[#E50914] px-3 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-red-700"
          >
            Discover
          </a>
          <button
            type="button"
            onClick={() => handleFilterShortcut("movie")}
            className={`cursor-pointer rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
              mediaTypeFilter === "movie"
                ? "bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/40"
                : "text-slate-300 hover:bg-slate-800 hover:text-white"
            }`}
          >
            Movies
          </button>
          <button
            type="button"
            onClick={() => handleFilterShortcut("tv")}
            className={`cursor-pointer rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
              mediaTypeFilter === "tv"
                ? "bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/40"
                : "text-slate-300 hover:bg-slate-800 hover:text-white"
            }`}
          >
            TV Shows
          </button>
          <a
            href="#trending"
            className="rounded-lg px-3 py-1.5 text-xs font-semibold text-slate-300 transition-colors hover:bg-slate-800 hover:text-white"
          >
            Trending
          </a>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => searchInputRef.current?.focus()}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 bg-[#070A12] px-3 py-1.5 text-xs font-semibold text-slate-200 transition-colors hover:border-slate-500"
          >
            <SearchIcon className="h-3.5 w-3.5 text-slate-400" />
            Search Catalog
          </button>

          <button
            type="button"
            aria-label="Open taste preferences"
            onClick={() =>
              setOnboardingModalMode(
                preferences.onboardingCompleted ? "edit" : "onboarding",
              )
            }
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-amber-500/40 bg-[#070A12] px-3 py-1.5 text-xs font-semibold text-amber-300 transition-colors hover:border-amber-400 hover:bg-amber-500/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
          >
            <SparklesIcon className="h-3.5 w-3.5" />
            <span>Taste Preferences</span>
          </button>

          <Link
            href="/library"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#070A12] px-3 py-1.5 text-xs font-semibold text-slate-100 transition-colors hover:border-slate-500 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
          >
            <BookmarkIcon className="h-3.5 w-3.5 text-amber-300" />
            <span>My Library</span>
          </Link>

          <button
            type="button"
            aria-expanded={libraryDrawerOpen}
            onClick={() => setLibraryDrawerOpen((open) => !open)}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 bg-[#070A12] px-3 py-1.5 text-xs font-semibold text-slate-100 transition-colors hover:border-amber-500/50"
          >
            {watchlist.length > 0 ? (
              <BookmarkFilledIcon className="h-3.5 w-3.5 text-[#E50914]" />
            ) : (
              <BookmarkIcon className="h-3.5 w-3.5 text-slate-400" />
            )}
            <span>Watchlist ({watchlist.length})</span>
            <span className="text-slate-500">•</span>
            <span className="text-slate-300">Seen ({seenHistory.length})</span>
          </button>
        </div>
      </nav>

      {/* Non-intrusive First-Run Onboarding Prompt */}
      {!isLoading &&
        !preferencesLoading &&
        preferencesLoaded &&
        !preferences.onboardingCompleted &&
        !onboardingPromptDismissed && (
          <section
            aria-label="Personalize your CineMind feed"
            className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-amber-500/35 bg-[#0F1624] px-5 py-4 shadow-lg"
          >
            <div className="space-y-1">
              <p className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-[#F59E0B]">
                <SparklesIcon className="h-3.5 w-3.5" />
                Welcome to CineMind
              </p>
              <p className="text-sm font-medium text-white">
                Set your preferred languages, favorite genres, and watch region
                to personalize recommendations right away.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                onClick={() => setOnboardingModalMode("onboarding")}
                className="cursor-pointer rounded-xl bg-[#E50914] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-red-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
              >
                Start Onboarding
              </button>
              <button
                type="button"
                onClick={() => void handleSkipOnboarding()}
                className="cursor-pointer rounded-xl border border-slate-700 bg-[#070A12] px-3.5 py-2 text-xs font-semibold text-slate-300 transition-colors hover:border-slate-500 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
              >
                Skip for Now
              </button>
            </div>
          </section>
        )}

      {/* Save Confirmation Notice */}
      {preferencesSavedNotice && (
        <div
          role="status"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-500/35 bg-emerald-950/25 px-4 py-3 text-xs text-emerald-200"
        >
          <span className="inline-flex items-center gap-2 font-medium">
            <CheckIcon className="h-4 w-4 text-emerald-400" />
            {preferencesSavedNotice}
          </span>
          <button
            type="button"
            onClick={() => setPreferencesSavedNotice(null)}
            className="cursor-pointer rounded border border-emerald-400/40 px-2 py-0.5 font-semibold hover:bg-emerald-500/20"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Safe Library & Sync Error Alert */}
      {libraryError && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/30 bg-amber-950/30 px-4 py-3 text-xs text-amber-200"
        >
          <span>{libraryError}</span>
          <button
            type="button"
            onClick={clearLibraryError}
            className="cursor-pointer rounded border border-amber-400/40 px-2 py-1 font-semibold hover:bg-amber-500/20"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Watchlist / Library Preview Panel (Scoped until dedicated library route) */}
      {libraryDrawerOpen && (
        <section
          aria-label="My Watchlist and Seen Library"
          className="space-y-4 rounded-2xl border border-slate-700/80 bg-[#0F1624] p-5 shadow-xl"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-white">
                {isAuthenticated ? "Cloud Library" : "Guest Library (Local Storage)"}
              </h2>
              <p className="text-xs text-slate-400">
                {isAuthenticated
                  ? `Synced with your account (status: ${syncStatus}).`
                  : "Stored locally in your browser and automatically synced when you sign in."}
              </p>
            </div>
            <button
              type="button"
              onClick={() => setLibraryDrawerOpen(false)}
              aria-label="Close library panel"
              className="cursor-pointer rounded-lg border border-slate-700 p-1.5 text-slate-300 hover:bg-slate-800"
            >
              <CloseIcon className="h-4 w-4" />
            </button>
          </div>

          {watchlist.length === 0 && seenHistory.length === 0 ? (
            <p className="rounded-xl border border-slate-800 bg-[#070A12] px-4 py-4 text-xs text-slate-400">
              Your watchlist and seen history are empty. Bookmark any movie or
              series below to track it here.
            </p>
          ) : (
            <div className="grid gap-4 md:grid-cols-2">
              <div className="space-y-2 rounded-xl border border-slate-800 bg-[#070A12] p-3.5">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Watchlist ({watchlist.length})
                </h3>
                {watchlist.length === 0 ? (
                  <p className="text-xs text-slate-500">No saved titles.</p>
                ) : (
                  <ul className="space-y-2">
                    {watchlist.slice(0, 8).map((entry) => (
                      <li
                        key={`${entry.mediaType}:${entry.tmdbId}`}
                        className="flex items-center justify-between gap-2 rounded-lg bg-[#0F1624] px-3 py-2 text-xs"
                      >
                        <Link
                          href={`/${entry.mediaType}/${entry.tmdbId}`}
                          onClick={() => setLibraryDrawerOpen(false)}
                          className="cursor-pointer truncate text-left font-medium text-slate-100 hover:text-amber-300"
                        >
                          {entry.title}{" "}
                          <span className="text-slate-400">
                            ({entry.mediaType === "tv" ? "TV" : "Movie"})
                          </span>
                        </Link>
                        <button
                          type="button"
                          onClick={() =>
                            void removeFromWatchlist({
                              tmdbId: entry.tmdbId,
                              mediaType: entry.mediaType,
                            })
                          }
                          className="shrink-0 cursor-pointer text-red-400 hover:text-red-300"
                        >
                          Remove
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>

              <div className="space-y-2 rounded-xl border border-slate-800 bg-[#070A12] p-3.5">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Seen History ({seenHistory.length})
                </h3>
                {seenHistory.length === 0 ? (
                  <p className="text-xs text-slate-500">
                    No titles marked as seen yet.
                  </p>
                ) : (
                  <ul className="space-y-2">
                    {seenHistory.slice(0, 8).map((entry) => (
                      <li
                        key={`${entry.mediaType}:${entry.tmdbId}`}
                        className="flex items-center justify-between gap-2 rounded-lg bg-[#0F1624] px-3 py-2 text-xs"
                      >
                        <Link
                          href={`/${entry.mediaType}/${entry.tmdbId}`}
                          onClick={() => setLibraryDrawerOpen(false)}
                          className="cursor-pointer truncate text-left font-medium text-slate-100 hover:text-amber-300"
                        >
                          {entry.title}{" "}
                          <span className="text-slate-400">
                            ({entry.mediaType === "tv" ? "TV" : "Movie"})
                          </span>
                        </Link>
                        <button
                          type="button"
                          onClick={() =>
                            void removeFromSeen({
                              tmdbId: entry.tmdbId,
                              mediaType: entry.mediaType,
                            })
                          }
                          className="shrink-0 cursor-pointer text-slate-400 hover:text-red-300"
                        >
                          Remove
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          )}
        </section>
      )}

      {/* Missing Environment Notice (keeps homepage functional when offline/unconfigured) */}
      {!envStatus.tmdbConfigured && (
        <section
          aria-label="Environment Readiness"
          className="rounded-2xl border border-amber-500/30 bg-[#0F1624] p-5 text-sm text-slate-200"
        >
          <p className="font-semibold text-amber-300">
            TMDB Catalog Not Configured
          </p>
          <p className="mt-1 text-xs text-slate-300 sm:text-sm">
            Configure <code className="text-amber-300">TMDB_READ_ACCESS_TOKEN</code>{" "}
            on the server to load live TMDB discovery catalogs and personalized
            recommendations. Guest and account library features remain active.
          </p>
        </section>
      )}

      {/* Cinematic Hero Section */}
      {heroMedia ? (
        <section
          aria-label="Featured Discovery Spotlight"
          className="relative min-h-[340px] overflow-hidden rounded-2xl border border-slate-800 bg-[#0F1624] shadow-2xl sm:min-h-[420px]"
        >
          <MediaPosterImage
            path={heroMedia.backdropPath ?? heroMedia.posterPath}
            alt={`${heroMedia.title} spotlight backdrop`}
            title={heroMedia.title}
            mediaType={heroMedia.mediaType}
            variant="backdrop"
            priority
            sizes="(max-width: 1280px) 100vw, 1248px"
          />
          <div className="absolute inset-0 bg-gradient-to-r from-[#070A12] via-[#070A12]/80 to-transparent" />
          <div className="absolute inset-0 bg-gradient-to-t from-[#070A12] via-transparent to-transparent" />

          <div className="relative z-10 flex min-h-[340px] max-w-2xl flex-col justify-end gap-3 p-6 sm:min-h-[420px] sm:p-10">
            <div className="flex flex-wrap items-center gap-2 text-xs font-semibold">
              <span className="rounded-md bg-[#E50914] px-2.5 py-0.5 text-white">
                {heroMedia.mediaType === "tv" ? "TV Series" : "Movie"}
              </span>
              {heroMedia.releaseYear && (
                <span className="rounded-md bg-[#0F1624]/90 px-2.5 py-0.5 text-slate-200">
                  {heroMedia.releaseYear}
                </span>
              )}
              {heroMedia.voteAverage > 0 ? (
                <span className="inline-flex items-center gap-1 rounded-md bg-[#0F1624]/90 px-2.5 py-0.5 text-amber-300">
                  <StarIcon className="h-3.5 w-3.5" />
                  {`${heroMedia.voteAverage.toFixed(1)} / 10`}
                </span>
              ) : !isUnreleasedTitle(heroMedia.releaseDate) ? (
                <span className="inline-flex items-center gap-1 rounded-md bg-[#0F1624]/90 px-2.5 py-0.5 text-slate-400">
                  Not rated
                </span>
              ) : null}
              {heroGenres.map((name) => (
                <span
                  key={name}
                  className="rounded-md border border-slate-700/80 bg-[#070A12]/70 px-2 py-0.5 text-slate-300"
                >
                  {name}
                </span>
              ))}
            </div>

            <h1 className="text-2xl font-extrabold tracking-tight text-white sm:text-4xl">
              {heroMedia.title}
            </h1>

            <p className="text-sm leading-relaxed text-slate-300 sm:text-base">
              {heroMedia.overview
                ? truncateText(heroMedia.overview, 220)
                : "Explore cast, synopsis, trailers, and regional availability."}
            </p>

            <div className="mt-2 flex flex-wrap items-center gap-3">
              <Link
                href={`/${heroMedia.mediaType}/${heroMedia.tmdbId}`}
                className="inline-flex cursor-pointer items-center rounded-xl bg-[#E50914] px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-red-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
              >
                View Details
              </Link>

              <button
                type="button"
                aria-pressed={isInWatchlist(
                  heroMedia.tmdbId,
                  heroMedia.mediaType,
                )}
                onClick={() =>
                  handleToggleWatchlist({
                    tmdbId: heroMedia.tmdbId,
                    mediaType: heroMedia.mediaType,
                    title: heroMedia.title,
                    posterPath: heroMedia.posterPath,
                    genreIds: heroMedia.genreIds,
                  })
                }
                className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-slate-600 bg-[#0F1624]/90 px-4 py-2.5 text-sm font-semibold text-white backdrop-blur-sm transition-colors hover:border-slate-400 hover:bg-slate-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
              >
                {isInWatchlist(heroMedia.tmdbId, heroMedia.mediaType) ? (
                  <>
                    <BookmarkFilledIcon className="h-4 w-4 text-[#E50914]" />
                    In Watchlist
                  </>
                ) : (
                  <>
                    <BookmarkIcon className="h-4 w-4" />
                    Add to Watchlist
                  </>
                )}
              </button>
            </div>
          </div>
        </section>
      ) : (
        <section
          aria-label="CineMind Discovery Hero"
          className="rounded-2xl border border-slate-800 bg-[#0F1624] p-6 sm:p-10"
        >
          <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-3 py-1 text-xs font-medium text-amber-300">
            <SparklesIcon className="h-3.5 w-3.5" />
            Hybrid AI Discovery
          </span>
          <h1 className="mt-3 text-2xl font-extrabold tracking-tight text-white sm:text-4xl">
            CineMind Discovery
          </h1>
          <p className="mt-2 max-w-2xl text-sm text-slate-300 sm:text-base">
            Discover movies and TV series across languages and streaming regions,
            powered by content similarity, collaborative filtering, and live
            TMDB catalogs.
          </p>
        </section>
      )}

      {/* Search Interface (GET /api/tmdb/search) */}
      <section
        id="search-section"
        aria-label="Search Movies and TV Shows"
        className="space-y-4 rounded-2xl border border-slate-800 bg-[#0F1624] p-5"
      >
        <form
          role="search"
          onSubmit={(e) => {
            e.preventDefault();
            if (trimmedSearch.length >= 2) {
              setSearchNonce((n) => n + 1);
            }
          }}
          className="flex flex-col gap-3 sm:flex-row sm:items-center"
        >
          <div className="relative flex-1">
            <SearchIcon className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <label htmlFor="tmdb-search-input" className="sr-only">
              Search movies, TV series, or people
            </label>
            <input
              id="tmdb-search-input"
              ref={searchInputRef}
              type="search"
              value={searchQuery}
              onChange={(e) => {
                const nextValue = e.target.value;
                setSearchQuery(nextValue);
                setSearchPage(1);
                if (nextValue.trim().length < 2) {
                  setSearchResults(null);
                  setSearchError(null);
                  setSearchLoading(false);
                }
              }}
              placeholder="Search movies, series, or people (type at least 2 characters)..."
              className="w-full rounded-xl border border-slate-700 bg-[#070A12] py-2.5 pr-10 pl-10 text-sm text-white placeholder:text-slate-500 focus:border-amber-400 focus:outline-none"
            />
            {searchQuery.length > 0 && (
              <button
                type="button"
                aria-label="Clear search"
                onClick={() => {
                  setSearchQuery("");
                  setSearchPage(1);
                  setSearchResults(null);
                  setSearchError(null);
                }}
                className="absolute top-1/2 right-3 -translate-y-1/2 cursor-pointer rounded p-0.5 text-slate-400 hover:text-white"
              >
                <CloseIcon className="h-4 w-4" />
              </button>
            )}
          </div>

          <div
            role="group"
            aria-label="Search type"
            className="flex items-center gap-1 rounded-xl border border-slate-700 bg-[#070A12] p-1"
          >
            {(
              [
                { value: "multi", label: "All" },
                { value: "movie", label: "Movies" },
                { value: "tv", label: "TV" },
              ] as const
            ).map((option) => (
              <button
                key={option.value}
                type="button"
                aria-pressed={searchType === option.value}
                onClick={() => {
                  setSearchType(option.value);
                  setSearchPage(1);
                }}
                className={`cursor-pointer rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                  searchType === option.value
                    ? "bg-[#E50914] text-white"
                    : "text-slate-300 hover:text-white"
                }`}
              >
                {option.label}
              </button>
            ))}
          </div>
        </form>

        {trimmedSearch.length === 1 && (
          <p className="text-xs text-slate-400">
            Enter at least 2 characters to search TMDB.
          </p>
        )}

        {searchLoading && (
          <div
            aria-label="Searching TMDB"
            className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-5"
          >
            {Array.from({ length: 5 }, (_, idx) => (
              <div
                key={idx}
                className="aspect-[2/3] animate-pulse rounded-xl bg-slate-800/70"
              />
            ))}
          </div>
        )}

        {searchError && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-red-500/30 bg-red-950/25 px-4 py-3 text-xs text-red-200"
          >
            <span>{searchError}</span>
            <button
              type="button"
              onClick={() => setSearchNonce((n) => n + 1)}
              className="cursor-pointer rounded border border-red-400/40 px-2.5 py-1 font-semibold hover:bg-red-500/20"
            >
              Retry Search
            </button>
          </div>
        )}

        {!searchLoading && !searchError && searchResults && (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
              <span>
                Showing {searchResults.results.length} of{" "}
                {searchResults.totalResults} results for &ldquo;
                {searchResults.query}&rdquo; (Page {searchResults.page} of{" "}
                {Math.max(1, searchResults.totalPages)})
              </span>
              {searchResults.totalPages > 1 && (
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={searchLoading || searchResults.page <= 1}
                    onClick={() => setSearchPage((p) => Math.max(1, p - 1))}
                    className="cursor-pointer rounded-lg border border-slate-700 bg-[#070A12] px-2.5 py-1 text-xs font-semibold text-slate-200 hover:border-slate-500 disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    Previous
                  </button>
                  <button
                    type="button"
                    disabled={
                      searchLoading ||
                      searchResults.page >= searchResults.totalPages
                    }
                    onClick={() =>
                      setSearchPage((p) =>
                        Math.min(searchResults.totalPages, p + 1),
                      )
                    }
                    className="cursor-pointer rounded-lg border border-slate-700 bg-[#070A12] px-2.5 py-1 text-xs font-semibold text-slate-200 hover:border-slate-500 disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    Next
                  </button>
                </div>
              )}
            </div>

            {searchResults.results.length === 0 ? (
              <p className="rounded-xl border border-slate-800 bg-[#070A12] px-4 py-5 text-center text-sm text-slate-400">
                No matching titles found for &ldquo;{searchResults.query}
                &rdquo;.
              </p>
            ) : (
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
                {searchResults.results.map((hit) =>
                  hit.resultType === "person" ? (
                    <article
                      key={`person:${hit.id}`}
                      className="flex flex-col overflow-hidden rounded-xl border border-slate-800 bg-[#070A12]"
                    >
                      <div className="relative aspect-[2/3] w-full bg-slate-900">
                        <MediaPosterImage
                          path={hit.posterOrProfilePath}
                          alt={`${hit.title} portrait`}
                          title={hit.title}
                          mediaType="person"
                        />
                      </div>
                      <div className="p-3">
                        <span className="text-[10px] font-semibold uppercase tracking-wider text-amber-300">
                          Person
                        </span>
                        <h3 className="mt-0.5 line-clamp-1 text-sm font-semibold text-white">
                          {hit.title}
                        </h3>
                        {hit.subtitle && (
                          <p className="mt-1 line-clamp-1 text-xs text-slate-400">
                            {hit.subtitle}
                          </p>
                        )}
                      </div>
                    </article>
                  ) : (
                    <MediaCard
                      key={`${hit.resultType}:${hit.id}`}
                      item={{
                        tmdbId: hit.id,
                        mediaType: hit.resultType,
                        title: hit.title,
                        posterPath: hit.posterOrProfilePath,
                        releaseYear: hit.releaseYear,
                        voteAverage: hit.voteAverage,
                        overview: hit.subtitle ?? "",
                      }}
                      inWatchlist={isInWatchlist(hit.id, hit.resultType)}
                      isSeen={isSeen(hit.id, hit.resultType)}
                      onToggleWatchlist={handleToggleWatchlist}
                    />
                  ),
                )}
              </div>
            )}
          </div>
        )}
      </section>

      {/* Discovery Filters & Personalized Hybrid Recommendations */}
      <section
        id="recommendations-section"
        aria-labelledby="recommendations-heading"
        className="space-y-5 rounded-2xl border border-slate-800/90 bg-[#0F1624]/60 p-5"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2
                id="recommendations-heading"
                className="text-lg font-bold tracking-tight text-white sm:text-xl"
              >
                {isAuthenticated
                  ? "Recommended For You"
                  : "Smart Discovery Recommendations"}
              </h2>
              <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-0.5 text-[11px] font-semibold text-amber-300">
                <SparklesIcon className="h-3 w-3" />
                {recResponse?.collaborativeActive
                  ? "Hybrid CF + Content"
                  : recResponse?.isColdStart
                    ? "Cold-Start Discovery"
                    : recResponse
                      ? "Content-Based"
                      : "Discovery Feed"}
              </span>
            </div>
            <p className="mt-0.5 text-xs text-slate-400 sm:text-sm">
              Server-side filters below apply directly to this personalized
              discovery feed.
            </p>
          </div>

          <button
            type="button"
            onClick={() => void fetchRecommendations(true)}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 bg-[#070A12] px-3 py-1.5 text-xs font-semibold text-slate-200 transition-colors hover:border-slate-500"
          >
            <RefreshIcon className="h-3.5 w-3.5" />
            Refresh Picks
          </button>
        </div>

        {/* Filter Controls */}
        <div className="space-y-3 rounded-xl border border-slate-800 bg-[#070A12] p-4">
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-300">
              <SlidersIcon className="h-3.5 w-3.5 text-amber-400" />
              Filters
            </span>

            <select
              aria-label="Filter by media type"
              value={mediaTypeFilter}
              onChange={(e) => {
                setMediaTypeFilter(e.target.value as DiscoveryMediaFilter);
                setSelectedGenreIds([]);
                setRecPage(1);
              }}
              className="rounded-lg border border-slate-700 bg-[#0F1624] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-400 focus:outline-none"
            >
              <option value="all">Movies &amp; TV</option>
              <option value="movie">Movies Only</option>
              <option value="tv">TV Shows Only</option>
            </select>

            <select
              aria-label="Filter by language"
              value={languageFilter}
              onChange={(e) => {
                setLanguageOverride(e.target.value as SupportedLanguageCode);
                setRecPage(1);
              }}
              className="rounded-lg border border-slate-700 bg-[#0F1624] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-400 focus:outline-none"
            >
              {SUPPORTED_LANGUAGES.map((lang) => (
                <option key={lang.code} value={lang.code}>
                  {lang.label}
                </option>
              ))}
            </select>

            <select
              aria-label="Filter by country and region"
              value={originCountry ?? ""}
              onChange={(e) => {
                const selected = e.target.value;
                setOriginCountry(selected ? selected : null);
                if (
                  selected &&
                  SUPPORTED_REGIONS.includes(selected as SupportedRegion)
                ) {
                  setRegionOverride(selected as SupportedRegion);
                }
                setRecPage(1);
              }}
              className="rounded-lg border border-slate-700 bg-[#0F1624] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-400 focus:outline-none"
            >
              <option value="">All Countries (Region: {region})</option>
              {ORIGIN_COUNTRIES.map((country) => (
                <option key={country.code} value={country.code}>
                  {country.label}
                </option>
              ))}
            </select>

            <select
              aria-label="Filter from release year"
              value={yearFrom ?? ""}
              onChange={(e) => {
                const nextFrom = e.target.value ? Number(e.target.value) : null;
                if (nextFrom !== null && yearTo !== null && nextFrom > yearTo) {
                  setYearFrom(yearTo);
                  setYearTo(nextFrom);
                } else {
                  setYearFrom(nextFrom);
                }
                setRecPage(1);
              }}
              className="rounded-lg border border-slate-700 bg-[#0F1624] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-400 focus:outline-none"
            >
              <option value="">From Year (Any)</option>
              {YEAR_OPTIONS.map((yr) => (
                <option key={yr} value={yr}>
                  From {yr}
                </option>
              ))}
            </select>

            <select
              aria-label="Filter to release year"
              value={yearTo ?? ""}
              onChange={(e) => {
                const nextTo = e.target.value ? Number(e.target.value) : null;
                if (nextTo !== null && yearFrom !== null && nextTo < yearFrom) {
                  setYearTo(yearFrom);
                  setYearFrom(nextTo);
                } else {
                  setYearTo(nextTo);
                }
                setRecPage(1);
              }}
              className="rounded-lg border border-slate-700 bg-[#0F1624] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-400 focus:outline-none"
            >
              <option value="">To Year (Any)</option>
              {YEAR_OPTIONS.filter(
                (yr) => yearFrom === null || yr >= yearFrom,
              ).map((yr) => (
                <option key={yr} value={yr}>
                  To {yr}
                </option>
              ))}
            </select>

            <select
              aria-label="Filter by minimum rating"
              value={minRating ?? ""}
              onChange={(e) => {
                setMinRating(e.target.value ? Number(e.target.value) : null);
                setRecPage(1);
              }}
              className="rounded-lg border border-slate-700 bg-[#0F1624] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-400 focus:outline-none"
            >
              <option value="">Any Rating</option>
              {MIN_RATING_OPTIONS.map((rating) => (
                <option key={rating} value={rating}>
                  {rating}.0+ / 10
                </option>
              ))}
            </select>

            <select
              aria-label="Sort discovery results"
              value={sortBy}
              onChange={(e) => {
                setSortBy(e.target.value as RecommendationSortBy);
                setRecPage(1);
              }}
              className="rounded-lg border border-slate-700 bg-[#0F1624] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-400 focus:outline-none"
            >
              <option value="hybrid">Sort: Recommended</option>
              <option value="popularity">Sort: Popularity</option>
              <option value="rating">Sort: Top Rated</option>
              <option value="newest">Sort: Newest</option>
            </select>

            <button
              type="button"
              aria-pressed={genreMode === "and"}
              onClick={() => {
                setGenreMode((m) => (m === "or" ? "and" : "or"));
                setRecPage(1);
              }}
              className={`cursor-pointer rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition-colors ${
                genreMode === "and"
                  ? "border-amber-400/60 bg-amber-500/15 text-amber-200"
                  : "border-slate-700 bg-[#0F1624] text-slate-300 hover:border-slate-500"
              }`}
            >
              Genres: {genreMode === "and" ? "Match All (AND)" : "Match Any (OR)"}
            </button>

            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 bg-[#0F1624] px-2.5 py-1.5 text-xs font-medium text-slate-200">
              <input
                type="checkbox"
                checked={includeTalkNewsSoap}
                onChange={(e) => {
                  const checked = e.target.checked;
                  setIncludeTalkNewsSoap(checked);
                  if (
                    checked &&
                    envStatus.tmdbConfigured &&
                    (!unfilteredPopularTv || !unfilteredTopRatedTv)
                  ) {
                    void Promise.all([
                      fetch(
                        `/api/tmdb/discovery/discover?mediaType=tv&sortBy=popularity.desc&region=${region}&page=1`,
                        { cache: "no-store" },
                      ).then((r) => (r.ok ? r.json() : null)),
                      fetch(
                        `/api/tmdb/discovery/discover?mediaType=tv&sortBy=vote_average.desc&region=${region}&page=1`,
                        { cache: "no-store" },
                      ).then((r) => (r.ok ? r.json() : null)),
                    ])
                      .then(([popBody, topBody]) => {
                        if (popBody?.results) {
                          setUnfilteredPopularTv(popBody.results as MediaItem[]);
                        }
                        if (topBody?.results) {
                          setUnfilteredTopRatedTv(topBody.results as MediaItem[]);
                        }
                      })
                      .catch(() => {});
                  }
                }}
                className="h-3.5 w-3.5 accent-amber-400"
              />
              Include Talk, News &amp; Soaps (TV)
            </label>

            {(mediaTypeFilter !== "all" ||
              selectedGenreIds.length > 0 ||
              genreMode !== "or" ||
              languageOverride !== null ||
              originCountry !== null ||
              yearFrom !== null ||
              yearTo !== null ||
              minRating !== null ||
              sortBy !== "hybrid") && (
              <button
                type="button"
                onClick={() => {
                  setMediaTypeFilter("all");
                  setSelectedGenreIds([]);
                  setGenreMode("or");
                  setLanguageOverride("all");
                  setOriginCountry(null);
                  setYearFrom(null);
                  setYearTo(null);
                  setMinRating(null);
                  setSortBy("hybrid");
                  setRecPage(1);
                }}
                className="cursor-pointer text-xs font-semibold text-amber-300 hover:text-amber-200"
              >
                Reset Filters
              </button>
            )}
          </div>

          {/* Genre Chips */}
          {genresError ? (
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-red-300">
              <span>{genresError}</span>
              <button
                type="button"
                disabled={genresLoading}
                onClick={() => void reloadGenres()}
                className="cursor-pointer rounded border border-red-400/40 px-2 py-0.5 font-semibold"
              >
                Retry Genres
              </button>
            </div>
          ) : activeGenreOptions.length > 0 ? (
            <div
              role="group"
              aria-label="Filter by genres"
              className="flex flex-wrap gap-1.5"
            >
              {(showAllGenres
                ? activeGenreOptions
                : activeGenreOptions.slice(0, 18)
              ).map((genre) => {
                const selected = selectedGenreIds.includes(genre.id);
                return (
                  <button
                    key={`${genre.sourceType}:${genre.id}`}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => {
                      toggleGenreSelection(genre.id);
                      setRecPage(1);
                    }}
                    className={`cursor-pointer rounded-full border px-2.5 py-1 text-xs font-medium transition-colors ${
                      selected
                        ? "border-[#E50914] bg-[#E50914] text-white"
                        : "border-slate-700 bg-[#0F1624] text-slate-300 hover:border-slate-500 hover:text-white"
                    }`}
                  >
                    {genre.name}
                  </button>
                );
              })}
              {activeGenreOptions.length > 18 && (
                <button
                  type="button"
                  onClick={() => setShowAllGenres((prev) => !prev)}
                  className="cursor-pointer rounded-full border border-slate-700 bg-[#070A12] px-2.5 py-1 text-xs font-semibold text-amber-300 hover:border-amber-400/60"
                >
                  {showAllGenres
                    ? "Show Fewer"
                    : `+${activeGenreOptions.length - 18} More`}
                </button>
              )}
            </div>
          ) : null}
        </div>

        {/* Recommendations Result Grid */}
        <MediaRowSection
          title="Discovery Results"
          items={recommendationCards}
          isLoading={recsLoading}
          error={recsError}
          emptyMessage={
            envStatus.tmdbConfigured
              ? "No recommendations matched the selected filters. Try broadening your genre, language, country, or year selection."
              : "Recommendations are unavailable until TMDB credentials are configured."
          }
          onRetry={() => void fetchRecommendations(true)}
          isInWatchlist={isInWatchlist}
          isSeen={isSeen}
          onToggleWatchlist={handleToggleWatchlist}
          onDismiss={handleDismissRecommendation}
          onNavigate={handleRecommendationNavigate}
          genreLookup={genreLookup}
          layout="grid"
        />

        {recResponse && recResponse.pagination.totalPages > 1 && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-3 text-xs text-slate-400">
            <span>
              Page {recResponse.pagination.page} of{" "}
              {recResponse.pagination.totalPages} (
              {recResponse.pagination.totalItems.toLocaleString("en-US")}{" "}
              titles)
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={recsLoading || recResponse.pagination.page <= 1}
                onClick={() => setRecPage((p) => Math.max(1, p - 1))}
                className="cursor-pointer rounded-lg border border-slate-700 bg-[#070A12] px-3 py-1.5 text-xs font-semibold text-slate-200 hover:border-slate-500 disabled:cursor-not-allowed disabled:opacity-45"
              >
                Previous Page
              </button>
              <button
                type="button"
                disabled={
                  recsLoading ||
                  recResponse.pagination.page >=
                    recResponse.pagination.totalPages
                }
                onClick={() =>
                  setRecPage((p) =>
                    Math.min(recResponse.pagination.totalPages, p + 1),
                  )
                }
                className="cursor-pointer rounded-lg border border-slate-700 bg-[#070A12] px-3 py-1.5 text-xs font-semibold text-slate-200 hover:border-slate-500 disabled:cursor-not-allowed disabled:opacity-45"
              >
                Next Page
              </button>
            </div>
          </div>
        )}
      </section>

      {/* Trending Movies & TV Series */}
      <MediaRowSection
        id="trending"
        title="Trending Now"
        subtitle="Balanced weekly trending movies and TV series across TMDB."
        items={initialCatalog.trending.items.map(toCardItem)}
        error={initialCatalog.trending.error}
        emptyMessage="Trending movies and TV shows are currently unavailable."
        onRetry={() => router.refresh()}
        isInWatchlist={isInWatchlist}
        isSeen={isSeen}
        onToggleWatchlist={handleToggleWatchlist}
        genreLookup={genreLookup}
      />

      {/* Popular Movies & TV */}
      <MediaRowSection
        id="popular-movies"
        title="Popular Movies"
        items={initialCatalog.popularMovies.items.map(toCardItem)}
        error={initialCatalog.popularMovies.error}
        emptyMessage="Popular movies are currently unavailable."
        onRetry={() => router.refresh()}
        isInWatchlist={isInWatchlist}
        isSeen={isSeen}
        onToggleWatchlist={handleToggleWatchlist}
        genreLookup={genreLookup}
      />

      <MediaRowSection
        id="popular-tv"
        title="Popular TV Series"
        items={(includeTalkNewsSoap && unfilteredPopularTv
          ? unfilteredPopularTv
          : initialCatalog.popularTv.items
        ).map(toCardItem)}
        error={initialCatalog.popularTv.error}
        emptyMessage="Popular TV series are currently unavailable."
        onRetry={() => router.refresh()}
        isInWatchlist={isInWatchlist}
        isSeen={isSeen}
        onToggleWatchlist={handleToggleWatchlist}
        genreLookup={genreLookup}
      />

      {/* Top Rated Movies & TV */}
      <MediaRowSection
        id="top-rated-movies"
        title="Top Rated Movies"
        items={initialCatalog.topRatedMovies.items.map(toCardItem)}
        error={initialCatalog.topRatedMovies.error}
        emptyMessage="Top-rated movies are currently unavailable."
        onRetry={() => router.refresh()}
        isInWatchlist={isInWatchlist}
        isSeen={isSeen}
        onToggleWatchlist={handleToggleWatchlist}
        genreLookup={genreLookup}
      />

      <MediaRowSection
        id="top-rated-tv"
        title="Top Rated TV Series"
        items={(includeTalkNewsSoap && unfilteredTopRatedTv
          ? unfilteredTopRatedTv
          : initialCatalog.topRatedTv.items
        ).map(toCardItem)}
        error={initialCatalog.topRatedTv.error}
        emptyMessage="Top-rated TV series are currently unavailable."
        onRetry={() => router.refresh()}
        isInWatchlist={isInWatchlist}
        isSeen={isSeen}
        onToggleWatchlist={handleToggleWatchlist}
        genreLookup={genreLookup}
      />

      {/* Multi-step Onboarding & Taste Preferences Modal */}
      <OnboardingModal
        isOpen={onboardingModalMode !== null}
        mode={onboardingModalMode ?? "onboarding"}
        initialPreferences={preferences}
        isAuthenticated={isAuthenticated}
        initialMovieGenres={movieGenres}
        initialTvGenres={tvGenres}
        onSave={handleSaveOnboardingPreferences}
        onSkip={handleSkipOnboarding}
        onClose={() => setOnboardingModalMode(null)}
      />
    </main>
  );
}
