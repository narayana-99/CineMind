"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { z } from "zod";
import { CloseIcon, RefreshIcon, SparklesIcon } from "@/components/ui/Icons";
import type {
  PreferencesMutationResult,
  UpdatePreferencesInput,
} from "@/hooks/use-user-library";
import {
  MAX_PREFERRED_LANGUAGES,
  MAX_RECOMMENDATION_GENRE_IDS,
} from "@/lib/api/recommendations-contract";
import {
  ONBOARDING_LANGUAGE_OPTIONS,
  ONBOARDING_REGION_OPTIONS,
} from "@/lib/preferences/options";
import type {
  CanonicalGenreMapping,
  GenreOption,
  SupportedRegion,
  UserPreferences,
} from "@/types/media";

const canonicalGroupClientSchema = z.enum([
  "action_adventure",
  "sci_fi_fantasy",
  "war_politics",
  "animation",
  "comedy",
  "crime",
  "documentary",
  "drama",
  "family",
  "horror",
  "kids",
  "music",
  "mystery",
  "news",
  "reality",
  "romance",
  "soap",
  "talk",
  "thriller",
  "western",
  "history",
  "tv_movie",
]);

const genreOptionClientSchema = z
  .object({
    id: z.number().int().positive(),
    name: z.string().max(120),
    sourceType: z.enum(["movie", "tv", "shared"]),
    canonicalGroup: canonicalGroupClientSchema,
    movieIds: z.array(z.number().int().positive()),
    tvIds: z.array(z.number().int().positive()),
  })
  .strict();

const genresPayloadClientSchema = z
  .object({
    movieGenres: z.array(genreOptionClientSchema),
    tvGenres: z.array(genreOptionClientSchema),
    canonicalMappings: z.array(
      z
        .object({
          canonicalGroup: canonicalGroupClientSchema,
          label: z.string().max(120),
          movieIds: z.array(z.number().int().positive()),
          tvIds: z.array(z.number().int().positive()),
        })
        .strict(),
    ),
  })
  .passthrough();

export interface OnboardingModalProps {
  readonly isOpen: boolean;
  readonly mode: "onboarding" | "edit";
  readonly initialPreferences: UserPreferences;
  readonly isAuthenticated: boolean;
  readonly initialMovieGenres?: readonly GenreOption[];
  readonly initialTvGenres?: readonly GenreOption[];
  readonly initialCanonicalMappings?: readonly CanonicalGenreMapping[];
  readonly onSave: (
    next: UpdatePreferencesInput,
  ) => Promise<PreferencesMutationResult>;
  readonly onSkip: () => Promise<PreferencesMutationResult>;
  readonly onClose: () => void;
}

type GenreTab = "all" | "movie" | "tv";

const STEP_LABELS: readonly { readonly id: number; readonly label: string }[] = [
  { id: 1, label: "Welcome" },
  { id: 2, label: "Languages" },
  { id: 3, label: "Genres" },
  { id: 4, label: "Region & Save" },
];

export function OnboardingModal(props: OnboardingModalProps) {
  if (!props.isOpen) {
    return null;
  }

  return <OnboardingWizardContent key={props.mode} {...props} />;
}

function OnboardingWizardContent({
  mode,
  initialPreferences,
  isAuthenticated,
  initialMovieGenres = [],
  initialTvGenres = [],
  initialCanonicalMappings = [],
  onSave,
  onSkip,
  onClose,
}: OnboardingModalProps) {
  const [step, setStep] = useState<number>(mode === "edit" ? 2 : 1);
  const [selectedLanguages, setSelectedLanguages] = useState<readonly string[]>(
    () =>
      initialPreferences.preferredLanguages.map((code) =>
        code.trim().toLowerCase(),
      ),
  );
  const [selectedGenreIds, setSelectedGenreIds] = useState<readonly number[]>(
    () => Array.from(new Set(initialPreferences.preferredGenres)),
  );
  const [selectedRegion, setSelectedRegion] = useState<SupportedRegion>(
    initialPreferences.region ?? "IN",
  );

  const [genreTab, setGenreTab] = useState<GenreTab>("all");
  const [movieGenres, setMovieGenres] =
    useState<readonly GenreOption[]>(initialMovieGenres);
  const [tvGenres, setTvGenres] =
    useState<readonly GenreOption[]>(initialTvGenres);
  const [canonicalMappings, setCanonicalMappings] = useState<
    readonly CanonicalGenreMapping[]
  >(initialCanonicalMappings);
  const [genresLoading, setGenresLoading] = useState<boolean>(false);
  const [genresError, setGenresError] = useState<string | null>(null);
  const [genresFetchAttempted, setGenresFetchAttempted] = useState<boolean>(
    initialMovieGenres.length > 0 && initialTvGenres.length > 0 && initialCanonicalMappings.length > 0,
  );

  const [submitting, setSubmitting] = useState<boolean>(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [capWarning, setCapWarning] = useState<string | null>(null);

  const fetchGenres = useCallback(async (signal?: AbortSignal) => {
    setGenresLoading(true);
    setGenresError(null);
    try {
      const res = await fetch("/api/tmdb/genres?type=both", {
        method: "GET",
        cache: "no-store",
        signal,
      });
      const body: unknown = await res.json();
      if (!res.ok) {
        const message =
          typeof body === "object" &&
          body !== null &&
          "error" in body &&
          typeof (body as { error?: { message?: unknown } }).error?.message ===
            "string"
            ? (body as { error: { message: string } }).error.message
            : `Unable to load TMDB genres (HTTP ${res.status}).`;
        throw new Error(message);
      }

      const parsed = genresPayloadClientSchema.parse(body);
      if (!signal?.aborted) {
        setMovieGenres(parsed.movieGenres);
        setTvGenres(parsed.tvGenres);
        setCanonicalMappings(parsed.canonicalMappings);
        setGenresFetchAttempted(true);
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      if (!signal?.aborted) {
        setGenresError(
          err instanceof Error ? err.message : "Failed to load genres.",
        );
      }
    } finally {
      if (!signal?.aborted) {
        setGenresLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    if (genresFetchAttempted) {
      return;
    }
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      void fetchGenres(controller.signal);
    }, 0);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [fetchGenres, genresFetchAttempted]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !submitting) {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose, submitting]);

  const toggleLanguage = useCallback((code: string) => {
    const normalized = code.trim().toLowerCase();
    setCapWarning(null);
    setActionError(null);
    setSelectedLanguages((prev) => {
      if (prev.includes(normalized)) {
        return prev.filter((item) => item !== normalized);
      }
      if (prev.length >= MAX_PREFERRED_LANGUAGES) {
        setCapWarning(
          `You can select up to ${MAX_PREFERRED_LANGUAGES} preferred languages.`,
        );
        return prev;
      }
      return [...prev, normalized];
    });
  }, []);

  const toggleGenre = useCallback((genreId: number) => {
    setCapWarning(null);
    setActionError(null);
    setSelectedGenreIds((prev) => {
      if (prev.includes(genreId)) {
        return prev.filter((item) => item !== genreId);
      }
      if (prev.length >= MAX_RECOMMENDATION_GENRE_IDS) {
        setCapWarning(
          `You can select up to ${MAX_RECOMMENDATION_GENRE_IDS} favorite genre IDs.`,
        );
        return prev;
      }
      return [...prev, genreId];
    });
  }, []);

  const genreLabelLookup = useMemo(() => {
    const map = new Map<number, { readonly name: string; readonly sourceType: string }>();
    for (const genre of movieGenres) {
      map.set(genre.id, { name: genre.name, sourceType: "Movie" });
    }
    for (const genre of tvGenres) {
      const existing = map.get(genre.id);
      if (existing) {
        map.set(genre.id, { name: existing.name, sourceType: "Movie & TV" });
      } else {
        map.set(genre.id, { name: genre.name, sourceType: "TV" });
      }
    }
    return map;
  }, [movieGenres, tvGenres]);

  const displayedGenres = useMemo(() => {
    if (genreTab === "movie") {
      return movieGenres.map((genre) => ({
        ...genre,
        badge: `Movie • #${genre.id}`,
      }));
    }
    if (genreTab === "tv") {
      return tvGenres.map((genre) => ({
        ...genre,
        badge: `TV • #${genre.id}`,
      }));
    }
    // Preserve exact distinct IDs across Movie and TV catalogs without collapsing
    const byId = new Map<number, GenreOption & { readonly badge: string }>();
    for (const genre of movieGenres) {
      byId.set(genre.id, {
        ...genre,
        badge: `Movie • #${genre.id}`,
      });
    }
    for (const genre of tvGenres) {
      const existing = byId.get(genre.id);
      if (existing) {
        byId.set(genre.id, {
          ...genre,
          badge: `Movie & TV • #${genre.id}`,
        });
      } else {
        byId.set(genre.id, {
          ...genre,
          badge: `TV • #${genre.id}`,
        });
      }
    }
    return Array.from(byId.values());
  }, [genreTab, movieGenres, tvGenres]);

  const pairedCanonicalExamples = useMemo(
    () =>
      canonicalMappings.filter(
        (mapping) =>
          mapping.movieIds.length > 0 &&
          mapping.tvIds.length > 0 &&
          (mapping.movieIds.length > 1 ||
            mapping.tvIds.length > 1 ||
            mapping.movieIds[0] !== mapping.tvIds[0]),
      ),
    [canonicalMappings],
  );

  const handleSave = async () => {
    setSubmitting(true);
    setActionError(null);
    try {
      const result = await onSave({
        preferredLanguages: [...selectedLanguages],
        preferredGenres: [...selectedGenreIds],
        region: selectedRegion,
        onboardingCompleted: true,
      });
      if (!result.ok) {
        setActionError(
          result.error ?? "Unable to save preferences right now. Please retry.",
        );
        return;
      }
      onClose();
    } finally {
      setSubmitting(false);
    }
  };

  const handleSkip = async () => {
    setSubmitting(true);
    setActionError(null);
    try {
      const result = await onSkip();
      if (!result.ok) {
        setActionError(
          result.error ?? "Unable to skip onboarding right now. Please retry.",
        );
        return;
      }
      onClose();
    } finally {
      setSubmitting(false);
    }
  };

  const progressPercentage = Math.round((step / STEP_LABELS.length) * 100);
  const indianLanguages = ONBOARDING_LANGUAGE_OPTIONS.filter(
    (item) => item.category === "indian",
  );
  const internationalLanguages = ONBOARDING_LANGUAGE_OPTIONS.filter(
    (item) => item.category === "international",
  );

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="onboarding-dialog-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm"
    >
      <div className="flex max-h-[90vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-slate-700/90 bg-[#0F1624] text-slate-100 shadow-2xl">
        {/* Header & Progress Bar */}
        <div className="border-b border-slate-800 px-6 py-4">
          <div className="flex items-start justify-between gap-4">
            <div className="space-y-1">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#F59E0B]">
                <SparklesIcon className="h-3.5 w-3.5" />
                <span>
                  {mode === "edit"
                    ? "Edit Taste Preferences"
                    : "CineMind Personalization"}
                </span>
              </div>
              <h2
                id="onboarding-dialog-title"
                className="text-lg font-bold text-white sm:text-xl"
              >
                {STEP_LABELS.find((item) => item.id === step)?.label ??
                  "Taste Preferences"}
              </h2>
            </div>

            <button
              type="button"
              onClick={onClose}
              disabled={submitting}
              aria-label="Close preferences dialog"
              className="cursor-pointer rounded-lg border border-slate-700 bg-[#070A12] p-1.5 text-slate-300 transition-colors hover:border-slate-500 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <CloseIcon className="h-4 w-4" />
            </button>
          </div>

          <div className="mt-4 space-y-2">
            <div className="flex items-center justify-between text-[11px] font-medium text-slate-400">
              <span>
                Step {step} of {STEP_LABELS.length}
              </span>
              <span>{progressPercentage}%</span>
            </div>
            <div
              role="progressbar"
              aria-valuemin={1}
              aria-valuemax={STEP_LABELS.length}
              aria-valuenow={step}
              aria-label="Onboarding progress"
              className="h-1.5 w-full overflow-hidden rounded-full bg-[#070A12]"
            >
              <div
                className="h-full rounded-full bg-[#E50914] transition-all duration-300"
                style={{ width: `${progressPercentage}%` }}
              />
            </div>

            <nav
              aria-label="Onboarding steps"
              className="flex flex-wrap gap-1.5 pt-1"
            >
              {STEP_LABELS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  disabled={submitting}
                  onClick={() => {
                    setCapWarning(null);
                    setStep(item.id);
                  }}
                  aria-current={step === item.id ? "step" : undefined}
                  className={`cursor-pointer rounded-md px-2.5 py-1 text-[11px] font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 ${
                    step === item.id
                      ? "bg-[#E50914] text-white"
                      : step > item.id
                        ? "border border-amber-500/40 bg-amber-500/15 text-amber-300"
                        : "border border-slate-700/80 bg-[#070A12] text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {item.id}. {item.label}
                </button>
              ))}
            </nav>
          </div>
        </div>

        {/* Body */}
        <div className="flex-1 space-y-5 overflow-y-auto px-6 py-5">
          {actionError && (
            <div
              role="alert"
              className="rounded-xl border border-red-500/40 bg-red-950/35 px-4 py-3 text-xs text-red-200"
            >
              {actionError}
            </div>
          )}

          {capWarning && (
            <div
              role="status"
              className="rounded-xl border border-amber-500/40 bg-amber-950/30 px-4 py-2.5 text-xs text-amber-200"
            >
              {capWarning}
            </div>
          )}

          {step === 1 && (
            <section
              aria-label="Welcome to CineMind personalization"
              className="space-y-4"
            >
              <div className="rounded-2xl border border-slate-800 bg-[#070A12] p-5">
                <h3 className="text-base font-bold text-white">
                  Tailor your Hybrid ML recommendations in under a minute
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-slate-300">
                  Your preferred languages, favorite movie and TV genres, and
                  watch region shape your cold-start and hybrid ranking profile
                  without changing or hiding your watchlist and seen history.
                </p>
                <div className="mt-4 grid gap-3 sm:grid-cols-3">
                  <div className="rounded-xl border border-slate-800 bg-[#0F1624] p-3">
                    <p className="text-xs font-semibold text-amber-300">
                      Languages
                    </p>
                    <p className="mt-1 text-xs text-slate-400">
                      Choose Indian and international cinema languages via valid
                      TMDB codes.
                    </p>
                  </div>
                  <div className="rounded-xl border border-slate-800 bg-[#0F1624] p-3">
                    <p className="text-xs font-semibold text-amber-300">
                      70/30 Genres
                    </p>
                    <p className="mt-1 text-xs text-slate-400">
                      Pick Movie and TV genre IDs with cross-media canonical
                      bridging preserved.
                    </p>
                  </div>
                  <div className="rounded-xl border border-slate-800 bg-[#0F1624] p-3">
                    <p className="text-xs font-semibold text-amber-300">
                      {isAuthenticated ? "Cloud Profile Sync" : "Guest Storage"}
                    </p>
                    <p className="mt-1 text-xs text-slate-400">
                      {isAuthenticated
                        ? "Saved directly to your authenticated CineMind profile."
                        : "Saved locally in your browser and synced cleanly if you sign in later."}
                    </p>
                  </div>
                </div>
              </div>
            </section>
          )}

          {step === 2 && (
            <section
              aria-label="Preferred content languages"
              className="space-y-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-xs text-slate-300">
                  Select one or more preferred content languages (up to{" "}
                  {MAX_PREFERRED_LANGUAGES}).
                </p>
                <span className="rounded-full border border-slate-700 bg-[#070A12] px-2.5 py-0.5 text-xs font-semibold text-amber-300">
                  Selected: {selectedLanguages.length}
                </span>
              </div>

              <div className="space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Indian Languages
                </h3>
                <div className="flex flex-wrap gap-2">
                  {indianLanguages.map((lang) => {
                    const active = selectedLanguages.includes(lang.code);
                    return (
                      <button
                        key={lang.code}
                        type="button"
                        aria-pressed={active}
                        onClick={() => toggleLanguage(lang.code)}
                        className={`cursor-pointer rounded-xl border px-3 py-2 text-xs font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 ${
                          active
                            ? "border-amber-400 bg-amber-500/20 text-amber-200"
                            : "border-slate-700 bg-[#070A12] text-slate-200 hover:border-slate-500"
                        }`}
                      >
                        {lang.label}
                        {lang.nativeLabel ? ` (${lang.nativeLabel})` : ""} ·{" "}
                        <span className="uppercase text-slate-400">
                          {lang.code}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  International Languages
                </h3>
                <div className="flex flex-wrap gap-2">
                  {internationalLanguages.map((lang) => {
                    const active = selectedLanguages.includes(lang.code);
                    return (
                      <button
                        key={lang.code}
                        type="button"
                        aria-pressed={active}
                        onClick={() => toggleLanguage(lang.code)}
                        className={`cursor-pointer rounded-xl border px-3 py-2 text-xs font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 ${
                          active
                            ? "border-amber-400 bg-amber-500/20 text-amber-200"
                            : "border-slate-700 bg-[#070A12] text-slate-200 hover:border-slate-500"
                        }`}
                      >
                        {lang.label} ·{" "}
                        <span className="uppercase text-slate-400">
                          {lang.code}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </section>
          )}

          {step === 3 && (
            <section
              aria-label="Favorite movie and TV genres"
              className="space-y-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-xs text-slate-300">
                  Select Movie and TV genres (up to{" "}
                  {MAX_RECOMMENDATION_GENRE_IDS}). Original TMDB genre IDs are
                  preserved independently.
                </p>
                <span className="rounded-full border border-slate-700 bg-[#070A12] px-2.5 py-0.5 text-xs font-semibold text-amber-300">
                  Selected: {selectedGenreIds.length}
                </span>
              </div>

              <div
                role="tablist"
                aria-label="Genre catalog filter"
                className="flex flex-wrap gap-2"
              >
                {(
                  [
                    { id: "all", label: "All Genres (Movie & TV)" },
                    { id: "movie", label: "Movie Genres" },
                    { id: "tv", label: "TV Series Genres" },
                  ] as const
                ).map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    role="tab"
                    aria-selected={genreTab === tab.id}
                    onClick={() => setGenreTab(tab.id)}
                    className={`cursor-pointer rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 ${
                      genreTab === tab.id
                        ? "bg-[#E50914] text-white"
                        : "border border-slate-700 bg-[#070A12] text-slate-300 hover:border-slate-500"
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              {pairedCanonicalExamples.length > 0 && (
                <div className="rounded-xl border border-amber-500/25 bg-[#070A12] px-3.5 py-2.5 text-[11px] text-slate-300">
                  <span className="font-semibold text-amber-300">
                    70/30 Cross-Media Canonical Bridge:
                  </span>{" "}
                  Exact genre IDs remain distinct (e.g.,{" "}
                  {pairedCanonicalExamples
                    .slice(0, 3)
                    .map(
                      (mapping) =>
                        `${mapping.label}: Movie [${mapping.movieIds.join(", ")}] ↔ TV [${mapping.tvIds.join(", ")}]`,
                    )
                    .join(" · ")}
                  ).
                </div>
              )}

              {genresLoading ? (
                <div
                  aria-label="Loading genres"
                  className="grid grid-cols-2 gap-2 sm:grid-cols-3"
                >
                  {Array.from({ length: 6 }, (_, idx) => (
                    <div
                      key={idx}
                      className="h-10 animate-pulse rounded-xl bg-slate-800/70"
                    />
                  ))}
                </div>
              ) : genresError && displayedGenres.length === 0 ? (
                <div
                  role="alert"
                  className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-500/30 bg-red-950/30 px-4 py-3 text-xs text-red-200"
                >
                  <span>{genresError}</span>
                  <button
                    type="button"
                    onClick={() => void fetchGenres()}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-red-400/40 px-3 py-1.5 font-semibold hover:bg-red-500/20"
                  >
                    <RefreshIcon className="h-3.5 w-3.5" />
                    Retry Genres
                  </button>
                </div>
              ) : displayedGenres.length === 0 ? (
                <p className="rounded-xl border border-slate-800 bg-[#070A12] px-4 py-4 text-xs text-slate-400">
                  No TMDB genre metadata is available right now.
                </p>
              ) : (
                <div className="flex flex-wrap gap-2">
                  {displayedGenres.map((genre) => {
                    const active = selectedGenreIds.includes(genre.id);
                    return (
                      <button
                        key={`${genreTab}:${genre.id}`}
                        type="button"
                        aria-pressed={active}
                        onClick={() => toggleGenre(genre.id)}
                        className={`cursor-pointer rounded-xl border px-3 py-2 text-left text-xs transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 ${
                          active
                            ? "border-amber-400 bg-amber-500/20 text-amber-200"
                            : "border-slate-700 bg-[#070A12] text-slate-200 hover:border-slate-500"
                        }`}
                      >
                        <span className="font-semibold">{genre.name}</span>{" "}
                        <span className="text-[11px] text-slate-400">
                          ({genre.badge})
                        </span>
                      </button>
                    );
                  })}
                </div>
              )}
            </section>
          )}

          {step === 4 && (
            <section
              aria-label="Watch region and preference review"
              className="space-y-5"
            >
              <div className="space-y-2.5">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Preferred Region (Default: IN)
                </h3>
                <div
                  role="radiogroup"
                  aria-label="Preferred watch region"
                  className="grid gap-2 sm:grid-cols-2"
                >
                  {ONBOARDING_REGION_OPTIONS.map((option) => {
                    const checked = selectedRegion === option.code;
                    return (
                      <button
                        key={option.code}
                        type="button"
                        role="radio"
                        aria-checked={checked}
                        onClick={() => setSelectedRegion(option.code)}
                        className={`cursor-pointer rounded-xl border p-3 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 ${
                          checked
                            ? "border-amber-400 bg-amber-500/15 text-white"
                            : "border-slate-800 bg-[#070A12] text-slate-200 hover:border-slate-600"
                        }`}
                      >
                        <p className="text-xs font-bold">{option.label}</p>
                        <p className="mt-0.5 text-[11px] text-slate-400">
                          {option.description}
                        </p>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="space-y-2 rounded-2xl border border-slate-800 bg-[#070A12] p-4 text-xs">
                <h3 className="font-semibold uppercase tracking-wider text-amber-300">
                  Summary Before Saving
                </h3>
                <p className="text-slate-300">
                  <span className="font-semibold text-white">Languages:</span>{" "}
                  {selectedLanguages.length > 0
                    ? selectedLanguages.join(", ")
                    : "None selected (broad catalog discovery)"}
                </p>
                <p className="text-slate-300">
                  <span className="font-semibold text-white">
                    Favorite Genres:
                  </span>{" "}
                  {selectedGenreIds.length > 0
                    ? selectedGenreIds
                        .map((id) => {
                          const info = genreLabelLookup.get(id);
                          return info
                            ? `${info.name} (#${id})`
                            : `#${id}`;
                        })
                        .join(", ")
                    : "None selected"}
                </p>
                <p className="text-slate-300">
                  <span className="font-semibold text-white">Region:</span>{" "}
                  {selectedRegion}
                </p>
              </div>
            </section>
          )}
        </div>

        {/* Footer Controls */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-800 bg-[#070A12]/90 px-6 py-4">
          <div className="flex items-center gap-2">
            {mode === "onboarding" && (
              <button
                type="button"
                disabled={submitting}
                onClick={() => void handleSkip()}
                className="cursor-pointer rounded-xl border border-slate-700 bg-[#0F1624] px-3.5 py-2 text-xs font-semibold text-slate-300 transition-colors hover:border-slate-500 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                Skip Onboarding
              </button>
            )}
            {mode === "edit" && (
              <button
                type="button"
                disabled={submitting}
                onClick={onClose}
                className="cursor-pointer rounded-xl border border-slate-700 bg-[#0F1624] px-3.5 py-2 text-xs font-semibold text-slate-300 transition-colors hover:border-slate-500 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                Cancel
              </button>
            )}
          </div>

          <div className="flex items-center gap-2">
            {step > 1 && (
              <button
                type="button"
                disabled={submitting}
                onClick={() => setStep((prev) => Math.max(1, prev - 1))}
                className="cursor-pointer rounded-xl border border-slate-700 bg-[#0F1624] px-4 py-2 text-xs font-semibold text-slate-200 transition-colors hover:border-slate-500 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                Back
              </button>
            )}

            {step < STEP_LABELS.length ? (
              <button
                type="button"
                disabled={submitting}
                onClick={() =>
                  setStep((prev) => Math.min(STEP_LABELS.length, prev + 1))
                }
                className="cursor-pointer rounded-xl bg-[#E50914] px-5 py-2 text-xs font-semibold text-white transition-colors hover:bg-red-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                Continue
              </button>
            ) : (
              <button
                type="button"
                disabled={submitting}
                onClick={() => void handleSave()}
                className="cursor-pointer rounded-xl bg-[#E50914] px-5 py-2 text-xs font-semibold text-white transition-colors hover:bg-red-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {submitting ? "Saving Preferences..." : "Save Preferences"}
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
