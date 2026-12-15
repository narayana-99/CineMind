import type { UserInteractionSignal } from "@/lib/ml/interactions";
import type { VectorizableMediaInput } from "@/lib/ml/vectorizer";
import type {
  ProfileTableRow,
  RecommendationEventTableRow,
  SeenMovieTableRow,
  WatchlistTableRow,
} from "@/lib/supabase/types";
import type {
  FeedbackType,
  MediaType,
  RecommendationInteractionType,
  SeenMediaEntry,
  SupportedRegion,
  UserPreferences,
  UserRecommendationPreferences,
  WatchlistEntry,
} from "@/types/media";

const SUPPORTED_REGIONS = new Set<SupportedRegion>([
  "IN",
  "US",
  "GB",
  "CA",
  "AU",
  "JP",
  "KR",
]);

const VALID_FEEDBACK = new Set<FeedbackType>(["like", "neutral", "dislike"]);

const VALID_INTERACTION_EVENTS = new Set<RecommendationInteractionType>([
  "impression",
  "click",
  "trailer_play",
  "mark_seen",
  "like",
  "dislike",
  "watchlist_add",
  "watchlist_remove",
  "dismiss",
]);

export const DEFAULT_USER_PREFERENCES: UserPreferences = {
  preferredGenres: [],
  preferredLanguages: [],
  region: "IN",
  onboardingCompleted: false,
};

export const DEFAULT_RECOMMENDATION_BEHAVIOR_PREFERENCES = {
  enableCollaborativePersonalization: true,
  discoveryBlendRatio: 0.35,
} as const;

function sanitizePositiveIntArray(raw: unknown): number[] {
  if (!Array.isArray(raw)) {
    return [];
  }
  const unique = new Set<number>();
  for (const value of raw) {
    if (typeof value === "number" && Number.isInteger(value) && value > 0) {
      unique.add(value);
    }
  }
  return Array.from(unique);
}

function sanitizeLanguageArray(raw: unknown): string[] {
  if (!Array.isArray(raw)) {
    return [];
  }
  const unique = new Set<string>();
  for (const value of raw) {
    if (typeof value !== "string") {
      continue;
    }
    const normalized = value.trim().toLowerCase();
    if (normalized.length > 0 && normalized !== "all") {
      unique.add(normalized);
    }
  }
  return Array.from(unique);
}

function normalizeSupportedRegion(raw: unknown): SupportedRegion {
  if (typeof raw !== "string") {
    return "IN";
  }
  const upper = raw.trim().toUpperCase() as SupportedRegion;
  return SUPPORTED_REGIONS.has(upper) ? upper : "IN";
}

function isValidMediaType(raw: unknown): raw is MediaType {
  return raw === "movie" || raw === "tv";
}

function normalizeIsoTimestamp(raw: unknown): string | null {
  if (typeof raw !== "string" || raw.trim().length === 0) {
    return null;
  }
  const parsedMs = Date.parse(raw);
  if (!Number.isFinite(parsedMs)) {
    return null;
  }
  return new Date(parsedMs).toISOString();
}

/**
 * Pure mapper from a Supabase `public.profiles` row to `UserPreferences`.
 * Returns safe defaults when `row` is `null`.
 */
export function mapProfileRowToUserPreferences(
  row: ProfileTableRow | null,
): UserPreferences {
  if (!row) {
    return DEFAULT_USER_PREFERENCES;
  }

  return {
    preferredGenres: sanitizePositiveIntArray(row.preferred_genres),
    preferredLanguages: sanitizeLanguageArray(row.preferred_languages),
    region: normalizeSupportedRegion(row.region),
    onboardingCompleted: Boolean(row.onboarding_completed),
  };
}

/**
 * Pure mapper from `public.profiles` to `UserRecommendationPreferences`.
 *
 * NOTE: `public.profiles` does not store `enableCollaborativePersonalization`
 * or `discoveryBlendRatio`. Those two values default safely at request time
 * unless explicitly supplied in `requestOverrides` until an additive profile
 * schema migration is authorized.
 */
export function mapProfileRowToRecommendationPreferences(
  row: ProfileTableRow | null,
  requestOverrides?: Partial<
    Pick<
      UserRecommendationPreferences,
      "enableCollaborativePersonalization" | "discoveryBlendRatio"
    >
  >,
): UserRecommendationPreferences {
  const base = mapProfileRowToUserPreferences(row);
  const rawBlend = requestOverrides?.discoveryBlendRatio;
  const discoveryBlendRatio =
    typeof rawBlend === "number" && Number.isFinite(rawBlend)
      ? Math.max(0, Math.min(1, rawBlend))
      : DEFAULT_RECOMMENDATION_BEHAVIOR_PREFERENCES.discoveryBlendRatio;

  return {
    ...base,
    enableCollaborativePersonalization:
      requestOverrides?.enableCollaborativePersonalization ??
      DEFAULT_RECOMMENDATION_BEHAVIOR_PREFERENCES.enableCollaborativePersonalization,
    discoveryBlendRatio,
  };
}

/**
 * Pure mapper from `public.seen_movies` to `SeenMediaEntry`.
 * Returns `null` if required identity, title, feedback, or timestamp fields are malformed.
 * Preserves nullable `overview` / `original_language` without fabricating metadata.
 */
export function mapSeenMovieRowToEntry(
  row: SeenMovieTableRow,
): SeenMediaEntry | null {
  if (!row || typeof row !== "object") {
    return null;
  }
  if (!Number.isInteger(row.tmdb_id) || row.tmdb_id <= 0) {
    return null;
  }
  if (!isValidMediaType(row.media_type)) {
    return null;
  }
  if (typeof row.title !== "string" || row.title.trim().length === 0) {
    return null;
  }
  if (!VALID_FEEDBACK.has(row.feedback)) {
    return null;
  }
  const watchedAt = normalizeIsoTimestamp(row.watched_at);
  if (!watchedAt) {
    return null;
  }

  const normalizedLang =
    typeof row.original_language === "string"
      ? row.original_language.trim().toLowerCase()
      : "";
  const safeVoteAverage =
    typeof row.vote_average === "number" &&
    Number.isFinite(row.vote_average) &&
    row.vote_average >= 0 &&
    row.vote_average <= 10
      ? row.vote_average
      : 0;

  return {
    tmdbId: row.tmdb_id,
    mediaType: row.media_type,
    title: row.title.trim(),
    posterPath: typeof row.poster_path === "string" ? row.poster_path : null,
    genreIds: sanitizePositiveIntArray(row.genre_ids),
    overview: typeof row.overview === "string" ? row.overview : "",
    originalLanguage: normalizedLang,
    voteAverage: safeVoteAverage,
    feedback: row.feedback,
    watchedAt,
  };
}

export function mapSeenMovieRowsToEntries(
  rows: readonly SeenMovieTableRow[],
): SeenMediaEntry[] {
  const entries: SeenMediaEntry[] = [];
  for (const row of rows) {
    const mapped = mapSeenMovieRowToEntry(row);
    if (mapped) {
      entries.push(mapped);
    }
  }
  return entries;
}

/**
 * Pure mapper from `public.watchlist` to `WatchlistEntry`.
 * Returns `null` on malformed required fields.
 */
export function mapWatchlistRowToEntry(
  row: WatchlistTableRow,
): WatchlistEntry | null {
  if (!row || typeof row !== "object") {
    return null;
  }
  if (!Number.isInteger(row.tmdb_id) || row.tmdb_id <= 0) {
    return null;
  }
  if (!isValidMediaType(row.media_type)) {
    return null;
  }
  if (typeof row.title !== "string" || row.title.trim().length === 0) {
    return null;
  }
  const addedAt = normalizeIsoTimestamp(row.added_at);
  if (!addedAt) {
    return null;
  }

  return {
    tmdbId: row.tmdb_id,
    mediaType: row.media_type,
    title: row.title.trim(),
    posterPath: typeof row.poster_path === "string" ? row.poster_path : null,
    genreIds: sanitizePositiveIntArray(row.genre_ids),
    addedAt,
  };
}

export function mapWatchlistRowsToEntries(
  rows: readonly WatchlistTableRow[],
): WatchlistEntry[] {
  const entries: WatchlistEntry[] = [];
  for (const row of rows) {
    const mapped = mapWatchlistRowToEntry(row);
    if (mapped) {
      entries.push(mapped);
    }
  }
  return entries;
}

/**
 * Builds a lookup table of known stored metadata keyed by `${mediaType}:${tmdbId}`
 * from real `seen_movies` and `watchlist` domain entries without inventing fields.
 */
export function buildVectorizableItemLookup(
  seenEntries: readonly SeenMediaEntry[],
  watchlistEntries: readonly WatchlistEntry[],
): Map<string, VectorizableMediaInput> {
  const map = new Map<string, VectorizableMediaInput>();

  for (const w of watchlistEntries) {
    map.set(`${w.mediaType}:${w.tmdbId}`, {
      tmdbId: w.tmdbId,
      mediaType: w.mediaType,
      title: w.title,
      overview: "",
      genreIds: w.genreIds,
      originalLanguage: "",
    });
  }

  // `seen_movies` carries richer stored overview & language when available
  for (const s of seenEntries) {
    map.set(`${s.mediaType}:${s.tmdbId}`, {
      tmdbId: s.tmdbId,
      mediaType: s.mediaType,
      title: s.title,
      overview: s.overview,
      genreIds: s.genreIds,
      originalLanguage: s.originalLanguage,
    });
  }

  return map;
}

/**
 * Pure mapper from a `public.recommendation_events` row to `UserInteractionSignal`.
 *
 * NOTE: `recommendation_events` stores IDs, event types, scores, and timestamps
 * rather than full title/overview/language metadata. Unless an existing stored
 * record is supplied via `itemLookup`, `item` is omitted rather than fabricated.
 */
export function mapRecommendationEventRowToSignal(
  row: RecommendationEventTableRow,
  itemLookup?: ReadonlyMap<string, VectorizableMediaInput>,
): UserInteractionSignal | null {
  if (!row || typeof row !== "object") {
    return null;
  }
  if (!Number.isInteger(row.tmdb_id) || row.tmdb_id <= 0) {
    return null;
  }
  if (!isValidMediaType(row.media_type)) {
    return null;
  }
  if (!VALID_INTERACTION_EVENTS.has(row.event_type)) {
    return null;
  }
  const timestamp = normalizeIsoTimestamp(row.created_at);
  if (!timestamp) {
    return null;
  }

  const compositeKey = `${row.media_type}:${row.tmdb_id}`;
  const matchedItem = itemLookup?.get(compositeKey);

  return matchedItem
    ? {
        tmdbId: row.tmdb_id,
        mediaType: row.media_type,
        eventType: row.event_type,
        timestamp,
        item: matchedItem,
      }
    : {
        tmdbId: row.tmdb_id,
        mediaType: row.media_type,
        eventType: row.event_type,
        timestamp,
      };
}

export function mapRecommendationEventRowsToSignals(
  rows: readonly RecommendationEventTableRow[],
  itemLookup?: ReadonlyMap<string, VectorizableMediaInput>,
): UserInteractionSignal[] {
  const signals: UserInteractionSignal[] = [];
  for (const row of rows) {
    const mapped = mapRecommendationEventRowToSignal(row, itemLookup);
    if (mapped) {
      signals.push(mapped);
    }
  }
  return signals;
}
