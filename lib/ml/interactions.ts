import type { VectorizableMediaInput } from "@/lib/ml/vectorizer";
import type {
  MediaType,
  RecommendationInteractionType,
  SeenMediaEntry,
  WatchlistEntry,
} from "@/types/media";

/**
 * Approved CineMind interaction preference weights.
 * Centralized single source of truth across ML scoring and evaluation.
 *
 * - `mark_seen` is consumption-only (0.00 preference; drives seen exclusion).
 * - `click`, `trailer_play`, `impression`, `watchlist_remove` are neutral (0.00).
 * - `watchlist_add` (+0.35) and `dismiss` (-0.30) are weak intent/suppression signals.
 */
export const DEFAULT_INTERACTION_WEIGHTS: Readonly<
  Record<RecommendationInteractionType, number>
> = {
  like: 1.5,
  dislike: -1.2,
  mark_seen: 0.0,
  watchlist_add: 0.35,
  watchlist_remove: 0.0,
  trailer_play: 0.0,
  click: 0.0,
  impression: 0.0,
  dismiss: -0.3,
} as const;

export interface InteractionWeightOptions {
  readonly includeWatchlistIntent?: boolean;
  readonly watchlistIntentWeight?: number;
  readonly includeDismissPenalty?: boolean;
  readonly dismissPenaltyWeight?: number;
}

export interface UserInteractionSignal {
  readonly tmdbId: number;
  readonly mediaType: MediaType;
  readonly eventType: RecommendationInteractionType;
  readonly timestamp: string;
  readonly item?: VectorizableMediaInput;
}

export interface AggregatedUserInteraction {
  readonly compositeKey: string;
  readonly tmdbId: number;
  readonly mediaType: MediaType;
  readonly dominantEventType: RecommendationInteractionType;
  readonly preferenceWeight: number;
  readonly latestTimestamp: string;
  readonly isConsumed: boolean;
  readonly isDismissed: boolean;
  readonly isWatchlisted: boolean;
  readonly isBprPositiveEligible: boolean;
  readonly item?: VectorizableMediaInput;
}

export interface AggregatedInteractionSummary {
  readonly interactions: readonly AggregatedUserInteraction[];
  readonly seenExclusionKeys: ReadonlySet<string>;
  readonly dismissedSuppressionKeys: ReadonlySet<string>;
  readonly invalidEventCount: number;
  readonly duplicateEventsCollapsed: number;
}

const VALID_EVENT_TYPES = new Set<RecommendationInteractionType>([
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

function isValidMediaType(value: unknown): value is MediaType {
  return value === "movie" || value === "tv";
}

function isValidEventType(
  value: unknown,
): value is RecommendationInteractionType {
  return (
    typeof value === "string" &&
    VALID_EVENT_TYPES.has(value as RecommendationInteractionType)
  );
}

function parseTimestampMs(timestamp: string): number | null {
  if (typeof timestamp !== "string" || timestamp.trim().length === 0) {
    return null;
  }
  const ms = Date.parse(timestamp);
  return Number.isFinite(ms) ? ms : null;
}

/**
 * Resolves the effective preference weight for an interaction type.
 * Consumption (`mark_seen`), telemetry (`click`, `trailer_play`, `impression`),
 * and `watchlist_remove` remain strictly 0.00.
 */
export function getInteractionPreferenceWeight(
  eventType: RecommendationInteractionType,
  options: InteractionWeightOptions = {},
): number {
  if (eventType === "like") {
    return DEFAULT_INTERACTION_WEIGHTS.like;
  }
  if (eventType === "dislike") {
    return DEFAULT_INTERACTION_WEIGHTS.dislike;
  }
  if (eventType === "watchlist_add") {
    if (options.includeWatchlistIntent === false) {
      return 0.0;
    }
    const custom = options.watchlistIntentWeight;
    if (typeof custom === "number" && Number.isFinite(custom) && custom >= 0) {
      return Math.min(1.0, custom);
    }
    return DEFAULT_INTERACTION_WEIGHTS.watchlist_add;
  }
  if (eventType === "dismiss") {
    if (options.includeDismissPenalty === false) {
      return 0.0;
    }
    const custom = options.dismissPenaltyWeight;
    if (typeof custom === "number" && Number.isFinite(custom) && custom <= 0) {
      return Math.max(-0.8, custom);
    }
    return DEFAULT_INTERACTION_WEIGHTS.dismiss;
  }

  return 0.0;
}

/**
 * Only explicit `like` signals are eligible as positive BPR training targets
 * from CineMind interaction events. Watchlist adds, clicks, trailer plays,
 * impressions, and neutral `mark_seen` are NEVER fabricated into BPR positives.
 */
export function isBprPositiveEventType(
  eventType: RecommendationInteractionType,
): boolean {
  return eventType === "like";
}

/**
 * Converts persistent `seen_movies` records into typed interaction signals,
 * preserving consumption (`mark_seen`) separately from explicit `like`/`dislike`.
 */
export function seenHistoryToInteractionSignals(
  seenHistory: readonly SeenMediaEntry[],
): readonly UserInteractionSignal[] {
  return seenHistory.map((entry) => {
    const eventType: RecommendationInteractionType =
      entry.feedback === "like"
        ? "like"
        : entry.feedback === "dislike"
          ? "dislike"
          : "mark_seen";

    return {
      tmdbId: entry.tmdbId,
      mediaType: entry.mediaType,
      eventType,
      timestamp: entry.watchedAt,
      item: {
        tmdbId: entry.tmdbId,
        mediaType: entry.mediaType,
        title: entry.title,
        overview: entry.overview,
        genreIds: entry.genreIds,
        originalLanguage: entry.originalLanguage,
      },
    };
  });
}

/**
 * Converts watchlist queue entries into optional `watchlist_add` intent signals.
 */
export function watchlistToInteractionSignals(
  watchlist: readonly WatchlistEntry[],
): readonly UserInteractionSignal[] {
  return watchlist.map((entry) => ({
    tmdbId: entry.tmdbId,
    mediaType: entry.mediaType,
    eventType: "watchlist_add",
    timestamp: entry.addedAt,
    item: {
      tmdbId: entry.tmdbId,
      mediaType: entry.mediaType,
      title: entry.title,
      overview: "",
      genreIds: entry.genreIds,
      originalLanguage: "",
    },
  }));
}

function eventTieBreakPriority(eventType: RecommendationInteractionType): number {
  switch (eventType) {
    case "like":
      return 6;
    case "dislike":
      return 5;
    case "mark_seen":
      return 4;
    case "watchlist_remove":
      return 3;
    case "watchlist_add":
      return 2;
    case "dismiss":
      return 1;
    default:
      return 0;
  }
}

interface MutableItemInteractionState {
  tmdbId: number;
  mediaType: MediaType;
  latestTimestampMs: number;
  latestTimestamp: string;
  explicitPreferenceEvent: "like" | "dislike" | "mark_seen" | null;
  isConsumed: boolean;
  isWatchlisted: boolean;
  isDismissed: boolean;
  item?: VectorizableMediaInput;
  rawEventCount: number;
}

/**
 * Deterministically aggregates raw user interaction signals chronologically,
 * independent of input array ordering:
 * - Preserves timestamps & resolves duplicates/conflicts chronologically.
 * - Keeps consumption (`isConsumed` / `seenExclusionKeys`) independent of preference weight.
 * - Cancels `watchlist_add` cleanly on subsequent `watchlist_remove` without negative weight.
 * - Ignores invalid or unsupported events safely without throwing.
 */
export function aggregateInteractionSignals(
  signals: readonly UserInteractionSignal[],
  options: InteractionWeightOptions = {},
): AggregatedInteractionSummary {
  let invalidEventCount = 0;

  interface ValidatedSignal {
    readonly signal: UserInteractionSignal;
    readonly timestampMs: number;
    readonly compositeKey: string;
  }

  const validSignals: ValidatedSignal[] = [];

  for (const signal of signals) {
    if (
      !signal ||
      !Number.isInteger(signal.tmdbId) ||
      signal.tmdbId <= 0 ||
      !isValidMediaType(signal.mediaType) ||
      !isValidEventType(signal.eventType)
    ) {
      invalidEventCount++;
      continue;
    }

    const timestampMs = parseTimestampMs(signal.timestamp);
    if (timestampMs === null) {
      invalidEventCount++;
      continue;
    }

    validSignals.push({
      signal,
      timestampMs,
      compositeKey: `${signal.mediaType}:${signal.tmdbId}`,
    });
  }

  // Deterministic chronological sort independent of caller array order
  validSignals.sort((a, b) => {
    if (a.timestampMs !== b.timestampMs) {
      return a.timestampMs - b.timestampMs;
    }
    const keyCmp = a.compositeKey.localeCompare(b.compositeKey);
    if (keyCmp !== 0) {
      return keyCmp;
    }
    return (
      eventTieBreakPriority(a.signal.eventType) -
      eventTieBreakPriority(b.signal.eventType)
    );
  });

  const stateByKey = new Map<string, MutableItemInteractionState>();

  for (const { signal, timestampMs, compositeKey } of validSignals) {
    let state = stateByKey.get(compositeKey);
    if (!state) {
      state = {
        tmdbId: signal.tmdbId,
        mediaType: signal.mediaType,
        latestTimestampMs: timestampMs,
        latestTimestamp: signal.timestamp,
        explicitPreferenceEvent: null,
        isConsumed: false,
        isWatchlisted: false,
        isDismissed: false,
        item: signal.item,
        rawEventCount: 0,
      };
      stateByKey.set(compositeKey, state);
    }

    state.rawEventCount++;
    if (timestampMs >= state.latestTimestampMs) {
      state.latestTimestampMs = timestampMs;
      state.latestTimestamp = signal.timestamp;
    }
    if (signal.item) {
      state.item = signal.item;
    }

    switch (signal.eventType) {
      case "like":
        state.explicitPreferenceEvent = "like";
        state.isConsumed = true;
        state.isDismissed = false;
        break;
      case "dislike":
        state.explicitPreferenceEvent = "dislike";
        state.isConsumed = true;
        break;
      case "mark_seen":
        state.explicitPreferenceEvent = "mark_seen";
        state.isConsumed = true;
        break;
      case "watchlist_add":
        state.isWatchlisted = true;
        state.isDismissed = false;
        break;
      case "watchlist_remove":
        state.isWatchlisted = false;
        break;
      case "dismiss":
        state.isDismissed = true;
        break;
      case "impression":
      case "click":
      case "trailer_play":
        // Telemetry signals do not alter preference, consumption, or dismissal.
        break;
    }
  }

  let duplicateEventsCollapsed = 0;
  const interactions: AggregatedUserInteraction[] = [];
  const seenExclusionKeys = new Set<string>();
  const dismissedSuppressionKeys = new Set<string>();

  const sortedKeys = Array.from(stateByKey.keys()).sort((a, b) =>
    a.localeCompare(b),
  );

  for (const compositeKey of sortedKeys) {
    const state = stateByKey.get(compositeKey)!;
    if (state.rawEventCount > 1) {
      duplicateEventsCollapsed += state.rawEventCount - 1;
    }

    if (state.isConsumed) {
      seenExclusionKeys.add(compositeKey);
    }
    if (state.isDismissed && !state.isConsumed) {
      dismissedSuppressionKeys.add(compositeKey);
    }

    let dominantEventType: RecommendationInteractionType = "impression";
    let preferenceWeight = 0.0;

    if (state.explicitPreferenceEvent === "like") {
      dominantEventType = "like";
      preferenceWeight = getInteractionPreferenceWeight("like", options);
    } else if (state.explicitPreferenceEvent === "dislike") {
      dominantEventType = "dislike";
      preferenceWeight = getInteractionPreferenceWeight("dislike", options);
    } else if (state.explicitPreferenceEvent === "mark_seen") {
      dominantEventType = "mark_seen";
      preferenceWeight = 0.0;
    } else if (state.isDismissed) {
      dominantEventType = "dismiss";
      preferenceWeight = getInteractionPreferenceWeight("dismiss", options);
    } else if (state.isWatchlisted) {
      dominantEventType = "watchlist_add";
      preferenceWeight = getInteractionPreferenceWeight(
        "watchlist_add",
        options,
      );
    }

    interactions.push({
      compositeKey,
      tmdbId: state.tmdbId,
      mediaType: state.mediaType,
      dominantEventType,
      preferenceWeight,
      latestTimestamp: state.latestTimestamp,
      isConsumed: state.isConsumed,
      isDismissed: state.isDismissed,
      isWatchlisted: state.isWatchlisted,
      isBprPositiveEligible: isBprPositiveEventType(dominantEventType),
      item: state.item,
    });
  }

  return {
    interactions,
    seenExclusionKeys,
    dismissedSuppressionKeys,
    invalidEventCount,
    duplicateEventsCollapsed,
  };
}
