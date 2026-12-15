import {
  aggregateInteractionSignals,
  type AggregatedUserInteraction,
  type InteractionWeightOptions,
  seenHistoryToInteractionSignals,
  type UserInteractionSignal,
} from "@/lib/ml/interactions";
import {
  computeVectorL2Norm,
  encodeLanguageSubVector,
  FEATURE_WEIGHTS,
  type FrozenTfIdfVocabulary,
  l2NormalizeSparseVector,
  type VectorizableMediaInput,
  vectorizeMediaItem,
} from "@/lib/ml/vectorizer";
import { encodeGenreSubVector } from "@/lib/tmdb/genre-map";
import type {
  ContentSimilarityBreakdown,
  DiscoveryFilters,
  MediaFeatureVector,
  SeenMediaEntry,
  SparseVector,
  UserPreferences,
  UserTasteProfile,
} from "@/types/media";

export const PROFILE_BLEND_WEIGHTS = {
  explicitPreferences: 0.35,
  historyCentroid: 0.65,
} as const;

export type ColdStartScenario =
  | "no_history_no_prefs"
  | "onboarding_only"
  | "sparse_preferences"
  | "established_preferences";

export interface ContentProfileInput {
  readonly preferences?: Partial<UserPreferences>;
  readonly activeFilters?: Partial<DiscoveryFilters>;
  readonly seenHistory?: readonly SeenMediaEntry[];
  readonly interactionSignals?: readonly UserInteractionSignal[];
  readonly vocabulary: FrozenTfIdfVocabulary | null;
  readonly weightOptions?: InteractionWeightOptions;
}

export interface BuiltContentProfile {
  readonly profile: UserTasteProfile;
  readonly scenario: ColdStartScenario;
  readonly vocabularyAvailable: boolean;
  readonly seenExclusionKeys: ReadonlySet<string>;
  readonly dismissedSuppressionKeys: ReadonlySet<string>;
  readonly positiveInteractions: readonly {
    readonly interaction: AggregatedUserInteraction;
    readonly vector: MediaFeatureVector;
  }[];
  readonly negativeInteractionCount: number;
  readonly neutralConsumedCount: number;
  readonly preferredGenreIds: readonly number[];
  readonly preferredLanguages: readonly string[];
}

export interface ColdStartCandidateSignals {
  readonly preferenceFitScore: number;
  readonly qualitySignal: number;
  readonly popularitySignal: number;
  readonly compositeColdStartRankScore: number;
}

// ------------------------------------------------------------------------------
// Deterministic Sparse Vector Math
// ------------------------------------------------------------------------------

export function dotSparseVectors(a: SparseVector, b: SparseVector): number {
  let sum = 0;
  const keysA = Object.keys(a);
  const keysB = Object.keys(b);

  // Iterate over the smaller sparse vector for efficiency
  const [smaller, other] =
    keysA.length <= keysB.length ? [a, b] : [b, a];

  for (const key of Object.keys(smaller)) {
    if (!Object.hasOwn(other, key)) {
      continue;
    }
    const valA = smaller[key];
    const valB = other[key];
    if (
      typeof valA === "number" &&
      typeof valB === "number" &&
      Number.isFinite(valA) &&
      Number.isFinite(valB)
    ) {
      sum += valA * valB;
    }
  }

  return sum;
}

export function cosineSimilaritySparse(
  a: SparseVector,
  b: SparseVector,
  normA: number = computeVectorL2Norm(a),
  normB: number = computeVectorL2Norm(b),
): number {
  if (normA <= 1e-12 || normB <= 1e-12) {
    return 0;
  }

  const raw = dotSparseVectors(a, b) / (normA * normB);
  if (!Number.isFinite(raw)) {
    return 0;
  }
  return Math.max(-1, Math.min(1, raw));
}

function addWeightedToMap(
  target: Map<string, number>,
  source: SparseVector,
  multiplier: number,
): void {
  if (!Number.isFinite(multiplier) || multiplier === 0) {
    return;
  }

  for (const key of Object.keys(source)) {
    if (!Object.hasOwn(source, key)) {
      continue;
    }
    const val = source[key];
    if (typeof val === "number" && Number.isFinite(val) && val !== 0) {
      target.set(key, (target.get(key) ?? 0) + val * multiplier);
    }
  }
}

function toSortedSparseVector(map: ReadonlyMap<string, number>): SparseVector {
  const entries = Array.from(map.entries())
    .filter(([, v]) => Number.isFinite(v) && Math.abs(v) > 1e-12)
    .sort(([a], [b]) => a.localeCompare(b));
  return Object.fromEntries(entries);
}

// ------------------------------------------------------------------------------
// Explicit Onboarding / Filter Preference Vector (P_hat)
// ------------------------------------------------------------------------------

export function buildExplicitPreferenceVector(
  preferences?: Partial<UserPreferences>,
  activeFilters?: Partial<DiscoveryFilters>,
): {
  readonly vector: SparseVector;
  readonly norm: number;
  readonly genreIds: readonly number[];
  readonly languages: readonly string[];
} {
  const genreSet = new Set<number>();
  for (const id of preferences?.preferredGenres ?? []) {
    if (Number.isInteger(id) && id > 0) {
      genreSet.add(id);
    }
  }
  for (const id of activeFilters?.genreIds ?? []) {
    if (Number.isInteger(id) && id > 0) {
      genreSet.add(id);
    }
  }

  const languageSet = new Set<string>();
  for (const lang of preferences?.preferredLanguages ?? []) {
    const normalized = lang.trim().toLowerCase();
    if (normalized.length > 0 && normalized !== "all") {
      languageSet.add(normalized);
    }
  }
  if (activeFilters?.language && activeFilters.language !== "all") {
    languageSet.add(activeFilters.language.trim().toLowerCase());
  }

  const sortedGenreIds = Array.from(genreSet).sort((a, b) => a - b);
  const sortedLanguages = Array.from(languageSet).sort((a, b) =>
    a.localeCompare(b),
  );

  const combinedMap = new Map<string, number>();

  if (sortedGenreIds.length > 0) {
    const genreSub = encodeGenreSubVector(sortedGenreIds);
    const { vector: normGenre } = l2NormalizeSparseVector(
      new Map(Object.entries(genreSub.combined)),
    );
    addWeightedToMap(combinedMap, normGenre, FEATURE_WEIGHTS.genre);
  }

  if (sortedLanguages.length > 0) {
    const rawLangMap = new Map<string, number>();
    for (const code of sortedLanguages) {
      const langSub = encodeLanguageSubVector(code);
      for (const key of Object.keys(langSub.dimensions)) {
        rawLangMap.set(key, 1);
      }
    }
    const { vector: normLang } = l2NormalizeSparseVector(rawLangMap);
    addWeightedToMap(combinedMap, normLang, FEATURE_WEIGHTS.language);
  }

  const { vector, l2Norm } = l2NormalizeSparseVector(combinedMap);

  return {
    vector,
    norm: l2Norm,
    genreIds: sortedGenreIds,
    languages: sortedLanguages,
  };
}

// ------------------------------------------------------------------------------
// User Content-Preference Profile Builder
// ------------------------------------------------------------------------------

export function classifyColdStartScenario(
  hasExplicitPreferences: boolean,
  preferenceSignalCount: number,
): ColdStartScenario {
  if (preferenceSignalCount === 0 && !hasExplicitPreferences) {
    return "no_history_no_prefs";
  }
  if (preferenceSignalCount === 0 && hasExplicitPreferences) {
    return "onboarding_only";
  }
  if (preferenceSignalCount > 0 && preferenceSignalCount <= 4) {
    return "sparse_preferences";
  }
  return "established_preferences";
}

/**
 * Builds a deterministic user content-preference profile separated strictly from
 * consumption history (`mark_seen` carries 0.00 preference weight while populating
 * `seenExclusionKeys`). When `vocabulary` is `null`, falls back cleanly to a
 * Genre (70/30) + Language-only profile without inventing a text vocabulary.
 */
export function buildUserContentProfile(
  input: ContentProfileInput,
): BuiltContentProfile {
  const {
    preferences,
    activeFilters,
    seenHistory = [],
    interactionSignals = [],
    vocabulary,
    weightOptions,
  } = input;

  const explicit = buildExplicitPreferenceVector(preferences, activeFilters);

  const allSignals: UserInteractionSignal[] = [
    ...seenHistoryToInteractionSignals(seenHistory),
    ...interactionSignals,
  ];

  const aggregated = aggregateInteractionSignals(allSignals, weightOptions);

  const historyMap = new Map<string, number>();
  const negativeMap = new Map<string, number>();
  const positiveInteractions: {
    readonly interaction: AggregatedUserInteraction;
    readonly vector: MediaFeatureVector;
  }[] = [];

  let totalAbsWeight = 0;
  let totalNegativeAbsWeight = 0;
  let negativeInteractionCount = 0;
  let neutralConsumedCount = 0;
  let preferenceSignalCount = 0;

  for (const interaction of aggregated.interactions) {
    if (interaction.isConsumed && interaction.preferenceWeight === 0) {
      neutralConsumedCount++;
    }

    if (interaction.preferenceWeight === 0 || !interaction.item) {
      continue;
    }

    preferenceSignalCount++;
    const itemVector = vectorizeMediaItem(interaction.item, vocabulary);

    addWeightedToMap(
      historyMap,
      itemVector.denseOrSparseCombined,
      interaction.preferenceWeight,
    );
    totalAbsWeight += Math.abs(interaction.preferenceWeight);

    if (interaction.preferenceWeight > 0) {
      positiveInteractions.push({ interaction, vector: itemVector });
    } else {
      negativeInteractionCount++;
      addWeightedToMap(
        negativeMap,
        itemVector.denseOrSparseCombined,
        Math.abs(interaction.preferenceWeight),
      );
      totalNegativeAbsWeight += Math.abs(interaction.preferenceWeight);
    }
  }

  const normalizedHistoryMap = new Map<string, number>();
  if (totalAbsWeight > 0) {
    for (const [key, val] of historyMap.entries()) {
      normalizedHistoryMap.set(key, val / totalAbsWeight);
    }
  }

  const normalizedNegativeMap = new Map<string, number>();
  if (totalNegativeAbsWeight > 0) {
    for (const [key, val] of negativeMap.entries()) {
      normalizedNegativeMap.set(key, val / totalNegativeAbsWeight);
    }
  }

  const implicitHistoryCentroid = toSortedSparseVector(normalizedHistoryMap);
  const negativeHistoryCentroid = toSortedSparseVector(normalizedNegativeMap);
  const hasExplicitPreferences = explicit.norm > 1e-12;
  const hasPositiveHistory = positiveInteractions.length > 0;
  const hasHistoryCentroid =
    computeVectorL2Norm(implicitHistoryCentroid) > 1e-12;

  const combinedMap = new Map<string, number>();

  if (hasExplicitPreferences && hasHistoryCentroid) {
    addWeightedToMap(
      combinedMap,
      explicit.vector,
      PROFILE_BLEND_WEIGHTS.explicitPreferences,
    );
    addWeightedToMap(
      combinedMap,
      implicitHistoryCentroid,
      PROFILE_BLEND_WEIGHTS.historyCentroid,
    );
  } else if (hasHistoryCentroid) {
    addWeightedToMap(combinedMap, implicitHistoryCentroid, 1);
  } else if (hasExplicitPreferences) {
    addWeightedToMap(combinedMap, explicit.vector, 1);
  }

  let combinedVector = toSortedSparseVector(combinedMap);
  let combinedNorm = computeVectorL2Norm(combinedVector);

  // Zero-norm cancellation safeguard: if positive and negative history canceled out,
  // retain explicit onboarding/filter preferences when available.
  if (combinedNorm <= 1e-12 && hasExplicitPreferences) {
    combinedVector = explicit.vector;
    combinedNorm = explicit.norm;
  }

  const scenario = classifyColdStartScenario(
    hasExplicitPreferences,
    preferenceSignalCount,
  );

  const profile: UserTasteProfile = {
    explicitPreferenceVector: explicit.vector,
    implicitHistoryCentroid,
    negativeHistoryCentroid,
    combinedVector,
    combinedNorm,
    hasExplicitPreferences,
    hasPositiveHistory,
    isColdStart:
      scenario === "no_history_no_prefs" || scenario === "onboarding_only",
  };

  return {
    profile,
    scenario,
    vocabularyAvailable: vocabulary !== null,
    seenExclusionKeys: aggregated.seenExclusionKeys,
    dismissedSuppressionKeys: aggregated.dismissedSuppressionKeys,
    positiveInteractions,
    negativeInteractionCount,
    neutralConsumedCount,
    preferredGenreIds: explicit.genreIds,
    preferredLanguages: explicit.languages,
  };
}

// ------------------------------------------------------------------------------
// Content & Cold-Start Similarity Scoring Helpers
// ------------------------------------------------------------------------------

function filterVectorByPrefix(
  vector: SparseVector,
  prefixes: readonly string[],
): SparseVector {
  const entries: [string, number][] = [];
  for (const key of Object.keys(vector)) {
    if (!Object.hasOwn(vector, key)) {
      continue;
    }
    if (prefixes.some((p) => key.startsWith(p))) {
      const value = vector[key];
      if (typeof value === "number" && Number.isFinite(value)) {
        entries.push([key, value]);
      }
    }
  }
  return Object.fromEntries(entries);
}

/**
 * Computes separated sub-space cosine similarities (`genreSimilarity`,
 * `tfidfSimilarity`, `languageMatch`, and `combinedContentSimilarity`) between
 * a `UserTasteProfile` and a candidate `MediaFeatureVector`.
 */
export function scoreContentCandidate(
  profile: UserTasteProfile,
  candidateVector: MediaFeatureVector,
): ContentSimilarityBreakdown {
  if (profile.combinedNorm <= 1e-12 || candidateVector.l2Norm <= 1e-12) {
    return {
      genreSimilarity: 0,
      tfidfSimilarity: 0,
      languageMatch: 0,
      combinedContentSimilarity: 0,
    };
  }

  const combinedContentSimilarity = cosineSimilaritySparse(
    profile.combinedVector,
    candidateVector.denseOrSparseCombined,
    profile.combinedNorm,
    candidateVector.l2Norm,
  );

  const profileGenre = filterVectorByPrefix(profile.combinedVector, [
    "genre:",
    "canon:",
  ]);
  const candGenre = filterVectorByPrefix(
    candidateVector.denseOrSparseCombined,
    ["genre:", "canon:"],
  );
  const genreSimilarity = cosineSimilaritySparse(profileGenre, candGenre);

  const profileText = filterVectorByPrefix(profile.combinedVector, ["text:"]);
  const candText = filterVectorByPrefix(
    candidateVector.denseOrSparseCombined,
    ["text:"],
  );
  const tfidfSimilarity = cosineSimilaritySparse(profileText, candText);

  const profileLang = filterVectorByPrefix(profile.combinedVector, ["lang:"]);
  const candLang = filterVectorByPrefix(
    candidateVector.denseOrSparseCombined,
    ["lang:"],
  );
  const languageMatch = cosineSimilaritySparse(profileLang, candLang);

  return {
    genreSimilarity,
    tfidfSimilarity,
    languageMatch,
    combinedContentSimilarity,
  };
}

/**
 * Validation-verified Bayesian weighted-rating shrinkage prior (`cinemind-qual-v1`):
 *   WR = (v / (v + m)) * R + (m / (v + m)) * C
 * - `referenceMeanRating` (C): 6.0964 (global TMDB mean across 50,488 catalog records)
 * - `dampingVotes` (m): 250 (eliminates 1-2 vote 10.0 outliers cleanly)
 */
export const BAYESIAN_QUALITY_PRIOR = {
  version: "cinemind-qual-v1",
  referenceMeanRating: 6.0964,
  dampingVotes: 250,
  maxRating: 10,
} as const;

/**
 * Computes normalized `[0, 1]` Bayesian shrunk rating quality while guarding against
 * missing/zero vote counts, invalid ratings, and division by zero.
 */
export function computeBayesianQualitySignal(
  voteAverage: number | null | undefined,
  voteCount?: number | null,
): number {
  const { referenceMeanRating, dampingVotes, maxRating } = BAYESIAN_QUALITY_PRIOR;
  const safeRating =
    typeof voteAverage === "number" && Number.isFinite(voteAverage)
      ? Math.max(0, Math.min(maxRating, voteAverage))
      : referenceMeanRating;

  const safeVotes =
    typeof voteCount === "number" && Number.isFinite(voteCount) && voteCount > 0
      ? voteCount
      : 0;

  const weightedRating =
    (safeVotes / (safeVotes + dampingVotes)) * safeRating +
    (dampingVotes / (safeVotes + dampingVotes)) * referenceMeanRating;

  return Math.max(0, Math.min(1, weightedRating / maxRating));
}

/**
 * Computes separated, non-probability cold-start ranking signals.
 * Keeps Bayesian quality and popularity strictly decoupled from user preference similarity.
 */
export function computeColdStartCandidateSignals(
  builtProfile: BuiltContentProfile,
  candidate: VectorizableMediaInput & {
    readonly voteAverage: number;
    readonly voteCount?: number | null;
    readonly popularity: number;
  },
  maxCorpusPopularity: number,
): ColdStartCandidateSignals {
  const candidateVector = vectorizeMediaItem(
    candidate,
    null, // Cold-start helper uses lightweight Genre/Language fit when checking onboarding
  );

  const similarity = scoreContentCandidate(
    builtProfile.profile,
    candidateVector,
  );

  const preferenceFitScore = builtProfile.profile.hasExplicitPreferences
    ? Math.max(0, (similarity.combinedContentSimilarity + 1) / 2)
    : 0;

  const qualitySignal = computeBayesianQualitySignal(
    candidate.voteAverage,
    candidate.voteCount,
  );

  const safePop = Math.max(
    0,
    Number.isFinite(candidate.popularity) ? candidate.popularity : 0,
  );
  const popularitySignal =
    maxCorpusPopularity > 0
      ? Math.min(1, Math.log1p(safePop) / Math.log1p(maxCorpusPopularity))
      : 0;

  const compositeColdStartRankScore = builtProfile.profile.hasExplicitPreferences
    ? 0.7 * preferenceFitScore + 0.25 * qualitySignal + 0.05 * popularitySignal
    : 0.75 * qualitySignal + 0.25 * popularitySignal;

  return {
    preferenceFitScore,
    qualitySignal,
    popularitySignal,
    compositeColdStartRankScore,
  };
}
