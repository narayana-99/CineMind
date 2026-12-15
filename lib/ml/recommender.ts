import {
  type CollaborativeFoldInMethod,
  type CollaborativeFoldInResult,
  type CollaborativeItemFactorStore,
  computeRegularizedOptimizedFoldIn,
  computeWeightedAverageFoldIn,
  scoreCandidateCollaborative,
} from "@/lib/ml/collaborative";
import { buildContentRecommendationExplanation } from "@/lib/ml/explainer";
import { type UserInteractionSignal } from "@/lib/ml/interactions";
import {
  buildUserContentProfile,
  type BuiltContentProfile,
  type ColdStartScenario,
  computeColdStartCandidateSignals,
  scoreContentCandidate,
} from "@/lib/ml/scoring";
import {
  type FrozenTfIdfVocabulary,
  vectorizeMediaItem,
} from "@/lib/ml/vectorizer";
import { resolveGenresForMediaType } from "@/lib/tmdb/genre-map";
import type {
  CollaborativeFilteringScore,
  DiscoveryFilters,
  GenreOption,
  HybridScoringMode,
  MatchContributionBreakdown,
  MediaFeatureVector,
  MediaItem,
  MlComponentScores,
  RecommendationReason,
  RecommendedMediaItem,
  RecommendResponsePayload,
  SeenMediaEntry,
  UserPreferences,
} from "@/types/media";

export const RANKING_WEIGHTS_VERSION = "cinemind-rank-v1" as const;
export const DEFAULT_MAX_CANDIDATES = 120;
export const HARD_MAX_CANDIDATES = 250;
export const DEFAULT_PAGE_SIZE = 20;
export const MAX_PAGE_SIZE = 100;

export interface RankingWeightsConfig {
  readonly version: string;
  readonly hybridWithCf: {
    readonly content: number;
    readonly collaborative: number;
    readonly quality: number;
  };
  readonly contentOnly: {
    readonly content: number;
    readonly quality: number;
  };
  readonly dismissPenalty: number;
}

export const DEFAULT_RANKING_WEIGHTS: RankingWeightsConfig = {
  version: RANKING_WEIGHTS_VERSION,
  hybridWithCf: {
    content: 0.5,
    collaborative: 0.35,
    quality: 0.15,
  },
  contentOnly: {
    content: 0.85,
    quality: 0.15,
  },
  dismissPenalty: 0.08,
};

export type ArtifactAvailabilityStatus =
  | "loaded"
  | "unavailable"
  | "rejected";

export type FallbackReasonCode =
  | "none"
  | "cold_start_no_preferences"
  | "cold_start_onboarding_only"
  | "artifact_unavailable"
  | "artifact_rejected"
  | "collaborative_disabled"
  | "insufficient_collaborative_history"
  | "null_tfidf_vocabulary";

export interface CandidateRetrievalOptions {
  readonly excludeSeen?: boolean;
  readonly excludeDismissed?: boolean;
  readonly maxCandidates?: number;
  readonly enforceGenreFilter?: boolean;
  /**
   * Enforces all active DiscoveryFilters facets (`mediaType`, `genreIds`,
   * `language`, `yearFrom`, `yearTo`, `minRating`) on retrieved candidates.
   */
  readonly enforceActiveFilters?: boolean;
}

export interface StageARetrievalResult {
  readonly candidates: readonly MediaItem[];
  readonly excludedSeenCount: number;
  readonly excludedDismissedCount: number;
  readonly duplicateCount: number;
  readonly invalidCandidateCount: number;
  readonly truncatedCount: number;
}

export interface HybridRecommendInput {
  readonly candidates: readonly MediaItem[];
  readonly preferences?: Partial<UserPreferences>;
  readonly activeFilters?: Partial<DiscoveryFilters>;
  readonly seenHistory?: readonly SeenMediaEntry[];
  readonly interactionSignals?: readonly UserInteractionSignal[];
  readonly vocabulary: FrozenTfIdfVocabulary | null;
  readonly itemFactorStore: CollaborativeItemFactorStore | null;
  readonly artifactStatus: ArtifactAvailabilityStatus;
  readonly artifactVersionTag?: string | null;
  readonly artifactTrained?: boolean;
  readonly enableCollaborative?: boolean;
  readonly foldInMethod?: Exclude<CollaborativeFoldInMethod, "none">;
  readonly rankingWeights?: RankingWeightsConfig;
  readonly retrievalOptions?: CandidateRetrievalOptions;
  readonly catalogGenres?: readonly GenreOption[];
  readonly page?: number;
  readonly pageSize?: number;
}

export interface PaginationMetadata {
  readonly page: number;
  readonly pageSize: number;
  readonly totalItems: number;
  readonly totalPages: number;
}

export interface HybridRecommendationResult extends RecommendResponsePayload {
  readonly pagination: PaginationMetadata;
  readonly coldStartScenario: ColdStartScenario;
  readonly artifactStatus: ArtifactAvailabilityStatus;
  readonly modelTrained: boolean;
  readonly usedTextVocabulary: boolean;
  readonly fallbackReasons: readonly FallbackReasonCode[];
  readonly excludedDismissedCount: number;
  readonly invalidCandidateCount: number;
  readonly rankingWeightsVersion: string;
}

export class RecommenderValidationError extends Error {
  public readonly code = "RECOMMENDER_INVALID_INPUT";

  public constructor(message: string) {
    super(message);
    this.name = "RecommenderValidationError";
  }
}

// ------------------------------------------------------------------------------
// Validation Helpers
// ------------------------------------------------------------------------------

function isValidCandidate(item: MediaItem): boolean {
  if (!item || typeof item !== "object") {
    return false;
  }
  if (!Number.isInteger(item.tmdbId) || item.tmdbId <= 0) {
    return false;
  }
  if (item.mediaType !== "movie" && item.mediaType !== "tv") {
    return false;
  }
  if (typeof item.title !== "string" || item.title.trim().length === 0) {
    return false;
  }
  if (!Array.isArray(item.genreIds)) {
    return false;
  }
  if (
    typeof item.voteAverage !== "number" ||
    !Number.isFinite(item.voteAverage) ||
    typeof item.popularity !== "number" ||
    !Number.isFinite(item.popularity)
  ) {
    return false;
  }
  return true;
}

function validateRankingWeights(weights: RankingWeightsConfig): void {
  const cfSum =
    weights.hybridWithCf.content +
    weights.hybridWithCf.collaborative +
    weights.hybridWithCf.quality;
  const cbSum = weights.contentOnly.content + weights.contentOnly.quality;

  if (
    weights.hybridWithCf.content < 0 ||
    weights.hybridWithCf.collaborative < 0 ||
    weights.hybridWithCf.quality < 0 ||
    Math.abs(cfSum - 1) > 1e-6
  ) {
    throw new RecommenderValidationError(
      "Invalid hybridWithCf ranking weights: must be non-negative and sum to 1.0.",
    );
  }

  if (
    weights.contentOnly.content < 0 ||
    weights.contentOnly.quality < 0 ||
    Math.abs(cbSum - 1) > 1e-6
  ) {
    throw new RecommenderValidationError(
      "Invalid contentOnly ranking weights: must be non-negative and sum to 1.0.",
    );
  }

  if (
    !Number.isFinite(weights.dismissPenalty) ||
    weights.dismissPenalty < 0 ||
    weights.dismissPenalty > 0.5
  ) {
    throw new RecommenderValidationError(
      "Invalid dismissPenalty: expected a finite number in [0, 0.5].",
    );
  }
}

export function validateRecommenderPagination(
  page: number,
  pageSize: number,
): { readonly page: number; readonly pageSize: number } {
  if (!Number.isInteger(page) || page < 1) {
    throw new RecommenderValidationError(
      `Invalid page "${page}": expected an integer >= 1.`,
    );
  }
  if (!Number.isInteger(pageSize) || pageSize < 1 || pageSize > MAX_PAGE_SIZE) {
    throw new RecommenderValidationError(
      `Invalid pageSize "${pageSize}": expected an integer between 1 and ${MAX_PAGE_SIZE}.`,
    );
  }
  return { page, pageSize };
}

// ------------------------------------------------------------------------------
// Stage A — Deterministic Candidate Retrieval & Filtering
// ------------------------------------------------------------------------------

function matchesResolvedGenreFilter(
  candidate: MediaItem,
  filters: Partial<DiscoveryFilters>,
): boolean {
  if (!filters.genreIds || filters.genreIds.length === 0) {
    return true;
  }

  const mode = filters.genreMode ?? "or";
  const resolved = resolveGenresForMediaType(
    filters.genreIds,
    filters.mediaType ?? "all",
    mode,
  );
  const endpointResolved =
    candidate.mediaType === "movie" ? resolved.movie : resolved.tv;

  if (!endpointResolved || endpointResolved.mappedIds.length === 0) {
    return false;
  }

  const candidateGenres = new Set(candidate.genreIds);
  if (mode === "and") {
    // Preserve cross-media compound expansion semantics (e.g., TV 10765 -> Movie 878|14)
    if (
      filters.genreIds.length === 1 &&
      endpointResolved.exactIds.length === 0 &&
      endpointResolved.mappedIds.length > 1
    ) {
      return endpointResolved.mappedIds.some((id) => candidateGenres.has(id));
    }
    return endpointResolved.mappedIds.every((id) => candidateGenres.has(id));
  }

  return endpointResolved.mappedIds.some((id) => candidateGenres.has(id));
}

export function matchesActiveDiscoveryFilters(
  candidate: MediaItem,
  filters: Partial<DiscoveryFilters>,
): boolean {
  if (
    filters.mediaType &&
    filters.mediaType !== "all" &&
    candidate.mediaType !== filters.mediaType
  ) {
    return false;
  }

  if (!matchesResolvedGenreFilter(candidate, filters)) {
    return false;
  }

  if (filters.language && filters.language !== "all") {
    const targetLang = filters.language.trim().toLowerCase();
    const candLang = candidate.originalLanguage.trim().toLowerCase();
    if (candLang !== targetLang) {
      return false;
    }
  }

  const hasYearFrom =
    typeof filters.yearFrom === "number" && Number.isFinite(filters.yearFrom);
  const hasYearTo =
    typeof filters.yearTo === "number" && Number.isFinite(filters.yearTo);

  if (hasYearFrom || hasYearTo) {
    if (
      candidate.releaseYear === null ||
      !Number.isInteger(candidate.releaseYear)
    ) {
      return false;
    }
    if (hasYearFrom && candidate.releaseYear < filters.yearFrom!) {
      return false;
    }
    if (hasYearTo && candidate.releaseYear > filters.yearTo!) {
      return false;
    }
  }

  if (
    typeof filters.minRating === "number" &&
    Number.isFinite(filters.minRating)
  ) {
    if (
      typeof candidate.voteAverage !== "number" ||
      !Number.isFinite(candidate.voteAverage) ||
      candidate.voteAverage < filters.minRating
    ) {
      return false;
    }
  }

  return true;
}

/**
 * Stage A deterministic candidate retrieval:
 * - Validates candidate structure
 * - Deduplicates by composite identity (`mediaType:tmdbId`)
 * - Excludes seen titles (`seenExclusionKeys`) independently of preference weights
 * - Optionally excludes or preserves dismissed items separately
 * - Optionally enforces cross-media genre mapping
 * - Enforces bounded candidate pool size
 */
export function retrieveStageACandidates(
  rawCandidates: readonly MediaItem[],
  builtProfile: BuiltContentProfile,
  activeFilters?: Partial<DiscoveryFilters>,
  options: CandidateRetrievalOptions = {},
): StageARetrievalResult {
  const excludeSeen = options.excludeSeen ?? true;
  const excludeDismissed = options.excludeDismissed ?? false;
  const maxCandidates = Math.min(
    HARD_MAX_CANDIDATES,
    Math.max(1, Math.floor(options.maxCandidates ?? DEFAULT_MAX_CANDIDATES)),
  );

  const seenCompositeKeys = new Set<string>();
  const accepted: MediaItem[] = [];
  let excludedSeenCount = 0;
  let excludedDismissedCount = 0;
  let duplicateCount = 0;
  let invalidCandidateCount = 0;
  let truncatedCount = 0;

  for (const candidate of rawCandidates) {
    if (!isValidCandidate(candidate)) {
      invalidCandidateCount++;
      continue;
    }

    const compositeKey = `${candidate.mediaType}:${candidate.tmdbId}`;
    if (seenCompositeKeys.has(compositeKey)) {
      duplicateCount++;
      continue;
    }
    seenCompositeKeys.add(compositeKey);

    if (excludeSeen && builtProfile.seenExclusionKeys.has(compositeKey)) {
      excludedSeenCount++;
      continue;
    }

    if (
      excludeDismissed &&
      builtProfile.dismissedSuppressionKeys.has(compositeKey)
    ) {
      excludedDismissedCount++;
      continue;
    }

    const enforceAllFilters = Boolean(options.enforceActiveFilters);
    if (activeFilters) {
      if (enforceAllFilters) {
        if (!matchesActiveDiscoveryFilters(candidate, activeFilters)) {
          continue;
        }
      } else if (
        options.enforceGenreFilter &&
        !matchesResolvedGenreFilter(candidate, activeFilters)
      ) {
        continue;
      }
    }

    if (accepted.length >= maxCandidates) {
      truncatedCount++;
      continue;
    }

    accepted.push(candidate);
  }

  return {
    candidates: accepted,
    excludedSeenCount,
    excludedDismissedCount,
    duplicateCount,
    invalidCandidateCount,
    truncatedCount,
  };
}

// ------------------------------------------------------------------------------
// Stage B — Hybrid Scoring, Match-Percentage Scaling & Explainability
// ------------------------------------------------------------------------------

interface EvaluatedCandidate {
  readonly item: MediaItem;
  readonly vector: MediaFeatureVector;
  readonly scores: MlComponentScores;
  readonly explanation: RecommendationReason;
}

/**
 * Transforms raw Stage-B ranking scores monotonically into the bounded `72–99`
 * relative recommendation-fit indicator for personalized results, or `0`
 * when the user has no preference history (`no_history_no_prefs`) to avoid
 * misleading personalized claims. Never represents a probability.
 */
function assignRelativeMatchPercentages(
  items: EvaluatedCandidate[],
  isPersonalized: boolean,
): EvaluatedCandidate[] {
  if (items.length === 0) {
    return items;
  }

  if (!isPersonalized) {
    return items.map((entry) => ({
      ...entry,
      scores: {
        ...entry.scores,
        matchPercentage: 0,
      },
    }));
  }

  let minScore = Number.POSITIVE_INFINITY;
  let maxScore = Number.NEGATIVE_INFINITY;

  for (const entry of items) {
    if (entry.scores.hybridScore < minScore) {
      minScore = entry.scores.hybridScore;
    }
    if (entry.scores.hybridScore > maxScore) {
      maxScore = entry.scores.hybridScore;
    }
  }

  const span = maxScore - minScore;

  return items.map((entry) => {
    const matchPercentage =
      span <= 1e-9
        ? 85
        : Math.max(
            72,
            Math.min(
              99,
              Math.round(72 + 27 * ((entry.scores.hybridScore - minScore) / span)),
            ),
          );

    return {
      ...entry,
      scores: {
        ...entry.scores,
        matchPercentage,
      },
    };
  });
}

function compareEvaluatedCandidates(
  a: EvaluatedCandidate,
  b: EvaluatedCandidate,
): number {
  if (b.scores.hybridScore !== a.scores.hybridScore) {
    return b.scores.hybridScore - a.scores.hybridScore;
  }
  if (b.scores.contentSimilarityScore !== a.scores.contentSimilarityScore) {
    return b.scores.contentSimilarityScore - a.scores.contentSimilarityScore;
  }
  if (b.scores.qualityScore !== a.scores.qualityScore) {
    return b.scores.qualityScore - a.scores.qualityScore;
  }
  if (b.scores.popularityScore !== a.scores.popularityScore) {
    return b.scores.popularityScore - a.scores.popularityScore;
  }
  if (a.item.tmdbId !== b.item.tmdbId) {
    return a.item.tmdbId - b.item.tmdbId;
  }
  return a.item.mediaType.localeCompare(b.item.mediaType);
}

function attachCollaborativeExplanation(
  baseReason: RecommendationReason,
  collabScore: CollaborativeFilteringScore,
  collabWeightContribution: number,
  contentWeightContribution: number,
  artifactTrained: boolean,
): RecommendationReason {
  if (
    !collabScore.isEligible ||
    collabScore.normalizedScore === null ||
    collabScore.source !== "bpr_mf"
  ) {
    return baseReason;
  }

  const primaryDriver: MatchContributionBreakdown["primaryDriver"] =
    collabWeightContribution >= contentWeightContribution
      ? "collaborative_bpr"
      : baseReason.breakdown.primaryDriver;

  const collabLabel = artifactTrained
    ? "Trained collaborative taste alignment"
    : "Collaborative factor alignment";

  return {
    summary: `${baseReason.summary} • ${collabLabel}`,
    breakdown: {
      ...baseReason.breakdown,
      collaborativeContribution: collabScore.normalizedScore,
      primaryDriver,
    },
  };
}

export interface RankedHybridBatch {
  readonly rankedItems: readonly RecommendedMediaItem[];
  readonly totalCandidatesEvaluated: number;
  readonly excludedSeenCount: number;
  readonly excludedDismissedCount: number;
  readonly invalidCandidateCount: number;
  readonly isColdStart: boolean;
  readonly coldStartScenario: ColdStartScenario;
  readonly collaborativeActive: boolean;
  readonly modelVersionTag: string | null;
  readonly artifactStatus: ArtifactAvailabilityStatus;
  readonly modelTrained: boolean;
  readonly usedTextVocabulary: boolean;
  readonly fallbackReasons: readonly FallbackReasonCode[];
  readonly rankingWeightsVersion: string;
}

/**
 * Evaluates and ranks Stage A -> Stage B hybrid candidates without applying
 * page slicing, enabling server orchestrators to fetch aligned TMDB discover windows.
 */
export function rankAllHybridRecommendations(
  input: Omit<HybridRecommendInput, "page" | "pageSize">,
): RankedHybridBatch {
  const weights = input.rankingWeights ?? DEFAULT_RANKING_WEIGHTS;
  validateRankingWeights(weights);

  const builtProfile = buildUserContentProfile({
    preferences: input.preferences,
    activeFilters: input.activeFilters,
    seenHistory: input.seenHistory,
    interactionSignals: input.interactionSignals,
    vocabulary: input.vocabulary,
  });

  const stageA = retrieveStageACandidates(
    input.candidates,
    builtProfile,
    input.activeFilters,
    input.retrievalOptions,
  );

  const enableCollaborative = input.enableCollaborative ?? true;
  const effectiveStore =
    enableCollaborative &&
    input.artifactStatus === "loaded" &&
    input.itemFactorStore !== null
      ? input.itemFactorStore
      : null;

  let foldInResult: CollaborativeFoldInResult = {
    status:
      input.artifactStatus === "rejected"
        ? "artifact_rejected"
        : "artifact_unavailable",
    method: "none",
    userVector: null,
    eligiblePositiveCount: 0,
    eligibleNegativeCount: 0,
    excludedNeutralOrTelemetryCount: 0,
    fallbackToContentOnly: true,
  };

  if (effectiveStore !== null) {
    const method = input.foldInMethod ?? "weighted_average";
    foldInResult =
      method === "regularized_optimization"
        ? computeRegularizedOptimizedFoldIn(
            effectiveStore,
            input.seenHistory ?? [],
            input.interactionSignals ?? [],
          )
        : computeWeightedAverageFoldIn(
            effectiveStore,
            input.seenHistory ?? [],
            input.interactionSignals ?? [],
          );
  }

  const collaborativeActive =
    effectiveStore !== null &&
    foldInResult.status === "computed" &&
    foldInResult.userVector !== null;

  const fallbackReasons = new Set<FallbackReasonCode>();
  if (input.vocabulary === null) {
    fallbackReasons.add("null_tfidf_vocabulary");
  }
  if (!enableCollaborative) {
    fallbackReasons.add("collaborative_disabled");
  } else if (input.artifactStatus === "unavailable") {
    fallbackReasons.add("artifact_unavailable");
  } else if (input.artifactStatus === "rejected") {
    fallbackReasons.add("artifact_rejected");
  } else if (foldInResult.status === "insufficient_history") {
    fallbackReasons.add("insufficient_collaborative_history");
  }

  if (builtProfile.scenario === "no_history_no_prefs") {
    fallbackReasons.add("cold_start_no_preferences");
  } else if (builtProfile.scenario === "onboarding_only") {
    fallbackReasons.add("cold_start_onboarding_only");
  }

  let maxCorpusPopularity = 0;
  for (const item of stageA.candidates) {
    if (item.popularity > maxCorpusPopularity) {
      maxCorpusPopularity = item.popularity;
    }
  }

  const isTrueColdStart =
    builtProfile.scenario === "no_history_no_prefs" ||
    builtProfile.profile.combinedNorm <= 1e-12;
  const isPersonalized = !isTrueColdStart;
  const artifactTrained = Boolean(input.artifactTrained);

  // Vectorize each unique Stage A candidate once
  const evaluated: EvaluatedCandidate[] = stageA.candidates.map((candidate) => {
    const candidateVector = vectorizeMediaItem(candidate, input.vocabulary);
    const contentBreakdown = scoreContentCandidate(
      builtProfile.profile,
      candidateVector,
    );
    const coldStartSignals = computeColdStartCandidateSignals(
      builtProfile,
      candidate,
      maxCorpusPopularity,
    );

    const collabDetails: CollaborativeFilteringScore = collaborativeActive
      ? scoreCandidateCollaborative(
          effectiveStore,
          foldInResult.userVector,
          candidate.mediaType,
          candidate.tmdbId,
        )
      : {
          rawBprScore: null,
          normalizedScore: null,
          isEligible: false,
          source: "unavailable_cold_start",
        };

    const normalizedContentFit = Math.max(
      0,
      Math.min(1, (contentBreakdown.combinedContentSimilarity + 1) / 2),
    );

    let scoringMode: HybridScoringMode;
    let hybridScore: number;

    if (isTrueColdStart) {
      scoringMode = "cold_start_bayesian";
      hybridScore = coldStartSignals.compositeColdStartRankScore;
    } else if (
      collabDetails.isEligible &&
      collabDetails.normalizedScore !== null
    ) {
      scoringMode = "hybrid_cf_cb";
      hybridScore =
        weights.hybridWithCf.content * normalizedContentFit +
        weights.hybridWithCf.collaborative * collabDetails.normalizedScore +
        weights.hybridWithCf.quality * coldStartSignals.qualitySignal;
    } else {
      scoringMode = "content_only_fallback";
      hybridScore =
        weights.contentOnly.content * normalizedContentFit +
        weights.contentOnly.quality * coldStartSignals.qualitySignal;
    }

    const compositeKey = `${candidate.mediaType}:${candidate.tmdbId}`;
    if (builtProfile.dismissedSuppressionKeys.has(compositeKey)) {
      hybridScore = Math.max(0, hybridScore - weights.dismissPenalty);
    }

    const baseReason = buildContentRecommendationExplanation({
      builtProfile,
      candidateTitle: candidate.title,
      candidateGenreIds: candidate.genreIds,
      candidateLanguage: candidate.originalLanguage,
      candidateVector,
      similarityBreakdown: contentBreakdown,
      catalogGenres: input.catalogGenres,
    });

    const explanation =
      scoringMode === "hybrid_cf_cb" && collabDetails.normalizedScore !== null
        ? attachCollaborativeExplanation(
            baseReason,
            collabDetails,
            weights.hybridWithCf.collaborative * collabDetails.normalizedScore,
            weights.hybridWithCf.content * normalizedContentFit,
            artifactTrained,
          )
        : baseReason;

    const scores: MlComponentScores = {
      contentSimilarityScore: contentBreakdown.combinedContentSimilarity,
      contentBreakdown,
      collaborativeScore: collabDetails.normalizedScore,
      collaborativeDetails: collabDetails,
      qualityScore: coldStartSignals.qualitySignal,
      popularityScore: coldStartSignals.popularitySignal,
      // qualitySignal applies Bayesian weighted-rating shrinkage (cinemind-qual-v1).
      hybridScore,
      scoringMode,
      matchPercentage: 0,
    };

    return {
      item: candidate,
      vector: candidateVector,
      scores,
      explanation,
    };
  });

  const withMatchPercentages = assignRelativeMatchPercentages(
    evaluated,
    isPersonalized,
  );
  const sorted = [...withMatchPercentages].sort(compareEvaluatedCandidates);

  const rankedItems: RecommendedMediaItem[] = sorted.map(
    ({ item, scores, explanation }) => ({
      ...item,
      scores,
      explanation,
    }),
  );

  return {
    rankedItems,
    totalCandidatesEvaluated: rankedItems.length,
    excludedSeenCount: stageA.excludedSeenCount,
    excludedDismissedCount: stageA.excludedDismissedCount,
    invalidCandidateCount: stageA.invalidCandidateCount,
    isColdStart: builtProfile.profile.isColdStart,
    collaborativeActive,
    modelVersionTag:
      input.artifactStatus === "loaded"
        ? (input.artifactVersionTag ?? effectiveStore?.versionTag ?? null)
        : null,
    coldStartScenario: builtProfile.scenario,
    artifactStatus: input.artifactStatus,
    modelTrained: input.artifactStatus === "loaded" && artifactTrained,
    usedTextVocabulary: input.vocabulary !== null,
    fallbackReasons: Array.from(fallbackReasons),
    rankingWeightsVersion: weights.version,
  };
}

/**
 * Pure two-stage Hybrid ML Recommender orchestrator:
 * - Stage A: Validates, deduplicates, and excludes seen titles cleanly
 * - Stage B: Scores content similarity (frozen TF-IDF or Genre+Language fallback),
 *   collaborative BPR fold-in (only when validated artifact & eligible Movie exist),
 *   and cold-start quality/popularity signals without conflating their meanings.
 */
export function generateHybridRecommendations(
  input: HybridRecommendInput,
): HybridRecommendationResult {
  const { page, pageSize } = validateRecommenderPagination(
    input.page ?? 1,
    input.pageSize ?? DEFAULT_PAGE_SIZE,
  );

  const batch = rankAllHybridRecommendations(input);
  const totalItems = batch.totalCandidatesEvaluated;
  const totalPages = totalItems === 0 ? 0 : Math.ceil(totalItems / pageSize);
  const startIndex = (page - 1) * pageSize;
  const paginatedRecommendations = batch.rankedItems.slice(
    startIndex,
    startIndex + pageSize,
  );

  return {
    spotlight: batch.rankedItems[0] ?? null,
    recommendations: paginatedRecommendations,
    totalCandidatesEvaluated: totalItems,
    excludedSeenCount: batch.excludedSeenCount,
    isColdStart: batch.isColdStart,
    collaborativeActive: batch.collaborativeActive,
    modelVersionTag: batch.modelVersionTag,
    pagination: {
      page,
      pageSize,
      totalItems,
      totalPages,
    },
    coldStartScenario: batch.coldStartScenario,
    artifactStatus: batch.artifactStatus,
    modelTrained: batch.modelTrained,
    usedTextVocabulary: batch.usedTextVocabulary,
    fallbackReasons: batch.fallbackReasons,
    excludedDismissedCount: batch.excludedDismissedCount,
    invalidCandidateCount: batch.invalidCandidateCount,
    rankingWeightsVersion: batch.rankingWeightsVersion,
  };
}
