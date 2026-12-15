import {
  aggregateInteractionSignals,
  isBprPositiveEventType,
  seenHistoryToInteractionSignals,
  type UserInteractionSignal,
} from "@/lib/ml/interactions";
import type {
  CollaborativeFilteringScore,
  MediaType,
  SeenMediaEntry,
} from "@/types/media";

/**
 * Read-only, validated collaborative item-factor store.
 * Row `r` occupies `stride = embeddingDim + 1` floats in `factors`:
 * `[q_0, q_1, ..., q_{d-1}, bias]`.
 */
export interface CollaborativeItemFactorStore {
  readonly versionTag: string;
  readonly embeddingDim: number;
  readonly itemCount: number;
  readonly bprScoreMin: number;
  readonly bprScoreMax: number;
  readonly indexByCompositeKey: ReadonlyMap<string, number>;
  readonly factors: Float32Array;
}

export type CollaborativeFoldInMethod =
  | "weighted_average"
  | "regularized_optimization"
  | "none";

export type CollaborativeFoldInStatus =
  | "computed"
  | "insufficient_history"
  | "artifact_unavailable"
  | "artifact_rejected"
  | "invalid_input";

export interface CollaborativeFoldInResult {
  readonly status: CollaborativeFoldInStatus;
  readonly method: CollaborativeFoldInMethod;
  readonly userVector: readonly number[] | null;
  readonly eligiblePositiveCount: number;
  readonly eligibleNegativeCount: number;
  readonly excludedNeutralOrTelemetryCount: number;
  readonly fallbackToContentOnly: boolean;
}

export interface WeightedAverageFoldInOptions {
  readonly minPositiveItems?: number;
  readonly dampingLambda?: number;
  readonly normalizeUserVector?: boolean;
}

export interface RegularizedFoldInOptions {
  readonly minPositiveItems?: number;
  readonly minNegativeItems?: number;
  readonly learningRate?: number;
  readonly iterations?: number;
  readonly regularizationL2?: number;
  readonly maxGradientNorm?: number;
}

interface MappedWeightedFactor {
  readonly rowIndex: number;
  readonly weight: number;
}

function validateStore(store: CollaborativeItemFactorStore | null | undefined): boolean {
  if (!store) {
    return false;
  }
  const { embeddingDim, itemCount, factors, bprScoreMin, bprScoreMax } = store;
  if (
    !Number.isInteger(embeddingDim) ||
    embeddingDim < 1 ||
    embeddingDim > 256 ||
    !Number.isInteger(itemCount) ||
    itemCount < 1 ||
    !(factors instanceof Float32Array) ||
    factors.length !== itemCount * (embeddingDim + 1) ||
    !Number.isFinite(bprScoreMin) ||
    !Number.isFinite(bprScoreMax) ||
    bprScoreMin >= bprScoreMax
  ) {
    return false;
  }
  return true;
}

function areStoreRowsFinite(
  store: CollaborativeItemFactorStore,
  rowIndices: readonly number[],
): boolean {
  const stride = store.embeddingDim + 1;
  for (const row of rowIndices) {
    const base = row * stride;
    for (let k = 0; k < stride; k++) {
      const value = store.factors[base + k];
      if (value === undefined || !Number.isFinite(value)) {
        return false;
      }
    }
  }
  return true;
}

function extractMappedInteractions(
  store: CollaborativeItemFactorStore,
  seenHistory: readonly SeenMediaEntry[],
  interactionSignals: readonly UserInteractionSignal[],
): {
  readonly positives: readonly MappedWeightedFactor[];
  readonly negatives: readonly MappedWeightedFactor[];
  readonly excludedNeutralOrTelemetryCount: number;
  readonly invalidInputDetected: boolean;
} {
  const allSignals: UserInteractionSignal[] = [
    ...seenHistoryToInteractionSignals(seenHistory),
    ...interactionSignals,
  ];

  const aggregated = aggregateInteractionSignals(allSignals);
  const positives: MappedWeightedFactor[] = [];
  const negatives: MappedWeightedFactor[] = [];
  let excludedNeutralOrTelemetryCount = 0;

  for (const interaction of aggregated.interactions) {
    const rowIndex = store.indexByCompositeKey.get(interaction.compositeKey);

    // Only explicit BPR-positive interactions (`like`) enter positives.
    // Neutral `mark_seen`, `watchlist_add`, `click`, `trailer_play`, and `impression`
    // are strictly excluded from BPR positive signals.
    if (isBprPositiveEventType(interaction.dominantEventType)) {
      if (rowIndex !== undefined) {
        if (!Number.isFinite(interaction.preferenceWeight)) {
          return {
            positives: [],
            negatives: [],
            excludedNeutralOrTelemetryCount: 0,
            invalidInputDetected: true,
          };
        }
        positives.push({ rowIndex, weight: interaction.preferenceWeight });
      }
    } else if (interaction.dominantEventType === "dislike") {
      if (rowIndex !== undefined) {
        negatives.push({
          rowIndex,
          weight: Math.abs(interaction.preferenceWeight),
        });
      }
    } else {
      excludedNeutralOrTelemetryCount++;
    }
  }

  return {
    positives,
    negatives,
    excludedNeutralOrTelemetryCount,
    invalidInputDetected: false,
  };
}

function l2NormalizeArray(vec: number[]): boolean {
  let sumSq = 0;
  for (const val of vec) {
    if (!Number.isFinite(val)) {
      return false;
    }
    sumSq += val * val;
  }
  const norm = Math.sqrt(sumSq);
  if (norm <= 1e-12) {
    return false;
  }
  for (let i = 0; i < vec.length; i++) {
    vec[i] = vec[i]! / norm;
  }
  return true;
}

// ------------------------------------------------------------------------------
// A. Baseline: Weighted Item-Factor Average Fold-In
// ------------------------------------------------------------------------------

/**
 * Computes a deterministic user collaborative vector by weighted-averaging
 * frozen item embeddings across eligible positive (`like`) interactions.
 * Excludes `mark_seen` (neutral) and `watchlist_add` from BPR positives.
 */
export function computeWeightedAverageFoldIn(
  store: CollaborativeItemFactorStore | null,
  seenHistory: readonly SeenMediaEntry[],
  interactionSignals: readonly UserInteractionSignal[] = [],
  options: WeightedAverageFoldInOptions = {},
): CollaborativeFoldInResult {
  if (!store) {
    return {
      status: "artifact_unavailable",
      method: "none",
      userVector: null,
      eligiblePositiveCount: 0,
      eligibleNegativeCount: 0,
      excludedNeutralOrTelemetryCount: 0,
      fallbackToContentOnly: true,
    };
  }

  if (!validateStore(store)) {
    return {
      status: "invalid_input",
      method: "none",
      userVector: null,
      eligiblePositiveCount: 0,
      eligibleNegativeCount: 0,
      excludedNeutralOrTelemetryCount: 0,
      fallbackToContentOnly: true,
    };
  }

  const minPositives = options.minPositiveItems ?? 2;
  const dampingLambda = options.dampingLambda ?? 0.1;
  if (
    !Number.isInteger(minPositives) ||
    minPositives < 1 ||
    !Number.isFinite(dampingLambda) ||
    dampingLambda < 0
  ) {
    return {
      status: "invalid_input",
      method: "none",
      userVector: null,
      eligiblePositiveCount: 0,
      eligibleNegativeCount: 0,
      excludedNeutralOrTelemetryCount: 0,
      fallbackToContentOnly: true,
    };
  }

  const mapped = extractMappedInteractions(
    store,
    seenHistory,
    interactionSignals,
  );
  if (mapped.invalidInputDetected) {
    return {
      status: "invalid_input",
      method: "none",
      userVector: null,
      eligiblePositiveCount: 0,
      eligibleNegativeCount: 0,
      excludedNeutralOrTelemetryCount: 0,
      fallbackToContentOnly: true,
    };
  }

  if (mapped.positives.length < minPositives) {
    return {
      status: "insufficient_history",
      method: "weighted_average",
      userVector: null,
      eligiblePositiveCount: mapped.positives.length,
      eligibleNegativeCount: mapped.negatives.length,
      excludedNeutralOrTelemetryCount: mapped.excludedNeutralOrTelemetryCount,
      fallbackToContentOnly: true,
    };
  }

  if (
    !areStoreRowsFinite(
      store,
      mapped.positives.map((p) => p.rowIndex),
    )
  ) {
    return {
      status: "invalid_input",
      method: "none",
      userVector: null,
      eligiblePositiveCount: 0,
      eligibleNegativeCount: 0,
      excludedNeutralOrTelemetryCount: 0,
      fallbackToContentOnly: true,
    };
  }

  const d = store.embeddingDim;
  const stride = d + 1;
  const accum = new Array<number>(d).fill(0);
  let totalWeight = 0;

  for (const { rowIndex, weight } of mapped.positives) {
    const base = rowIndex * stride;
    for (let k = 0; k < d; k++) {
      accum[k] = accum[k]! + weight * store.factors[base + k]!;
    }
    totalWeight += weight;
  }

  const denom = totalWeight + dampingLambda;
  if (denom <= 1e-12) {
    return {
      status: "insufficient_history",
      method: "weighted_average",
      userVector: null,
      eligiblePositiveCount: mapped.positives.length,
      eligibleNegativeCount: mapped.negatives.length,
      excludedNeutralOrTelemetryCount: mapped.excludedNeutralOrTelemetryCount,
      fallbackToContentOnly: true,
    };
  }

  for (let k = 0; k < d; k++) {
    accum[k] = accum[k]! / denom;
  }

  if (options.normalizeUserVector && !l2NormalizeArray(accum)) {
    return {
      status: "insufficient_history",
      method: "weighted_average",
      userVector: null,
      eligiblePositiveCount: mapped.positives.length,
      eligibleNegativeCount: mapped.negatives.length,
      excludedNeutralOrTelemetryCount: mapped.excludedNeutralOrTelemetryCount,
      fallbackToContentOnly: true,
    };
  }

  return {
    status: "computed",
    method: "weighted_average",
    userVector: Object.freeze(accum),
    eligiblePositiveCount: mapped.positives.length,
    eligibleNegativeCount: mapped.negatives.length,
    excludedNeutralOrTelemetryCount: mapped.excludedNeutralOrTelemetryCount,
    fallbackToContentOnly: false,
  };
}

// ------------------------------------------------------------------------------
// B. Regularized User-Vector Optimization Fold-In
// ------------------------------------------------------------------------------

/**
 * Estimates a user vector deterministically by minimizing regularized pairwise
 * BPR loss over frozen item factors using eligible positive (`like`) and
 * explicit negative (`dislike`) interactions. Never treats missing items as negative.
 */
export function computeRegularizedOptimizedFoldIn(
  store: CollaborativeItemFactorStore | null,
  seenHistory: readonly SeenMediaEntry[],
  interactionSignals: readonly UserInteractionSignal[] = [],
  options: RegularizedFoldInOptions = {},
): CollaborativeFoldInResult {
  if (!store) {
    return {
      status: "artifact_unavailable",
      method: "none",
      userVector: null,
      eligiblePositiveCount: 0,
      eligibleNegativeCount: 0,
      excludedNeutralOrTelemetryCount: 0,
      fallbackToContentOnly: true,
    };
  }

  if (!validateStore(store)) {
    return {
      status: "invalid_input",
      method: "none",
      userVector: null,
      eligiblePositiveCount: 0,
      eligibleNegativeCount: 0,
      excludedNeutralOrTelemetryCount: 0,
      fallbackToContentOnly: true,
    };
  }

  const minPositives = options.minPositiveItems ?? 5;
  const minNegatives = options.minNegativeItems ?? 1;
  const learningRate = options.learningRate ?? 0.08;
  const iterations = options.iterations ?? 20;
  const regularizationL2 = options.regularizationL2 ?? 0.05;
  const maxGradientNorm = options.maxGradientNorm ?? 5.0;

  if (
    !Number.isInteger(minPositives) ||
    minPositives < 1 ||
    !Number.isInteger(minNegatives) ||
    minNegatives < 1 ||
    !Number.isFinite(learningRate) ||
    learningRate <= 0 ||
    learningRate > 1 ||
    !Number.isInteger(iterations) ||
    iterations < 1 ||
    iterations > 100 ||
    !Number.isFinite(regularizationL2) ||
    regularizationL2 < 0 ||
    !Number.isFinite(maxGradientNorm) ||
    maxGradientNorm <= 0
  ) {
    return {
      status: "invalid_input",
      method: "none",
      userVector: null,
      eligiblePositiveCount: 0,
      eligibleNegativeCount: 0,
      excludedNeutralOrTelemetryCount: 0,
      fallbackToContentOnly: true,
    };
  }

  const mapped = extractMappedInteractions(
    store,
    seenHistory,
    interactionSignals,
  );
  if (mapped.invalidInputDetected) {
    return {
      status: "invalid_input",
      method: "none",
      userVector: null,
      eligiblePositiveCount: 0,
      eligibleNegativeCount: 0,
      excludedNeutralOrTelemetryCount: 0,
      fallbackToContentOnly: true,
    };
  }

  if (
    mapped.positives.length < minPositives ||
    mapped.negatives.length < minNegatives
  ) {
    return {
      status: "insufficient_history",
      method: "regularized_optimization",
      userVector: null,
      eligiblePositiveCount: mapped.positives.length,
      eligibleNegativeCount: mapped.negatives.length,
      excludedNeutralOrTelemetryCount: mapped.excludedNeutralOrTelemetryCount,
      fallbackToContentOnly: true,
    };
  }

  const allRows = [
    ...mapped.positives.map((p) => p.rowIndex),
    ...mapped.negatives.map((n) => n.rowIndex),
  ];
  if (!areStoreRowsFinite(store, allRows)) {
    return {
      status: "invalid_input",
      method: "none",
      userVector: null,
      eligiblePositiveCount: 0,
      eligibleNegativeCount: 0,
      excludedNeutralOrTelemetryCount: 0,
      fallbackToContentOnly: true,
    };
  }

  // Deterministic initialization from weighted-average baseline
  const initResult = computeWeightedAverageFoldIn(
    store,
    seenHistory,
    interactionSignals,
    { minPositiveItems: 1, dampingLambda: 0.1 },
  );

  const d = store.embeddingDim;
  const stride = d + 1;
  const p =
    initResult.userVector !== null
      ? [...initResult.userVector]
      : new Array<number>(d).fill(0);

  const pairCount = mapped.positives.length * mapped.negatives.length;

  for (let step = 0; step < iterations; step++) {
    const grad = new Array<number>(d).fill(0);

    for (const pos of mapped.positives) {
      const posBase = pos.rowIndex * stride;
      let posScore = store.factors[posBase + d]!;
      for (let k = 0; k < d; k++) {
        posScore += p[k]! * store.factors[posBase + k]!;
      }

      for (const neg of mapped.negatives) {
        const negBase = neg.rowIndex * stride;
        let negScore = store.factors[negBase + d]!;
        for (let k = 0; k < d; k++) {
          negScore += p[k]! * store.factors[negBase + k]!;
        }

        const diff = Math.max(-30, Math.min(30, posScore - negScore));
        // d/dp [-w * ln(sigmoid(diff))] = -w * (1 - sigmoid(diff)) * (q_pos - q_neg)
        const negSigmoidDeriv = 1 / (1 + Math.exp(diff));
        const pairWeight = pos.weight / pairCount;

        for (let k = 0; k < d; k++) {
          const factorDiff =
            store.factors[posBase + k]! - store.factors[negBase + k]!;
          grad[k] = grad[k]! - pairWeight * negSigmoidDeriv * factorDiff;
        }
      }
    }

    let gradNormSq = 0;
    for (let k = 0; k < d; k++) {
      grad[k] = grad[k]! + regularizationL2 * p[k]!;
      if (!Number.isFinite(grad[k]!)) {
        return {
          status: "invalid_input",
          method: "none",
          userVector: null,
          eligiblePositiveCount: 0,
          eligibleNegativeCount: 0,
          excludedNeutralOrTelemetryCount: 0,
          fallbackToContentOnly: true,
        };
      }
      gradNormSq += grad[k]! * grad[k]!;
    }

    const gradNorm = Math.sqrt(gradNormSq);
    const clipScale =
      gradNorm > maxGradientNorm ? maxGradientNorm / gradNorm : 1;

    for (let k = 0; k < d; k++) {
      p[k] = p[k]! - learningRate * clipScale * grad[k]!;
      if (!Number.isFinite(p[k]!)) {
        return {
          status: "invalid_input",
          method: "none",
          userVector: null,
          eligiblePositiveCount: 0,
          eligibleNegativeCount: 0,
          excludedNeutralOrTelemetryCount: 0,
          fallbackToContentOnly: true,
        };
      }
    }
  }

  return {
    status: "computed",
    method: "regularized_optimization",
    userVector: Object.freeze(p),
    eligiblePositiveCount: mapped.positives.length,
    eligibleNegativeCount: mapped.negatives.length,
    excludedNeutralOrTelemetryCount: mapped.excludedNeutralOrTelemetryCount,
    fallbackToContentOnly: false,
  };
}

// ------------------------------------------------------------------------------
// Candidate Collaborative Scorer
// ------------------------------------------------------------------------------

/**
 * Scores a single candidate `(mediaType, tmdbId)` using a folded-in user vector.
 * Returns `unavailable_cold_start` (`null` score) for unmapped items or TV shows
 * absent from the collaborative index—never fabricating collaborative scores.
 */
/**
 * Validation-calibrated parameters aligning online BPR fold-in scores with
 * `normalizedContentFit` (`[0, 1]`, validation mean ≈ 0.682, std ≈ 0.087).
 * Derived strictly on MovieLens 25M validation + train history (zero test-label fitting).
 */
export const DEFAULT_COLLABORATIVE_CALIBRATION = {
  version: "cinemind-cf-cal-v1",
  foldInCenterRatio: 0.474,
  targetCenter: 0.682,
  scaleGain: 1.8,
  linearLowerBound: 0.08,
  linearUpperBound: 0.92,
} as const;

/**
 * Maps a raw BPR score into `[0, 1]` on a comparable scale with `normalizedContentFit`
 * (`content_only_fallback`), using validation-derived affine alignment inside
 * `[0.08, 0.92]` and smooth strictly-monotonic `tanh` tails outside so extreme scores
 * never clip flat and never lose within-mode ordering.
 */
export function calibrateBprScore(
  rawBprScore: number,
  bprScoreMin: number,
  bprScoreMax: number,
): number {
  const span = bprScoreMax - bprScoreMin;
  if (
    !Number.isFinite(rawBprScore) ||
    !Number.isFinite(span) ||
    span <= 0
  ) {
    return 0;
  }

  const uNorm = (rawBprScore - bprScoreMin) / span;
  const {
    foldInCenterRatio,
    targetCenter,
    scaleGain,
    linearLowerBound,
    linearUpperBound,
  } = DEFAULT_COLLABORATIVE_CALIBRATION;

  const z = targetCenter + scaleGain * (uNorm - foldInCenterRatio);

  let calibrated: number;
  if (z > linearUpperBound) {
    const headSpan = 1 - linearUpperBound;
    calibrated =
      linearUpperBound + headSpan * Math.tanh((z - linearUpperBound) / headSpan);
  } else if (z < linearLowerBound) {
    calibrated =
      linearLowerBound -
      linearLowerBound * Math.tanh((linearLowerBound - z) / linearLowerBound);
  } else {
    calibrated = z;
  }

  if (!Number.isFinite(calibrated)) {
    return 0;
  }
  return Math.max(0, Math.min(1, calibrated));
}

export function scoreCandidateCollaborative(
  store: CollaborativeItemFactorStore | null,
  userVector: readonly number[] | null,
  mediaType: MediaType,
  tmdbId: number,
): CollaborativeFilteringScore {
  if (
    !store ||
    !userVector ||
    !validateStore(store) ||
    userVector.length !== store.embeddingDim ||
    !Number.isInteger(tmdbId) ||
    tmdbId <= 0
  ) {
    return {
      rawBprScore: null,
      normalizedScore: null,
      isEligible: false,
      source: "unavailable_cold_start",
    };
  }

  const rowIndex = store.indexByCompositeKey.get(`${mediaType}:${tmdbId}`);
  if (rowIndex === undefined) {
    return {
      rawBprScore: null,
      normalizedScore: null,
      isEligible: false,
      source: "unavailable_cold_start",
    };
  }

  const d = store.embeddingDim;
  const stride = d + 1;
  const base = rowIndex * stride;
  const bias = store.factors[base + d];

  if (bias === undefined || !Number.isFinite(bias)) {
    return {
      rawBprScore: null,
      normalizedScore: null,
      isEligible: false,
      source: "unavailable_cold_start",
    };
  }

  let dot = 0;
  for (let k = 0; k < d; k++) {
    const uVal = userVector[k];
    const qVal = store.factors[base + k];
    if (
      uVal === undefined ||
      qVal === undefined ||
      !Number.isFinite(uVal) ||
      !Number.isFinite(qVal)
    ) {
      return {
        rawBprScore: null,
        normalizedScore: null,
        isEligible: false,
        source: "unavailable_cold_start",
      };
    }
    dot += uVal * qVal;
  }

  const rawBprScore = bias + dot;
  if (!Number.isFinite(rawBprScore)) {
    return {
      rawBprScore: null,
      normalizedScore: null,
      isEligible: false,
      source: "unavailable_cold_start",
    };
  }

  const normalizedScore = calibrateBprScore(
    rawBprScore,
    store.bprScoreMin,
    store.bprScoreMax,
  );

  return {
    rawBprScore,
    normalizedScore,
    isEligible: true,
    source: "bpr_mf",
  };
}
