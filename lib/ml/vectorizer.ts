import {
  computeTermFrequencies,
  DEFAULT_TOKENIZER_CONFIG,
  tokenizeMediaMetadata,
  tokenizeText,
  type TokenizerConfig,
} from "@/lib/ml/tokenizer";
import { encodeGenreSubVector } from "@/lib/tmdb/genre-map";
import type {
  LanguageSubVector,
  MediaFeatureVector,
  MediaType,
  SparseVector,
  TfIdfVector,
} from "@/types/media";

export const FEATURE_WEIGHTS = {
  genre: 2.5,
  text: 1.5,
  language: 1.0,
} as const;

export interface FrozenTfIdfTermEntry {
  readonly df: number;
  readonly idf: number;
}

export interface FrozenTfIdfVocabulary {
  readonly versionTag: string;
  readonly tokenizerConfig: TokenizerConfig;
  readonly corpusSize: number;
  readonly terms: Readonly<Record<string, FrozenTfIdfTermEntry>>;
}

export interface VectorizableMediaInput {
  readonly tmdbId: number;
  readonly mediaType: MediaType;
  readonly title: string;
  readonly overview: string;
  readonly genreIds: readonly number[];
  readonly originalLanguage: string;
}

export interface EphemeralVocabularyOptions {
  readonly versionTag?: string;
  readonly tokenizerConfig?: TokenizerConfig;
  readonly minDocumentFrequency?: number;
}

export class EphemeralVocabularyForbiddenError extends Error {
  public readonly code = "EPHEMERAL_VOCABULARY_FORBIDDEN_IN_PRODUCTION";

  public constructor() {
    super(
      "Dynamic local-corpus TF-IDF vocabulary generation is forbidden in production. Supply a validated versioned vocabulary artifact or allow Genre/Language fallback.",
    );
    this.name = "EphemeralVocabularyForbiddenError";
  }
}

export class InvalidFrozenVocabularyError extends Error {
  public readonly code = "INVALID_FROZEN_TFIDF_VOCABULARY";

  public constructor(message: string) {
    super(message);
    this.name = "InvalidFrozenVocabularyError";
  }
}

// ------------------------------------------------------------------------------
// Vector Math Helpers
// ------------------------------------------------------------------------------

export function computeVectorL2Norm(vector: SparseVector): number {
  let sumSquares = 0;
  for (const key of Object.keys(vector)) {
    const value = vector[key];
    if (typeof value === "number" && Number.isFinite(value)) {
      sumSquares += value * value;
    }
  }
  return Math.sqrt(sumSquares);
}

export function l2NormalizeSparseVector(
  rawWeights: ReadonlyMap<string, number>,
): { readonly vector: SparseVector; readonly l2Norm: number } {
  if (rawWeights.size === 0) {
    return { vector: {}, l2Norm: 0 };
  }

  let sumSquares = 0;
  for (const value of rawWeights.values()) {
    if (Number.isFinite(value) && value !== 0) {
      sumSquares += value * value;
    }
  }

  const l2Norm = Math.sqrt(sumSquares);
  if (l2Norm <= 1e-12) {
    return { vector: {}, l2Norm: 0 };
  }

  const normalizedEntries = Array.from(rawWeights.entries())
    .filter(([, value]) => Number.isFinite(value) && value !== 0)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([key, value]) => [key, value / l2Norm] as const);

  return {
    vector: Object.fromEntries(normalizedEntries),
    l2Norm: 1,
  };
}

/**
 * Computes smoothed Inverse Document Frequency:
 * `idf(t) = ln((N + 1) / (df(t) + 1)) + 1`
 */
export function computeSmoothedIdf(
  corpusSize: number,
  documentFrequency: number,
): number {
  if (!Number.isFinite(corpusSize) || corpusSize <= 0) {
    throw new InvalidFrozenVocabularyError(
      `Invalid corpusSize "${corpusSize}": expected a positive finite number.`,
    );
  }
  if (!Number.isFinite(documentFrequency) || documentFrequency < 0) {
    throw new InvalidFrozenVocabularyError(
      `Invalid documentFrequency "${documentFrequency}": expected a non-negative finite number.`,
    );
  }
  return Math.log((corpusSize + 1) / (documentFrequency + 1)) + 1;
}

export function validateFrozenVocabulary(
  vocab: FrozenTfIdfVocabulary,
): FrozenTfIdfVocabulary {
  if (!vocab || typeof vocab !== "object") {
    throw new InvalidFrozenVocabularyError("Vocabulary object is required.");
  }
  if (
    typeof vocab.versionTag !== "string" ||
    vocab.versionTag.trim().length === 0
  ) {
    throw new InvalidFrozenVocabularyError(
      "Frozen vocabulary versionTag must be a non-empty string.",
    );
  }
  if (!Number.isInteger(vocab.corpusSize) || vocab.corpusSize < 1) {
    throw new InvalidFrozenVocabularyError(
      `Invalid frozen vocabulary corpusSize "${vocab.corpusSize}".`,
    );
  }
  if (!vocab.tokenizerConfig || typeof vocab.tokenizerConfig !== "object") {
    throw new InvalidFrozenVocabularyError(
      "Frozen vocabulary tokenizerConfig is required.",
    );
  }
  if (!vocab.terms || typeof vocab.terms !== "object") {
    throw new InvalidFrozenVocabularyError(
      "Frozen vocabulary terms map is required.",
    );
  }
  return vocab;
}

// ------------------------------------------------------------------------------
// Versioned TF-IDF, Language & Multi-Modal Feature Vectorizers
// ------------------------------------------------------------------------------

/**
 * Vectorizes text strictly against a frozen, versioned vocabulary without
 * modifying the vocabulary. Out-of-vocabulary terms are ignored safely, and
 * empty/all-OOV inputs return a zero-norm `TfIdfVector`.
 */
export function vectorizeTextWithVocabulary(
  rawText: string,
  vocabulary: FrozenTfIdfVocabulary,
): TfIdfVector {
  validateFrozenVocabulary(vocabulary);

  const tokens = tokenizeText(rawText, vocabulary.tokenizerConfig);
  if (tokens.length === 0) {
    return { terms: {}, l2Norm: 0 };
  }

  const tfMap = computeTermFrequencies(tokens);
  const rawTfIdf = new Map<string, number>();

  for (const term of Object.keys(tfMap)) {
    if (!Object.hasOwn(vocabulary.terms, term)) {
      continue;
    }

    const entry = vocabulary.terms[term];
    const tf = tfMap[term];
    if (
      entry === undefined ||
      tf === undefined ||
      !Number.isFinite(entry.idf) ||
      entry.idf <= 0
    ) {
      continue;
    }

    rawTfIdf.set(term, tf * entry.idf);
  }

  const { vector, l2Norm } = l2NormalizeSparseVector(rawTfIdf);
  return {
    terms: vector,
    l2Norm,
  };
}

export function encodeLanguageSubVector(
  originalLanguage: string | null | undefined,
): LanguageSubVector {
  const normalized = originalLanguage?.trim().toLowerCase() ?? "";
  if (normalized.length === 0) {
    return { dimensions: {} };
  }

  return {
    dimensions: {
      [`lang:${normalized}`]: 1,
    },
  };
}

function addNormalizedSubVector(
  target: Map<string, number>,
  source: SparseVector,
  weight: number,
  keyPrefix = "",
): void {
  const keys = Object.keys(source);
  if (keys.length === 0) {
    return;
  }

  const norm = computeVectorL2Norm(source);
  if (norm <= 1e-12) {
    return;
  }

  for (const key of keys) {
    const value = source[key];
    if (typeof value === "number" && Number.isFinite(value) && value !== 0) {
      target.set(`${keyPrefix}${key}`, (value / norm) * weight);
    }
  }
}

/**
 * Vectorizes a media item into its multi-modal feature representation:
 * - Genre sub-vector via `encodeGenreSubVector()` (70% exact / 30% canonical), scaled by 2.5
 * - TF-IDF sub-vector from the supplied frozen vocabulary (`null` disables TF-IDF cleanly for Genre/Language fallback), scaled by 1.5
 * - Language one-hot sub-vector, scaled by 1.0
 */
export function vectorizeMediaItem(
  item: VectorizableMediaInput,
  vocabulary: FrozenTfIdfVocabulary | null,
): MediaFeatureVector {
  const genre = encodeGenreSubVector(item.genreIds);
  const language = encodeLanguageSubVector(item.originalLanguage);

  const combinedText = `${item.title ?? ""} ${item.overview ?? ""}`.trim();
  const text: TfIdfVector =
    vocabulary !== null
      ? vectorizeTextWithVocabulary(combinedText, vocabulary)
      : { terms: {}, l2Norm: 0 };

  const combinedMap = new Map<string, number>();
  addNormalizedSubVector(combinedMap, genre.combined, FEATURE_WEIGHTS.genre);
  addNormalizedSubVector(
    combinedMap,
    text.terms,
    FEATURE_WEIGHTS.text,
    "text:",
  );
  addNormalizedSubVector(
    combinedMap,
    language.dimensions,
    FEATURE_WEIGHTS.language,
  );

  const sortedCombined = Object.fromEntries(
    Array.from(combinedMap.entries()).sort(([a], [b]) => a.localeCompare(b)),
  );
  const l2Norm = computeVectorL2Norm(sortedCombined);

  return {
    compositeKey: `${item.mediaType}:${item.tmdbId}`,
    tmdbId: item.tmdbId,
    mediaType: item.mediaType,
    genre,
    text,
    language,
    denseOrSparseCombined: sortedCombined,
    l2Norm,
  };
}

/**
 * Deterministically vectorizes a list of media items against a frozen vocabulary
 * (or `null` for Genre/Language fallback) without mutating the vocabulary.
 */
export function vectorizeMediaItems(
  items: readonly VectorizableMediaInput[],
  vocabulary: FrozenTfIdfVocabulary | null,
): readonly MediaFeatureVector[] {
  return items.map((item) => vectorizeMediaItem(item, vocabulary));
}

// ------------------------------------------------------------------------------
// Development & Isolated Test-Only Ephemeral Vocabulary Helper
// ------------------------------------------------------------------------------

/**
 * ISOLATED TEST / DEVELOPMENT EXPERIMENT HELPER ONLY.
 * Throws `EphemeralVocabularyForbiddenError` if invoked when `NODE_ENV === "production"`
 * so production inference never silently constructs an ad-hoc dynamic vocabulary.
 */
export function buildEphemeralTestVocabulary(
  documents: readonly {
    readonly title?: string | null;
    readonly overview?: string | null;
  }[],
  options: EphemeralVocabularyOptions = {},
): FrozenTfIdfVocabulary {
  if (process.env.NODE_ENV === "production") {
    throw new EphemeralVocabularyForbiddenError();
  }

  const tokenizerConfig = options.tokenizerConfig ?? DEFAULT_TOKENIZER_CONFIG;
  const minDf = Math.max(1, Math.floor(options.minDocumentFrequency ?? 1));
  const corpusSize = Math.max(1, documents.length);

  const docFreqMap = new Map<string, number>();

  for (const doc of documents) {
    const uniqueTokens = new Set(
      tokenizeMediaMetadata(doc.title, doc.overview, tokenizerConfig),
    );
    for (const token of uniqueTokens) {
      docFreqMap.set(token, (docFreqMap.get(token) ?? 0) + 1);
    }
  }

  const sortedTerms = Array.from(docFreqMap.entries())
    .filter(([, df]) => df >= minDf)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([term, df]) => [
      term,
      {
        df,
        idf: computeSmoothedIdf(corpusSize, df),
      } satisfies FrozenTfIdfTermEntry,
    ] as const);

  return {
    versionTag: options.versionTag ?? "ephemeral-test-vocab-v1",
    tokenizerConfig,
    corpusSize,
    terms: Object.fromEntries(sortedTerms),
  };
}
