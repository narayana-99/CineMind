export const TOKENIZER_VERSION = "cinemind-tok-v1";
export const DEFAULT_STOP_WORDS_VERSION = "en-v1";

export type NgramRange = readonly [1, 1] | readonly [1, 2];

export interface TokenizerConfig {
  readonly version: string;
  readonly lowercase: boolean;
  readonly minTokenLength: number;
  readonly maxTokenLength: number;
  readonly removeStopWords: boolean;
  readonly stopWordsVersion: string;
  readonly extraStopWords?: readonly string[];
  readonly ngramRange: NgramRange;
  readonly stripApostrophes: boolean;
}

export const DEFAULT_ENGLISH_STOP_WORDS: readonly string[] = [
  "a",
  "about",
  "above",
  "after",
  "again",
  "against",
  "all",
  "am",
  "an",
  "and",
  "any",
  "are",
  "as",
  "at",
  "be",
  "because",
  "been",
  "before",
  "being",
  "below",
  "between",
  "both",
  "but",
  "by",
  "can",
  "could",
  "did",
  "do",
  "does",
  "doing",
  "don",
  "down",
  "during",
  "each",
  "few",
  "for",
  "from",
  "further",
  "had",
  "has",
  "have",
  "having",
  "he",
  "her",
  "here",
  "hers",
  "herself",
  "him",
  "himself",
  "his",
  "how",
  "i",
  "if",
  "in",
  "into",
  "is",
  "it",
  "its",
  "itself",
  "just",
  "me",
  "more",
  "most",
  "my",
  "myself",
  "no",
  "nor",
  "not",
  "now",
  "of",
  "off",
  "on",
  "once",
  "only",
  "or",
  "other",
  "our",
  "ours",
  "ourselves",
  "out",
  "over",
  "own",
  "s",
  "same",
  "she",
  "should",
  "so",
  "some",
  "such",
  "t",
  "than",
  "that",
  "the",
  "their",
  "theirs",
  "them",
  "themselves",
  "then",
  "there",
  "these",
  "they",
  "this",
  "those",
  "through",
  "to",
  "too",
  "under",
  "until",
  "up",
  "very",
  "was",
  "we",
  "were",
  "what",
  "when",
  "where",
  "which",
  "while",
  "who",
  "whom",
  "why",
  "will",
  "with",
  "would",
  "you",
  "your",
  "yours",
  "yourself",
  "yourselves",
];

export const DEFAULT_TOKENIZER_CONFIG: TokenizerConfig = {
  version: TOKENIZER_VERSION,
  lowercase: true,
  minTokenLength: 2,
  maxTokenLength: 48,
  removeStopWords: true,
  stopWordsVersion: DEFAULT_STOP_WORDS_VERSION,
  ngramRange: [1, 1],
  stripApostrophes: true,
};

function buildStopWordSet(config: TokenizerConfig): ReadonlySet<string> {
  if (!config.removeStopWords) {
    return new Set<string>();
  }

  const normalizedExtras = (config.extraStopWords ?? []).map((word) =>
    config.lowercase ? word.trim().toLowerCase() : word.trim(),
  );

  return new Set<string>([...DEFAULT_ENGLISH_STOP_WORDS, ...normalizedExtras]);
}

/**
 * Deterministically normalizes raw media text (Unicode NFKC, optional case
 * folding, apostrophe handling, and punctuation stripping).
 */
export function normalizeText(
  rawText: string,
  config: TokenizerConfig = DEFAULT_TOKENIZER_CONFIG,
): string {
  if (!rawText) {
    return "";
  }

  let text = rawText.normalize("NFKC");
  if (config.lowercase) {
    text = text.toLowerCase();
  }

  if (config.stripApostrophes) {
    text = text.replace(/[\u2018\u2019']/g, "");
  }

  return text
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim();
}

/**
 * Tokenizes raw text deterministically into unigrams and optional bigrams
 * according to the supplied `TokenizerConfig`.
 */
export function tokenizeText(
  rawText: string,
  config: TokenizerConfig = DEFAULT_TOKENIZER_CONFIG,
): readonly string[] {
  const normalized = normalizeText(rawText, config);
  if (normalized.length === 0) {
    return [];
  }

  const stopWords = buildStopWordSet(config);
  const rawParts = normalized.split(/\s+/);
  const unigrams: string[] = [];

  for (const part of rawParts) {
    if (
      part.length < config.minTokenLength ||
      part.length > config.maxTokenLength
    ) {
      continue;
    }

    if (config.removeStopWords && stopWords.has(part)) {
      continue;
    }

    unigrams.push(part);
  }

  if (unigrams.length === 0) {
    return [];
  }

  const [minN, maxN] = config.ngramRange;
  const output: string[] = [];

  if (minN <= 1 && maxN >= 1) {
    output.push(...unigrams);
  }

  if (maxN >= 2 && unigrams.length >= 2) {
    for (let i = 0; i < unigrams.length - 1; i++) {
      const left = unigrams[i];
      const right = unigrams[i + 1];
      if (left !== undefined && right !== undefined) {
        output.push(`${left}_${right}`);
      }
    }
  }

  return output;
}

/**
 * Combines title and overview deterministically for content vectorization.
 */
export function tokenizeMediaMetadata(
  title: string | null | undefined,
  overview: string | null | undefined,
  config: TokenizerConfig = DEFAULT_TOKENIZER_CONFIG,
): readonly string[] {
  const combined = `${title ?? ""} ${overview ?? ""}`.trim();
  return tokenizeText(combined, config);
}

/**
 * Computes normalized term frequencies `count(t, d) / |tokens|` deterministically
 * sorted by token key.
 */
export function computeTermFrequencies(
  tokens: readonly string[],
): Readonly<Record<string, number>> {
  if (tokens.length === 0) {
    return {};
  }

  const counts = new Map<string, number>();
  for (const token of tokens) {
    counts.set(token, (counts.get(token) ?? 0) + 1);
  }

  const total = tokens.length;
  const sortedEntries = Array.from(counts.entries())
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([term, count]) => [term, count / total] as const);

  return Object.fromEntries(sortedEntries);
}
