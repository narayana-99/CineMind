import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { z } from "zod";
import {
  computeTermFrequencies,
  DEFAULT_TOKENIZER_CONFIG,
  normalizeText,
  tokenizeMediaMetadata,
  tokenizeText,
} from "@/lib/ml/tokenizer";
import {
  buildEphemeralTestVocabulary,
  computeSmoothedIdf,
  computeVectorL2Norm,
  EphemeralVocabularyForbiddenError,
  FEATURE_WEIGHTS,
  type FrozenTfIdfVocabulary,
  InvalidFrozenVocabularyError,
  validateFrozenVocabulary,
  vectorizeMediaItem,
  vectorizeTextWithVocabulary,
} from "@/lib/ml/vectorizer";

function makeFrozenVocabulary(): FrozenTfIdfVocabulary {
  const N = 100;
  return Object.freeze({
    versionTag: "vocab-v1.0.0",
    tokenizerConfig: DEFAULT_TOKENIZER_CONFIG,
    corpusSize: N,
    terms: Object.freeze({
      dream: Object.freeze({ df: 4, idf: computeSmoothedIdf(N, 4) }),
      heist: Object.freeze({ df: 9, idf: computeSmoothedIdf(N, 9) }),
      space: Object.freeze({ df: 19, idf: computeSmoothedIdf(N, 19) }),
      time: Object.freeze({ df: 24, idf: computeSmoothedIdf(N, 24) }),
    }),
  });
}

describe("Phase 3.3.1 Tokenizer & Versioned TF-IDF Vectorizer", () => {
  const originalNodeEnv = process.env.NODE_ENV;

  afterEach(() => {
    (process.env as Record<string, string | undefined>).NODE_ENV =
      originalNodeEnv;
  });

  describe("Tokenizer", () => {
    it("is strictly deterministic across repeated calls", () => {
      const sample = "Inception: A mind-bending sci-fi heist inside dreams!";
      const first = tokenizeText(sample);
      const second = tokenizeText(sample);

      expect(first).toEqual(second);
      expect(computeTermFrequencies(first)).toEqual(
        computeTermFrequencies(second),
      );
    });

    it("normalizes case, Unicode, apostrophes, punctuation, and min token length", () => {
      expect(normalizeText("It's Don’t-Stop! 2049, A.I. #1")).toBe(
        "its dont stop 2049 a i 1",
      );

      const tokens = tokenizeText("It's Don’t-Stop! 2049, A.I. #1");
      // Single-char tokens ("a", "i", "1") and stop-word ("its") filtered; "2049" kept
      expect(tokens).toEqual(["dont", "stop", "2049"]);
    });

    it("filters English stop-words and supports extraStopWords or disabled stop-words", () => {
      const withDefaults = tokenizeText("The Matrix is in a simulated world");
      expect(withDefaults).toEqual(["matrix", "simulated", "world"]);

      const withExtra = tokenizeText("The Matrix is in a simulated world", {
        ...DEFAULT_TOKENIZER_CONFIG,
        extraStopWords: ["world"],
      });
      expect(withExtra).toEqual(["matrix", "simulated"]);

      const withoutStopWords = tokenizeText("The Matrix is in", {
        ...DEFAULT_TOKENIZER_CONFIG,
        removeStopWords: false,
      });
      expect(withoutStopWords).toEqual(["the", "matrix", "is", "in"]);
    });

    it("supports unigram-only and unigram+bigram configurations", () => {
      const unigrams = tokenizeMediaMetadata(
        "Dark",
        "Time travel mystery in small town",
      );
      expect(unigrams).toEqual([
        "dark",
        "time",
        "travel",
        "mystery",
        "small",
        "town",
      ]);

      const withBigrams = tokenizeMediaMetadata(
        "Dark",
        "Time travel mystery",
        {
          ...DEFAULT_TOKENIZER_CONFIG,
          ngramRange: [1, 2],
        },
      );
      expect(withBigrams).toEqual([
        "dark",
        "time",
        "travel",
        "mystery",
        "dark_time",
        "time_travel",
        "travel_mystery",
      ]);
    });
  });

  describe("Versioned TF-IDF Vectorizer", () => {
    it("computes smoothed IDF and L2-normalized TF-IDF vectors from frozen vocabulary", () => {
      const vocab = makeFrozenVocabulary();
      expect(computeSmoothedIdf(100, 4)).toBeCloseTo(
        Math.log(101 / 5) + 1,
        10,
      );

      const vec = vectorizeTextWithVocabulary(
        "A dream heist in deep dream space",
        vocab,
      );

      // Matched tokens: dream (tf=2/5), heist (tf=1/5), space (tf=1/5); "deep" is OOV
      const rawDream = (2 / 5) * vocab.terms.dream!.idf;
      const rawHeist = (1 / 5) * vocab.terms.heist!.idf;
      const rawSpace = (1 / 5) * vocab.terms.space!.idf;
      const expectedNorm = Math.sqrt(
        rawDream ** 2 + rawHeist ** 2 + rawSpace ** 2,
      );

      expect(vec.l2Norm).toBeCloseTo(1, 10);
      expect(computeVectorL2Norm(vec.terms)).toBeCloseTo(1, 10);
      expect(vec.terms.dream).toBeCloseTo(rawDream / expectedNorm, 10);
      expect(vec.terms.heist).toBeCloseTo(rawHeist / expectedNorm, 10);
      expect(vec.terms.space).toBeCloseTo(rawSpace / expectedNorm, 10);
      expect(vec.terms.deep).toBeUndefined();
    });

    it("handles empty text, stop-word-only text, and OOV-only text with zero-norm vectors", () => {
      const vocab = makeFrozenVocabulary();

      expect(vectorizeTextWithVocabulary("", vocab)).toEqual({
        terms: {},
        l2Norm: 0,
      });
      expect(vectorizeTextWithVocabulary("the and is of", vocab)).toEqual({
        terms: {},
        l2Norm: 0,
      });
      expect(
        vectorizeTextWithVocabulary("quantum teleportation alien", vocab),
      ).toEqual({
        terms: {},
        l2Norm: 0,
      });
    });

    it("handles JS prototype property names safely during vocabulary lookup", () => {
      const vocab = makeFrozenVocabulary();
      const vec = vectorizeTextWithVocabulary(
        "constructor toString valueOf __proto__ dream",
        vocab,
      );
      expect(Object.keys(vec.terms)).toEqual(["dream"]);
      expect(vec.l2Norm).toBeCloseTo(1, 10);
    });

    it("vectorizes newly released TMDB titles without mutating the frozen vocabulary", () => {
      const vocab = makeFrozenVocabulary();
      const snapshotBefore = JSON.stringify(vocab);

      const newMovie = vectorizeMediaItem(
        {
          tmdbId: 999001,
          mediaType: "movie",
          title: "Chrono Heist 2027",
          overview: "An original space heist with brandnewterm.",
          genreIds: [878, 28],
          originalLanguage: "en",
        },
        vocab,
      );

      expect(JSON.stringify(vocab)).toBe(snapshotBefore);
      expect(Object.keys(newMovie.text.terms)).toEqual(["heist", "space"]);
      expect(newMovie.text.l2Norm).toBeCloseTo(1, 10);

      // Brand-new title with 100% OOV text still gets valid Genre + Language vector
      const oovNewMovie = vectorizeMediaItem(
        {
          tmdbId: 999002,
          mediaType: "tv",
          title: "Completely Novel Title",
          overview: "Unseen keywords xyzzy plugh.",
          genreIds: [10765],
          originalLanguage: "ko",
        },
        vocab,
      );
      expect(oovNewMovie.text).toEqual({ terms: {}, l2Norm: 0 });
      expect(oovNewMovie.l2Norm).toBeCloseTo(
        Math.sqrt(FEATURE_WEIGHTS.genre ** 2 + FEATURE_WEIGHTS.language ** 2),
        8,
      );
    });

    it("reuses 70/30 exact/canonical genre representation and scales sub-vectors properly", () => {
      const vocab = makeFrozenVocabulary();
      const vector = vectorizeMediaItem(
        {
          tmdbId: 27205,
          mediaType: "movie",
          title: "Inception",
          overview: "Dream heist.",
          genreIds: [878],
          originalLanguage: "en",
        },
        vocab,
      );

      expect(vector.genre.exactDimensions["genre:878"]).toBeCloseTo(0.7, 6);
      expect(
        vector.genre.canonicalDimensions["canon:sci_fi_fantasy"],
      ).toBeCloseTo(0.3, 6);
      expect(vector.language.dimensions).toEqual({ "lang:en": 1 });

      // Sub-vectors carry weights 2.5 (genre), 1.5 (text), 1.0 (language)
      const expectedCombinedNorm = Math.sqrt(
        FEATURE_WEIGHTS.genre ** 2 +
          FEATURE_WEIGHTS.text ** 2 +
          FEATURE_WEIGHTS.language ** 2,
      );
      expect(vector.l2Norm).toBeCloseTo(expectedCombinedNorm, 8);
    });
  });

  describe("Production Safeguards & Fallback", () => {
    it("supports Genre/Language fallback cleanly when frozen vocabulary is null", () => {
      const fallbackVec = vectorizeMediaItem(
        {
          tmdbId: 1396,
          mediaType: "tv",
          title: "Breaking Bad",
          overview: "Chemistry teacher.",
          genreIds: [18, 80],
          originalLanguage: "en",
        },
        null,
      );

      expect(fallbackVec.text).toEqual({ terms: {}, l2Norm: 0 });
      expect(fallbackVec.genre.exactDimensions["genre:18"]).toBeGreaterThan(0);
      expect(fallbackVec.language.dimensions).toEqual({ "lang:en": 1 });
      expect(fallbackVec.l2Norm).toBeCloseTo(
        Math.sqrt(FEATURE_WEIGHTS.genre ** 2 + FEATURE_WEIGHTS.language ** 2),
        8,
      );
    });

    it("rejects invalid frozen vocabularies", () => {
      expect(() =>
        vectorizeTextWithVocabulary("dream", {
          versionTag: "",
          tokenizerConfig: DEFAULT_TOKENIZER_CONFIG,
          corpusSize: 10,
          terms: {},
        }),
      ).toThrow(InvalidFrozenVocabularyError);
    });

    it("allows ephemeral corpus vocabulary in test mode and strictly forbids it in production", () => {
      (process.env as Record<string, string | undefined>).NODE_ENV = "test";
      const testVocab = buildEphemeralTestVocabulary([
        { title: "Inception", overview: "Dream heist" },
        { title: "Interstellar", overview: "Space time" },
      ]);
      expect(testVocab.corpusSize).toBe(2);
      expect(testVocab.terms.dream?.df).toBe(1);

      (process.env as Record<string, string | undefined>).NODE_ENV =
        "production";
      expect(() =>
        buildEphemeralTestVocabulary([
          { title: "Inception", overview: "Dream heist" },
        ]),
      ).toThrow(EphemeralVocabularyForbiddenError);
    });

    it("validates generated enriched frozen vocabulary against TS frozenTfIdfFileSchema contract", () => {
      const enrichedPath = path.resolve(
        process.cwd(),
        "ml",
        "data",
        "processed",
        "tfidf-enriched-v1.1.0",
        "tfidf_vocab.json",
      );
      if (!fs.existsSync(enrichedPath)) {
        return;
      }

      const raw = JSON.parse(fs.readFileSync(enrichedPath, "utf8")) as unknown;
      const schema = z
        .object({
          versionTag: z.string().regex(/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/),
          tokenizerConfig: z
            .object({
              version: z.literal(DEFAULT_TOKENIZER_CONFIG.version),
              lowercase: z.boolean(),
              minTokenLength: z.number().int().min(1).max(16),
              maxTokenLength: z.number().int().min(2).max(128),
              removeStopWords: z.boolean(),
              stopWordsVersion: z.string().trim().min(1).max(32),
              ngramRange: z.tuple([z.literal(1), z.literal(1)]),
              stripApostrophes: z.boolean(),
            })
            .strict(),
          corpusSize: z.literal(51_203),
          terms: z.record(
            z.string(),
            z
              .object({
                df: z.number().int().min(0),
                idf: z.number().finite().positive(),
              })
              .strict(),
          ),
        })
        .strict();

      const parsed = schema.parse(raw);
      expect(parsed.versionTag).toBe("bpr-ml25m-v1.1.0");
      expect(parsed.tokenizerConfig).toEqual(DEFAULT_TOKENIZER_CONFIG);
      expect(Object.keys(parsed.terms).length).toBe(25_000);

      const validated = validateFrozenVocabulary(parsed);
      const sampleVec = vectorizeMediaItem(
        {
          tmdbId: 27205,
          mediaType: "movie",
          title: "Inception",
          overview: "A thief steals secrets from dreams during sleep.",
          genreIds: [28, 878, 12],
          originalLanguage: "en",
        },
        validated,
      );
      expect(sampleVec.text.l2Norm).toBeCloseTo(1, 6);
    });
  });
});
