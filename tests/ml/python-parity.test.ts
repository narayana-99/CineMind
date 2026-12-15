import fs from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

import {
  DEFAULT_TOKENIZER_CONFIG,
  normalizeText,
  tokenizeMediaMetadata,
  tokenizeText,
  type TokenizerConfig,
} from "@/lib/ml/tokenizer";
import {
  buildEphemeralTestVocabulary,
  computeSmoothedIdf,
  validateFrozenVocabulary,
  vectorizeTextWithVocabulary,
} from "@/lib/ml/vectorizer";

interface GoldenCase {
  id: string;
  rawText: string;
  config: TokenizerConfig;
  expectedNormalized: string;
  expectedTokens: string[];
}

interface GoldenFixture {
  cases: GoldenCase[];
  corpus: Array<{ title: string; overview: string }>;
  probeQuery: string;
  expectedProbeVector: Record<string, number>;
}

function loadGoldenFixture(): GoldenFixture {
  const fixturePath = path.resolve(
    process.cwd(),
    "ml",
    "tests",
    "fixtures",
    "tokenizer_golden_cases.json",
  );
  return JSON.parse(fs.readFileSync(fixturePath, "utf-8")) as GoldenFixture;
}

describe("Python <-> TypeScript tokenizer & TF-IDF parity", () => {
  it("matches every Python golden normalization and tokenization fixture", () => {
    const fixture = loadGoldenFixture();

    for (const entry of fixture.cases) {
      expect(normalizeText(entry.rawText, entry.config), entry.id).toBe(
        entry.expectedNormalized,
      );
      expect(tokenizeText(entry.rawText, entry.config), entry.id).toEqual(
        entry.expectedTokens,
      );
    }
  });

  it("produces schema-compatible frozen TF-IDF files matching Python formulas", () => {
    const fixture = loadGoldenFixture();

    const vocab = buildEphemeralTestVocabulary(
      fixture.corpus.map((doc) => ({
        title: doc.title,
        overview: doc.overview,
      })),
      {
        versionTag: "parity-test-v1",
        tokenizerConfig: DEFAULT_TOKENIZER_CONFIG,
        minDocumentFrequency: 1,
      },
    );

    const validated = validateFrozenVocabulary(vocab);
    expect(validated.corpusSize).toBe(3);
    expect(validated.tokenizerConfig).toEqual(DEFAULT_TOKENIZER_CONFIG);

    // Every exported term entry matches Python's `{ df, idf }` contract
    for (const [term, termEntry] of Object.entries(validated.terms)) {
      expect(term.length).toBeGreaterThanOrEqual(2);
      expect(Number.isInteger(termEntry.df)).toBe(true);
      expect(termEntry.idf).toBeCloseTo(
        computeSmoothedIdf(validated.corpusSize, termEntry.df),
        12,
      );
    }

    const docTokens = tokenizeMediaMetadata(
      fixture.corpus[0]?.title,
      fixture.corpus[0]?.overview,
      DEFAULT_TOKENIZER_CONFIG,
    );
    expect(docTokens.length).toBeGreaterThan(0);

    const vector = vectorizeTextWithVocabulary(fixture.probeQuery, validated);
    expect(Object.keys(vector.terms).sort()).toEqual(
      Object.keys(fixture.expectedProbeVector).sort(),
    );
    for (const [term, expectedWeight] of Object.entries(
      fixture.expectedProbeVector,
    )) {
      expect(vector.terms[term]).toBeCloseTo(expectedWeight, 12);
    }
    expect(vector.l2Norm).toBeCloseTo(1.0, 12);
  });
});
