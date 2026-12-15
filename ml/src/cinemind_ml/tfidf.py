from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from cinemind_ml.config import TfIdfConfig, TokenizerConfig
from cinemind_ml.tokenizer import (
    compute_term_frequencies,
    tokenize_media_metadata,
    tokenize_text,
)


@dataclass(frozen=True)
class FrozenTfIdfTerm:
    df: int
    idf: float


@dataclass(frozen=True)
class FrozenTfIdfVocabulary:
    version_tag: str
    tokenizer_config: TokenizerConfig
    corpus_size: int
    terms: dict[str, FrozenTfIdfTerm]
    unigram_count: int
    bigram_count: int
    total_candidate_terms_before_filter: int

    def to_ts_dict(self) -> dict[str, Any]:
        """Exports the exact JSON shape validated by TypeScript `frozenTfIdfFileSchema`."""
        return {
            "versionTag": self.version_tag,
            "tokenizerConfig": self.tokenizer_config.to_ts_dict(),
            "corpusSize": self.corpus_size,
            "terms": {
                term: {"df": entry.df, "idf": entry.idf}
                for term, entry in sorted(self.terms.items())
            },
        }


def compute_smoothed_idf(corpus_size: int, document_frequency: int) -> float:
    """
    Matches TypeScript `computeSmoothedIdf(N, df)`:
    `idf(t) = ln((N + 1) / (df(t) + 1)) + 1`
    """
    if corpus_size <= 0:
        raise ValueError(f"corpus_size must be positive, got {corpus_size}.")
    if document_frequency < 0:
        raise ValueError(
            f"document_frequency must be non-negative, got {document_frequency}."
        )
    return math.log((corpus_size + 1) / (document_frequency + 1)) + 1.0


def build_frozen_tfidf_vocabulary(
    documents: list[tuple[str | None, str | None]] | tuple[tuple[str | None, str | None], ...],
    tfidf_config: TfIdfConfig = TfIdfConfig(),
    tokenizer_config: TokenizerConfig = TokenizerConfig(),
) -> FrozenTfIdfVocabulary:
    """
    Builds a deterministic frozen TF-IDF vocabulary strictly from training-split
    item metadata.
    Tie-breaking when capping at `max_vocab_size`: highest document frequency
    first, then lexicographical `term ASC`; exported dictionary is sorted `term ASC`.
    """
    corpus_size = max(1, len(documents))
    df_counts: dict[str, int] = {}

    for title, overview in documents:
        unique_tokens = set(tokenize_media_metadata(title, overview, tokenizer_config))
        for token in unique_tokens:
            df_counts[token] = df_counts.get(token, 0) + 1

    max_df_allowed = max(1, math.floor(corpus_size * tfidf_config.max_df_ratio))

    filtered: list[tuple[str, int]] = [
        (term, df)
        for term, df in df_counts.items()
        if df >= tfidf_config.min_df and df <= max_df_allowed
    ]

    # Deterministic ranking for vocabulary truncation: (-df, term ASC)
    filtered.sort(key=lambda pair: (-pair[1], pair[0]))
    selected = filtered[: tfidf_config.max_vocab_size]

    # Store final terms sorted lexicographically
    terms: dict[str, FrozenTfIdfTerm] = {}
    unigram_count = 0
    bigram_count = 0

    for term, df in sorted(selected, key=lambda pair: pair[0]):
        terms[term] = FrozenTfIdfTerm(
            df=df,
            idf=compute_smoothed_idf(corpus_size, df),
        )
        if "_" in term:
            bigram_count += 1
        else:
            unigram_count += 1

    return FrozenTfIdfVocabulary(
        version_tag=tfidf_config.version_tag,
        tokenizer_config=tokenizer_config,
        corpus_size=corpus_size,
        terms=terms,
        unigram_count=unigram_count,
        bigram_count=bigram_count,
        total_candidate_terms_before_filter=len(df_counts),
    )


def vectorize_text_with_vocabulary(
    raw_text: str,
    vocabulary: FrozenTfIdfVocabulary,
) -> tuple[dict[str, float], float]:
    """
    Mirrors TypeScript `vectorizeTextWithVocabulary()` for cross-language parity tests.
    """
    tokens = tokenize_text(raw_text, vocabulary.tokenizer_config)
    if not tokens:
        return {}, 0.0

    tf_map = compute_term_frequencies(tokens)
    raw_weights: dict[str, float] = {}

    for term, tf in tf_map.items():
        entry = vocabulary.terms.get(term)
        if entry is None or entry.idf <= 0:
            continue
        raw_weights[term] = tf * entry.idf

    if not raw_weights:
        return {}, 0.0

    sum_sq = sum(v * v for v in raw_weights.values())
    norm = math.sqrt(sum_sq)
    if norm <= 1e-12:
        return {}, 0.0

    normalized = {
        term: raw_weights[term] / norm for term in sorted(raw_weights.keys())
    }
    return normalized, 1.0
