from __future__ import annotations

import re
import unicodedata

from cinemind_ml.config import TokenizerConfig

DEFAULT_ENGLISH_STOP_WORDS: tuple[str, ...] = (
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
)

_APOSTROPHE_RE = re.compile(r"[\u2018\u2019']")
_MULTI_SPACE_RE = re.compile(r"\s+")


def _is_unicode_letter_or_number(ch: str) -> bool:
    """Matches Unicode `\\p{L}` or `\\p{N}` identically to ECMAScript regex."""
    cat = unicodedata.category(ch)
    return cat[0] in ("L", "N")


def _replace_non_alnum_with_space(text: str) -> str:
    if text.isascii():
        # Fast path for ASCII: keep only ASCII letters & digits
        return re.sub(r"[^a-zA-Z0-9]+", " ", text).strip()

    chars: list[str] = []
    prev_space = False
    for ch in text:
        if _is_unicode_letter_or_number(ch):
            chars.append(ch)
            prev_space = False
        else:
            if not prev_space:
                chars.append(" ")
                prev_space = True
    return "".join(chars).strip()


def _build_stop_word_set(config: TokenizerConfig) -> frozenset[str]:
    if not config.remove_stop_words:
        return frozenset()
    extras = (
        w.strip().lower() if config.lowercase else w.strip()
        for w in config.extra_stop_words
    )
    return frozenset((*DEFAULT_ENGLISH_STOP_WORDS, *extras))


def normalize_text(
    raw_text: str,
    config: TokenizerConfig = TokenizerConfig(),
) -> str:
    """
    Exact 1:1 Python mirror of TypeScript `normalizeText()` in `lib/ml/tokenizer.ts`.
    """
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFKC", raw_text)
    if config.lowercase:
        text = text.lower()
    if config.strip_apostrophes:
        text = _APOSTROPHE_RE.sub("", text)

    return _replace_non_alnum_with_space(text)


def tokenize_text(
    raw_text: str,
    config: TokenizerConfig = TokenizerConfig(),
) -> tuple[str, ...]:
    """
    Exact 1:1 Python mirror of TypeScript `tokenizeText()` in `lib/ml/tokenizer.ts`.
    """
    normalized = normalize_text(raw_text, config)
    if not normalized:
        return ()

    stop_words = _build_stop_word_set(config)
    raw_parts = _MULTI_SPACE_RE.split(normalized)
    unigrams: list[str] = []

    for part in raw_parts:
        if len(part) < config.min_token_length or len(part) > config.max_token_length:
            continue
        if config.remove_stop_words and part in stop_words:
            continue
        unigrams.append(part)

    if not unigrams:
        return ()

    min_n, max_n = config.ngram_range
    output: list[str] = []

    if min_n <= 1 <= max_n:
        output.extend(unigrams)

    if max_n >= 2 and len(unigrams) >= 2:
        for i in range(len(unigrams) - 1):
            output.append(f"{unigrams[i]}_{unigrams[i + 1]}")

    return tuple(output)


def tokenize_media_metadata(
    title: str | None,
    overview: str | None,
    config: TokenizerConfig = TokenizerConfig(),
) -> tuple[str, ...]:
    combined = f"{title or ''} {overview or ''}".strip()
    return tokenize_text(combined, config)


def compute_term_frequencies(tokens: tuple[str, ...] | list[str]) -> dict[str, float]:
    if not tokens:
        return {}
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    total = len(tokens)
    return {term: counts[term] / total for term in sorted(counts.keys())}
