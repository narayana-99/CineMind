from __future__ import annotations

import json
from pathlib import Path

import pytest

from cinemind_ml.config import TfIdfConfig, TokenizerConfig
from cinemind_ml.tfidf import (
    build_frozen_tfidf_vocabulary,
    compute_smoothed_idf,
    vectorize_text_with_vocabulary,
)
from cinemind_ml.tokenizer import (
    compute_term_frequencies,
    normalize_text,
    tokenize_media_metadata,
    tokenize_text,
)

GOLDEN_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "tokenizer_golden_cases.json"


def _config_from_dict(raw: dict) -> TokenizerConfig:
    return TokenizerConfig(
        version=raw["version"],
        lowercase=raw["lowercase"],
        min_token_length=raw["minTokenLength"],
        max_token_length=raw["maxTokenLength"],
        remove_stop_words=raw["removeStopWords"],
        stop_words_version=raw["stopWordsVersion"],
        ngram_range=tuple(raw["ngramRange"]),  # type: ignore[arg-type]
        strip_apostrophes=raw["stripApostrophes"],
    )


def test_golden_tokenizer_fixtures_and_determinism() -> None:
    payload = json.loads(GOLDEN_FIXTURE_PATH.read_text(encoding="utf-8"))
    for case in payload["cases"]:
        cfg = _config_from_dict(case["config"])
        norm_a = normalize_text(case["rawText"], cfg)
        norm_b = normalize_text(case["rawText"], cfg)
        assert norm_a == norm_b == case["expectedNormalized"], case["id"]

        toks_a = tokenize_text(case["rawText"], cfg)
        toks_b = tokenize_text(case["rawText"], cfg)
        assert toks_a == toks_b == tuple(case["expectedTokens"]), case["id"]


def test_frozen_tfidf_determinism_tie_breaking_and_l2_norm() -> None:
    payload = json.loads(GOLDEN_FIXTURE_PATH.read_text(encoding="utf-8"))
    docs = [(item["title"], item["overview"]) for item in payload["corpus"]]

    tfidf_cfg = TfIdfConfig(
        version_tag="test-tfidf-v1",
        min_df=1,
        max_df_ratio=1.0,
        max_vocab_size=8,
    )
    tok_cfg = TokenizerConfig()

    vocab_a = build_frozen_tfidf_vocabulary(docs, tfidf_cfg, tok_cfg)
    vocab_b = build_frozen_tfidf_vocabulary(docs, tfidf_cfg, tok_cfg)
    assert vocab_a.to_ts_dict() == vocab_b.to_ts_dict()
    assert len(vocab_a.terms) <= 8
    assert vocab_a.corpus_size == 3

    # Verify exact smoothed IDF formula matches TypeScript
    for entry in vocab_a.terms.values():
        assert entry.idf == pytest.approx(compute_smoothed_idf(3, entry.df))

    # Vectorize probe query with uncapped vocab and verify golden weights + L2 unit norm
    full_vocab = build_frozen_tfidf_vocabulary(
        docs,
        TfIdfConfig(version_tag="parity-test-v1", min_df=1, max_df_ratio=1.0, max_vocab_size=64),
        tok_cfg,
    )
    vec, norm = vectorize_text_with_vocabulary(payload["probeQuery"], full_vocab)
    assert len(vec) > 0
    assert norm == pytest.approx(1.0)
    expected_vec = payload["expectedProbeVector"]
    assert set(vec.keys()) == set(expected_vec.keys())
    for k, expected_w in expected_vec.items():
        assert vec[k] == pytest.approx(expected_w, abs=1e-12)

    # Empty / OOV-only text yields zero vector safely
    empty_vec, empty_norm = vectorize_text_with_vocabulary("xyzzy nonexistenttoken", vocab_a)
    assert empty_vec == {}
    assert empty_norm == 0.0


def test_tokenize_media_metadata_handles_missing_fields_without_fabrication() -> None:
    assert tokenize_media_metadata(None, None) == ()
    assert tokenize_media_metadata("   ", None) == ()
    assert tokenize_media_metadata("Alien", None) == ("alien",)
    tf = compute_term_frequencies(["alien", "alien", "ship"])
    assert tf["alien"] == pytest.approx(2 / 3)
    assert tf["ship"] == pytest.approx(1 / 3)
