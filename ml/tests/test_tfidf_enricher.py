from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from cinemind_ml.config import TfIdfConfig, TokenizerConfig
from cinemind_ml.metadata import DuplicateExternalMetadataError
from cinemind_ml.tfidf_enricher import (
    build_enriched_training_corpus,
    build_vocabulary_comparison_audit,
    generate_enriched_frozen_tfidf,
    load_trained_movie_ids_from_item_index,
    validate_exported_vocabulary_payload,
)


def _seed_synthetic_enrichment_inputs(
    base: Path,
    *,
    include_duplicate_ckpt: bool = False,
    include_error_ckpt: bool = False,
) -> tuple[Path, Path, Path, Path]:
    base.mkdir(parents=True, exist_ok=True)
    item_index_path = base / "item_index.json"
    ckpt_path = base / "tmdb_checkpoint.jsonl"
    canon_meta_path = base / "canonical_metadata.jsonl"
    baseline_vocab_path = base / "tfidf_vocab.json"

    item_index_path.write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "items": [
                    {"mediaType": "movie", "tmdbId": 10},
                    {"mediaType": "movie", "tmdbId": 20},
                    {"mediaType": "movie", "tmdbId": 30},
                    {"mediaType": "movie", "tmdbId": 40},
                    {"mediaType": "movie", "tmdbId": 50},
                ],
            }
        ),
        encoding="utf-8",
    )

    ckpt_rows = [
        {
            "tmdbId": 10,
            "mediaType": "movie",
            "status": "ok",
            "title": "Neon Heist",
            "overview": "Cybernetic detective investigates neon memory heist.",
            "genreIds": [878, 53],
            "originalLanguage": "en",
        },
        {
            "tmdbId": 20,
            "mediaType": "movie",
            "status": "ok",
            "title": "Le Mépris",
            "overview": "Une histoire néon mémoire détective.",
            "genreIds": [18],
            "originalLanguage": "fr",
        },
        {
            "tmdbId": 30,
            "mediaType": "movie",
            "status": "ok",
            "title": "Brief Tale",
            "overview": "",  # legitimate empty overview
            "genreIds": [35],
            "originalLanguage": "en",
        },
        {
            "tmdbId": 40,
            "mediaType": "movie",
            "status": "ok",
            "title": "Minimal Spark",
            "overview": "Short.",
            "genreIds": [18],
            "originalLanguage": "ja",
        },
        {
            "tmdbId": 50,
            "mediaType": "movie",
            "status": "not_found",
            "httpStatus": 404,
            "title": "Must Ignore This If Present",
            "overview": "Must never leak into fallback",
            "genreIds": [],
            "originalLanguage": "",
        },
    ]
    if include_duplicate_ckpt:
        ckpt_rows.append(
            {
                "tmdbId": 10,
                "mediaType": "movie",
                "status": "ok",
                "title": "Duplicate Attempt",
            }
        )
    if include_error_ckpt:
        ckpt_rows[3]["status"] = "error"

    ckpt_path.write_text(
        "\n".join(json.dumps(r) for r in ckpt_rows) + "\n",
        encoding="utf-8",
    )

    canon_rows = [
        {"canonical_id": "movie:10", "title": "Neon Heist (2020)"},
        {"canonical_id": "movie:20", "title": "Contempt (Le Mépris) (1963)"},
        {"canonical_id": "movie:30", "title": "Brief Tale (1998)"},
        {"canonical_id": "movie:40", "title": "Minimal Spark (2001)"},
        {"canonical_id": "movie:50", "title": "Legitimate MovieLens Fallback Neon (1995)"},
    ]
    canon_meta_path.write_text(
        "\n".join(json.dumps(r) for r in canon_rows) + "\n",
        encoding="utf-8",
    )

    baseline_vocab_path.write_text(
        json.dumps(
            {
                "versionTag": "tfidf-prep-v1.0.0",
                "tokenizerConfig": TokenizerConfig().to_ts_dict(),
                "corpusSize": 5,
                "terms": {
                    "neon": {"df": 2, "idf": math.log((5 + 1) / (2 + 1)) + 1.0},
                },
            }
        ),
        encoding="utf-8",
    )
    return item_index_path, ckpt_path, canon_meta_path, baseline_vocab_path


def test_enriched_corpus_handles_tmdb_ok_not_found_unicode_and_short_overviews(
    tmp_path: Path,
) -> None:
    item_idx, ckpt, canon, baseline = _seed_synthetic_enrichment_inputs(tmp_path / "inputs")
    out_a = tmp_path / "out_a" / "tfidf_vocab.json"
    out_b = tmp_path / "out_b" / "tfidf_vocab.json"

    vocab_a, corpus_a, summary_a = generate_enriched_frozen_tfidf(
        item_index_path=item_idx,
        tmdb_checkpoint_path=ckpt,
        canonical_metadata_path=canon,
        output_vocab_path=out_a,
        version_tag="bpr-ml25m-v1.1.0",
        tfidf_config=TfIdfConfig(
            version_tag="bpr-ml25m-v1.1.0",
            min_df=1,
            max_df_ratio=1.0,
            max_vocab_size=25_000,
        ),
        baseline_vocab_path=baseline,
    )

    assert corpus_a.total_count == 5
    assert corpus_a.tmdb_ok_count == 4
    assert corpus_a.movielens_fallback_count == 1
    assert corpus_a.english_count == 2
    assert corpus_a.non_english_count == 2
    assert corpus_a.unavailable_language_count == 1
    assert corpus_a.empty_overview_count == 2  # movie:30 ok-empty + movie:50 not_found-empty

    rec_by_id = {r.canonical_id: r for r in corpus_a.records}
    # Movie 50 uses strictly MovieLens title and empty overview without fabrication
    assert rec_by_id["movie:50"].title == "Legitimate MovieLens Fallback Neon (1995)"
    assert rec_by_id["movie:50"].overview == ""
    assert rec_by_id["movie:50"].source == "movielens_fallback_not_found"
    # Non-English accented tokens preserved without dropping non-English docs
    assert "mépris" in vocab_a.terms
    assert "neon" in vocab_a.terms

    # Deterministic reproduction to isolated directory gives identical bytes & SHA-256
    _, _, summary_b = generate_enriched_frozen_tfidf(
        item_index_path=item_idx,
        tmdb_checkpoint_path=ckpt,
        canonical_metadata_path=canon,
        output_vocab_path=out_b,
        version_tag="bpr-ml25m-v1.1.0",
        tfidf_config=TfIdfConfig(
            version_tag="bpr-ml25m-v1.1.0",
            min_df=1,
            max_df_ratio=1.0,
            max_vocab_size=25_000,
        ),
        baseline_vocab_path=baseline,
    )
    assert summary_a["sha256"] == summary_b["sha256"]
    assert out_a.read_bytes() == out_b.read_bytes()

    payload = json.loads(out_a.read_text(encoding="utf-8"))
    validate_exported_vocabulary_payload(payload, expected_corpus_size=5)
    assert payload["versionTag"] == "bpr-ml25m-v1.1.0"
    assert payload["tokenizerConfig"]["version"] == "cinemind-tok-v1"
    assert payload["tokenizerConfig"]["stopWordsVersion"] == "en-v1"
    assert list(payload["terms"].keys()) == sorted(payload["terms"].keys())
    for entry in payload["terms"].values():
        assert isinstance(entry["df"], int) and entry["df"] >= 1
        assert math.isfinite(entry["idf"]) and entry["idf"] > 0.0

    audit = build_vocabulary_comparison_audit(
        baseline_vocab_path=baseline,
        enriched_vocab_path=out_a,
        corpus=corpus_a,
        canonical_metadata_path=canon,
    )
    assert audit["baselineTermCount"] == 1
    assert audit["retainedTermsCount"] == 1
    assert audit["newTermsIntroducedCount"] > 0


def test_rejects_duplicate_metadata_error_records_and_protected_overwrites(
    tmp_path: Path,
) -> None:
    item_idx, dup_ckpt, canon, baseline = _seed_synthetic_enrichment_inputs(
        tmp_path / "dup",
        include_duplicate_ckpt=True,
    )
    with pytest.raises(DuplicateExternalMetadataError):
        build_enriched_training_corpus(item_idx, dup_ckpt, canon)

    item_idx_e, err_ckpt, canon_e, _ = _seed_synthetic_enrichment_inputs(
        tmp_path / "err",
        include_error_ckpt=True,
    )
    with pytest.raises(ValueError, match="unresolved error records"):
        build_enriched_training_corpus(item_idx_e, err_ckpt, canon_e)

    item_idx_ok, ok_ckpt, canon_ok, base_ok = _seed_synthetic_enrichment_inputs(
        tmp_path / "prot"
    )
    # Must refuse to overwrite baseline tfidf_vocab.json or write under artifacts/
    with pytest.raises(ValueError, match="protected existing vocabulary"):
        generate_enriched_frozen_tfidf(
            item_index_path=item_idx_ok,
            tmdb_checkpoint_path=ok_ckpt,
            canonical_metadata_path=canon_ok,
            output_vocab_path=base_ok,
            baseline_vocab_path=base_ok,
        )
    with pytest.raises(ValueError, match="artifacts"):
        generate_enriched_frozen_tfidf(
            item_index_path=item_idx_ok,
            tmdb_checkpoint_path=ok_ckpt,
            canonical_metadata_path=canon_ok,
            output_vocab_path=tmp_path / "artifacts" / "bpr-ml25m-v1.1.0" / "tfidf_vocab.json",
        )


def test_workspace_enriched_vocabulary_and_frozen_files_consistent() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    idx_path = ml_root / "data" / "artifacts" / "bpr-ml25m-v1.0.0" / "item_index.json"
    ckpt_path = ml_root / "data" / "interim" / "tmdb_trained_checkpoint.jsonl"
    canon_path = ml_root / "data" / "processed" / "canonical_metadata.jsonl"
    enriched_path = ml_root / "data" / "processed" / "tfidf-enriched-v1.1.0" / "tfidf_vocab.json"
    baseline_path = ml_root / "data" / "processed" / "tfidf_vocab.json"

    if not (idx_path.is_file() and ckpt_path.is_file() and canon_path.is_file() and enriched_path.is_file()):
        pytest.skip("Real local MovieLens+TMDB workspace artifacts not present.")

    trained_ids = load_trained_movie_ids_from_item_index(idx_path)
    assert len(trained_ids) == 51203

    enriched_payload = json.loads(enriched_path.read_text(encoding="utf-8"))
    validate_exported_vocabulary_payload(enriched_payload, expected_corpus_size=51203)
    assert enriched_payload["versionTag"] == "bpr-ml25m-v1.1.0"
    assert enriched_payload["tokenizerConfig"] == TokenizerConfig().to_ts_dict()

    # Baseline remains completely intact
    base_payload = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert base_payload["versionTag"] == "tfidf-prep-v1.0.0"
    assert len(base_payload["terms"]) == 7366
    assert hashlib.sha256(baseline_path.read_bytes()).hexdigest() == (
        "bd29266f5dab3df5c8250453f502abe714c0ab8965877ef2f7ed0f174d3c50f4"
    )
