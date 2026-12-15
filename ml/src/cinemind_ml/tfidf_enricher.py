from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cinemind_ml.config import TfIdfConfig, TokenizerConfig
from cinemind_ml.metadata import load_external_tmdb_metadata_with_stats
from cinemind_ml.tfidf import FrozenTfIdfVocabulary, build_frozen_tfidf_vocabulary
from cinemind_ml.tokenizer import tokenize_media_metadata

DEFAULT_ENRICHED_VERSION_TAG = "bpr-ml25m-v1.1.0"


@dataclass(frozen=True)
class EnrichedCorpusRecord:
    canonical_id: str
    tmdb_id: int
    title: str
    overview: str
    source: str  # "tmdb_ok" | "movielens_fallback_not_found"
    original_language: str


@dataclass(frozen=True)
class EnrichedCorpusBuildResult:
    records: tuple[EnrichedCorpusRecord, ...]
    total_count: int
    tmdb_ok_count: int
    movielens_fallback_count: int
    english_count: int
    non_english_count: int
    unavailable_language_count: int
    empty_overview_count: int


def load_trained_movie_ids_from_item_index(item_index_path: Path) -> tuple[int, ...]:
    if not item_index_path.is_file():
        raise FileNotFoundError(f"Trained item index not found: {item_index_path}")
    payload = json.loads(item_index_path.read_text(encoding="utf-8"))
    raw_items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError(f"Invalid item_index.json structure in {item_index_path}.")

    seen: set[int] = set()
    ordered: list[int] = []
    for entry in raw_items:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid item entry {entry!r} in {item_index_path}.")
        if entry.get("mediaType") != "movie":
            raise ValueError(
                f"Expected strictly 'movie' entries in MovieLens BPR item index, found {entry.get('mediaType')!r}."
            )
        tid = entry.get("tmdbId")
        if not isinstance(tid, int) or isinstance(tid, bool) or tid <= 0:
            raise ValueError(f"Invalid positive integer tmdbId {tid!r} in {item_index_path}.")
        if tid in seen:
            raise ValueError(f"Duplicate tmdbId {tid} in {item_index_path}.")
        seen.add(tid)
        ordered.append(tid)
    return tuple(ordered)


def load_fallback_titles_from_canonical_metadata(
    canonical_metadata_path: Path,
) -> dict[str, str]:
    if not canonical_metadata_path.is_file():
        raise FileNotFoundError(
            f"Canonical metadata fallback file not found: {canonical_metadata_path}"
        )
    titles: dict[str, str] = {}
    for line_no, line in enumerate(
        canonical_metadata_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, dict):
            raise ValueError(f"Line #{line_no}: expected JSON object in {canonical_metadata_path}.")
        cid = obj.get("canonical_id")
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"Line #{line_no}: missing canonical_id in {canonical_metadata_path}.")
        if cid in titles:
            raise ValueError(
                f"Duplicate canonical_id {cid!r} at line #{line_no} in {canonical_metadata_path}."
            )
        title = obj.get("title")
        titles[cid] = title.strip() if isinstance(title, str) else ""
    return titles


def build_enriched_training_corpus(
    item_index_path: Path,
    tmdb_checkpoint_path: Path,
    canonical_metadata_path: Path,
) -> EnrichedCorpusBuildResult:
    """
    Constructs the deterministic 51,203-movie training corpus aligned strictly
    with the trained BPR `item_index.json` without modifying source data or
    fabricating missing descriptions.
    """
    trained_ids = load_trained_movie_ids_from_item_index(item_index_path)
    tmdb_load = load_external_tmdb_metadata_with_stats(
        tmdb_checkpoint_path,
        on_duplicate="error",
        strict=True,
    )
    if tmdb_load.stats.error_records > 0:
        raise ValueError(
            f"TMDB checkpoint contains {tmdb_load.stats.error_records} unresolved error records."
        )
    if tmdb_load.stats.duplicate_records > 0 or tmdb_load.stats.invalid_records > 0:
        raise ValueError("TMDB checkpoint contains duplicate or invalid records.")

    fallback_titles = load_fallback_titles_from_canonical_metadata(canonical_metadata_path)

    records: list[EnrichedCorpusRecord] = []
    tmdb_ok_count = 0
    movielens_fallback_count = 0
    english_count = 0
    non_english_count = 0
    unavailable_language_count = 0
    empty_overview_count = 0

    for tid in trained_ids:
        cid = f"movie:{tid}"
        ext = tmdb_load.records_by_canonical_id.get(cid)
        if ext is None:
            raise ValueError(
                f"Trained item {cid!r} is missing from TMDB checkpoint {tmdb_checkpoint_path}."
            )

        if ext.status == "ok":
            tmdb_ok_count += 1
            title = ext.title.strip() or fallback_titles.get(cid, "").strip()
            if not title:
                raise ValueError(f"Item {cid!r} has empty TMDB and MovieLens title.")
            overview = ext.overview.strip()
            lang = ext.original_language.strip().lower()
            source = "tmdb_ok"
            if lang == "en":
                english_count += 1
            elif lang:
                non_english_count += 1
            else:
                unavailable_language_count += 1
        elif ext.status == "not_found":
            movielens_fallback_count += 1
            title = fallback_titles.get(cid, "").strip()
            if not title:
                raise ValueError(
                    f"Not-found item {cid!r} has no legitimate MovieLens fallback title."
                )
            overview = ""
            lang = ""
            source = "movielens_fallback_not_found"
            unavailable_language_count += 1
        else:
            raise ValueError(
                f"Unexpected metadata status {ext.status!r} for trained item {cid!r}."
            )

        if not overview:
            empty_overview_count += 1

        records.append(
            EnrichedCorpusRecord(
                canonical_id=cid,
                tmdb_id=tid,
                title=title,
                overview=overview,
                source=source,
                original_language=lang,
            )
        )

    return EnrichedCorpusBuildResult(
        records=tuple(records),
        total_count=len(records),
        tmdb_ok_count=tmdb_ok_count,
        movielens_fallback_count=movielens_fallback_count,
        english_count=english_count,
        non_english_count=non_english_count,
        unavailable_language_count=unavailable_language_count,
        empty_overview_count=empty_overview_count,
    )


def validate_exported_vocabulary_payload(
    payload: dict[str, Any],
    *,
    expected_corpus_size: int | None = None,
) -> None:
    required_keys = {"versionTag", "tokenizerConfig", "corpusSize", "terms"}
    if set(payload.keys()) != required_keys:
        raise ValueError(
            f"Vocabulary JSON keys mismatch: expected {sorted(required_keys)}, got {sorted(payload.keys())}."
        )
    if not isinstance(payload["versionTag"], str) or not payload["versionTag"].strip():
        raise ValueError("Vocabulary versionTag must be a non-empty string.")
    corpus_size = payload["corpusSize"]
    if (
        not isinstance(corpus_size, int)
        or isinstance(corpus_size, bool)
        or corpus_size < 1
    ):
        raise ValueError(f"Invalid corpusSize {corpus_size!r}.")
    if expected_corpus_size is not None and corpus_size != expected_corpus_size:
        raise ValueError(
            f"Expected corpusSize {expected_corpus_size}, got {corpus_size}."
        )

    terms = payload["terms"]
    if not isinstance(terms, dict) or not terms:
        raise ValueError("Vocabulary terms map must be a non-empty object.")

    prev_term: str | None = None
    for term, entry in terms.items():
        if not isinstance(term, str) or not term:
            raise ValueError(f"Invalid empty term key {term!r}.")
        if prev_term is not None and term <= prev_term:
            raise ValueError(f"Terms are not strictly sorted lexicographically around {term!r}.")
        prev_term = term
        if not isinstance(entry, dict) or set(entry.keys()) != {"df", "idf"}:
            raise ValueError(f"Invalid entry keys for term {term!r}: {entry!r}")
        df = entry["df"]
        idf = entry["idf"]
        if not isinstance(df, int) or isinstance(df, bool) or df < 0:
            raise ValueError(f"Invalid df {df!r} for term {term!r}.")
        if (
            not isinstance(idf, (int, float))
            or isinstance(idf, bool)
            or not math.isfinite(float(idf))
            or float(idf) <= 0.0
        ):
            raise ValueError(f"Invalid idf {idf!r} for term {term!r}.")


def _atomic_write_json(target_path: Path, payload: dict[str, Any]) -> tuple[int, str]:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    encoded = serialized.encode("utf-8")
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return len(encoded), hashlib.sha256(encoded).hexdigest()


def _guard_safe_output_path(
    output_vocab_path: Path,
    protected_paths: tuple[Path, ...],
) -> None:
    resolved_out = output_vocab_path.resolve()
    for protected in protected_paths:
        if resolved_out == protected.resolve():
            raise ValueError(
                f"Refusing to overwrite protected existing vocabulary path: {output_vocab_path}"
            )
    if "artifacts" in resolved_out.parts:
        raise ValueError(
            f"Task 10.5A must not write inside artifacts directories: {output_vocab_path}"
        )


def generate_enriched_frozen_tfidf(
    *,
    item_index_path: Path,
    tmdb_checkpoint_path: Path,
    canonical_metadata_path: Path,
    output_vocab_path: Path,
    version_tag: str = DEFAULT_ENRICHED_VERSION_TAG,
    tfidf_config: TfIdfConfig | None = None,
    tokenizer_config: TokenizerConfig | None = None,
    baseline_vocab_path: Path | None = None,
) -> tuple[FrozenTfIdfVocabulary, EnrichedCorpusBuildResult, dict[str, Any]]:
    """
    Generates an isolated, deterministic enriched frozen TF-IDF vocabulary over the
    51,203 trained movies without mutating existing frozen outputs or BPR artifacts.
    """
    tok_cfg = tokenizer_config or TokenizerConfig()
    cfg = tfidf_config or TfIdfConfig(version_tag=version_tag)
    if cfg.version_tag != version_tag:
        cfg = TfIdfConfig(
            version_tag=version_tag,
            min_df=cfg.min_df,
            max_df_ratio=cfg.max_df_ratio,
            max_vocab_size=cfg.max_vocab_size,
        )

    protected = [canonical_metadata_path.parent / "tfidf_vocab.json"]
    if baseline_vocab_path is not None:
        protected.append(baseline_vocab_path)
    _guard_safe_output_path(output_vocab_path, tuple(protected))

    corpus = build_enriched_training_corpus(
        item_index_path=item_index_path,
        tmdb_checkpoint_path=tmdb_checkpoint_path,
        canonical_metadata_path=canonical_metadata_path,
    )
    documents = [(rec.title, rec.overview) for rec in corpus.records]

    vocabulary = build_frozen_tfidf_vocabulary(
        documents=documents,
        tfidf_config=cfg,
        tokenizer_config=tok_cfg,
    )
    payload = vocabulary.to_ts_dict()
    validate_exported_vocabulary_payload(
        payload,
        expected_corpus_size=corpus.total_count,
    )
    size_bytes, sha256_hex = _atomic_write_json(output_vocab_path, payload)

    summary: dict[str, Any] = {
        "versionTag": vocabulary.version_tag,
        "outputPath": str(output_vocab_path),
        "sizeBytes": size_bytes,
        "sha256": sha256_hex,
        "corpus": {
            "totalCount": corpus.total_count,
            "tmdbOkCount": corpus.tmdb_ok_count,
            "movielensFallbackCount": corpus.movielens_fallback_count,
            "englishCount": corpus.english_count,
            "nonEnglishCount": corpus.non_english_count,
            "unavailableLanguageCount": corpus.unavailable_language_count,
            "emptyOverviewCount": corpus.empty_overview_count,
        },
        "vocabulary": {
            "termCount": len(vocabulary.terms),
            "unigramCount": vocabulary.unigram_count,
            "bigramCount": vocabulary.bigram_count,
            "candidateTermsBeforeFilter": vocabulary.total_candidate_terms_before_filter,
            "corpusSize": vocabulary.corpus_size,
            "tokenizerConfig": tok_cfg.to_ts_dict(),
            "tfidfConfig": {
                "versionTag": cfg.version_tag,
                "minDf": cfg.min_df,
                "maxDfRatio": cfg.max_df_ratio,
                "maxVocabSize": cfg.max_vocab_size,
            },
        },
    }
    return vocabulary, corpus, summary


def build_vocabulary_comparison_audit(
    baseline_vocab_path: Path,
    enriched_vocab_path: Path,
    corpus: EnrichedCorpusBuildResult,
    canonical_metadata_path: Path,
    tokenizer_config: TokenizerConfig = TokenizerConfig(),
) -> dict[str, Any]:
    """
    Produces a factual comparison audit between existing title-only `tfidf_vocab.json`
    and enriched title+overview `tfidf_vocab.json`.
    """
    base_json = json.loads(baseline_vocab_path.read_text(encoding="utf-8"))
    enr_json = json.loads(enriched_vocab_path.read_text(encoding="utf-8"))
    validate_exported_vocabulary_payload(base_json)
    validate_exported_vocabulary_payload(enr_json)

    base_terms: dict[str, dict[str, float | int]] = base_json["terms"]
    enr_terms: dict[str, dict[str, float | int]] = enr_json["terms"]

    base_set = set(base_terms.keys())
    enr_set = set(enr_terms.keys())
    retained = sorted(base_set & enr_set)
    introduced = sorted(enr_set - base_set)
    removed = sorted(base_set - enr_set)
    union_count = len(base_set | enr_set)

    df_deltas = [
        int(enr_terms[t]["df"]) - int(base_terms[t]["df"])
        for t in retained
    ]
    idf_deltas = [
        float(enr_terms[t]["idf"]) - float(base_terms[t]["idf"])
        for t in retained
    ]

    fallback_titles = load_fallback_titles_from_canonical_metadata(canonical_metadata_path)
    base_token_counts: list[int] = []
    enr_token_counts: list[int] = []
    base_zero_tokens = 0
    enr_zero_tokens = 0

    for rec in corpus.records:
        ml_title = fallback_titles.get(rec.canonical_id, rec.title)
        t_base = tokenize_media_metadata(ml_title, None, tokenizer_config)
        t_enr = tokenize_media_metadata(rec.title, rec.overview, tokenizer_config)
        base_token_counts.append(len(t_base))
        enr_token_counts.append(len(t_enr))
        if not t_base:
            base_zero_tokens += 1
        if not t_enr:
            enr_zero_tokens += 1

    n_docs = len(corpus.records)
    return {
        "baselineVersionTag": base_json["versionTag"],
        "enrichedVersionTag": enr_json["versionTag"],
        "baselineTermCount": len(base_set),
        "enrichedTermCount": len(enr_set),
        "newTermsIntroducedCount": len(introduced),
        "retainedTermsCount": len(retained),
        "removedTermsCount": len(removed),
        "overlapPctOfBaseline": round(100.0 * len(retained) / len(base_set), 4)
        if base_set
        else 0.0,
        "overlapPctOfEnriched": round(100.0 * len(retained) / len(enr_set), 4)
        if enr_set
        else 0.0,
        "jaccardOverlapPct": round(100.0 * len(retained) / union_count, 4)
        if union_count
        else 0.0,
        "sampleNewTerms": introduced[:15],
        "sampleRemovedTerms": removed[:15],
        "sharedTermDfDelta": {
            "increasedCount": sum(1 for d in df_deltas if d > 0),
            "unchangedCount": sum(1 for d in df_deltas if d == 0),
            "decreasedCount": sum(1 for d in df_deltas if d < 0),
            "min": min(df_deltas) if df_deltas else 0,
            "median": float(statistics.median(df_deltas)) if df_deltas else 0.0,
            "mean": round(sum(df_deltas) / len(df_deltas), 3) if df_deltas else 0.0,
            "max": max(df_deltas) if df_deltas else 0,
        },
        "sharedTermIdfDelta": {
            "min": round(min(idf_deltas), 6) if idf_deltas else 0.0,
            "median": round(float(statistics.median(idf_deltas)), 6) if idf_deltas else 0.0,
            "mean": round(sum(idf_deltas) / len(idf_deltas), 6) if idf_deltas else 0.0,
            "max": round(max(idf_deltas), 6) if idf_deltas else 0.0,
        },
        "tokenStatistics": {
            "documentCount": n_docs,
            "baselineTitleOnlyMeanTokens": round(sum(base_token_counts) / n_docs, 3)
            if n_docs
            else 0.0,
            "enrichedTitlePlusOverviewMeanTokens": round(
                sum(enr_token_counts) / n_docs, 3
            )
            if n_docs
            else 0.0,
            "baselineZeroTokenDocuments": base_zero_tokens,
            "enrichedZeroTokenDocuments": enr_zero_tokens,
        },
        "languageCoverage": {
            "totalDocuments": corpus.total_count,
            "englishCount": corpus.english_count,
            "englishPct": round(100.0 * corpus.english_count / corpus.total_count, 4),
            "nonEnglishCount": corpus.non_english_count,
            "nonEnglishPct": round(
                100.0 * corpus.non_english_count / corpus.total_count, 4
            ),
            "unavailableLanguageCount": corpus.unavailable_language_count,
            "unavailableLanguagePct": round(
                100.0 * corpus.unavailable_language_count / corpus.total_count, 4
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ml_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Build enriched frozen TF-IDF vocabulary for trained MovieLens+TMDB movies (Task 10.5A)."
    )
    parser.add_argument(
        "--item-index",
        type=Path,
        default=ml_root / "data" / "artifacts" / "bpr-ml25m-v1.0.0" / "item_index.json",
    )
    parser.add_argument(
        "--tmdb-checkpoint",
        type=Path,
        default=ml_root / "data" / "interim" / "tmdb_trained_checkpoint.jsonl",
    )
    parser.add_argument(
        "--canonical-metadata",
        type=Path,
        default=ml_root / "data" / "processed" / "canonical_metadata.jsonl",
    )
    parser.add_argument(
        "--baseline-vocab",
        type=Path,
        default=ml_root / "data" / "processed" / "tfidf_vocab.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ml_root
        / "data"
        / "processed"
        / "tfidf-enriched-v1.1.0"
        / "tfidf_vocab.json",
    )
    parser.add_argument(
        "--version-tag",
        type=str,
        default=DEFAULT_ENRICHED_VERSION_TAG,
    )
    parser.add_argument("--min-df", type=int, default=3)
    parser.add_argument("--max-df-ratio", type=float, default=0.60)
    parser.add_argument("--max-vocab-size", type=int, default=25_000)
    args = parser.parse_args(argv)

    _, corpus, summary = generate_enriched_frozen_tfidf(
        item_index_path=args.item_index,
        tmdb_checkpoint_path=args.tmdb_checkpoint,
        canonical_metadata_path=args.canonical_metadata,
        output_vocab_path=args.output,
        version_tag=args.version_tag,
        tfidf_config=TfIdfConfig(
            version_tag=args.version_tag,
            min_df=args.min_df,
            max_df_ratio=args.max_df_ratio,
            max_vocab_size=args.max_vocab_size,
        ),
        tokenizer_config=TokenizerConfig(),
        baseline_vocab_path=args.baseline_vocab,
    )
    if args.baseline_vocab.is_file():
        summary["comparison"] = build_vocabulary_comparison_audit(
            baseline_vocab_path=args.baseline_vocab,
            enriched_vocab_path=args.output,
            corpus=corpus,
            canonical_metadata_path=args.canonical_metadata,
            tokenizer_config=TokenizerConfig(),
        )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
