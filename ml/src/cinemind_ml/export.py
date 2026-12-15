from __future__ import annotations

import ctypes
import gc
import json
import sys
import time
import tracemalloc
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from cinemind_ml.audit import (
    build_audit_report,
    build_missing_inputs_audit_report,
    write_audit_reports,
)
from cinemind_ml.collisions import (
    CanonicalInteraction,
    CanonicalInteractionColumns,
    CollisionAuditRecord,
    resolve_causal_collisions_columnar,
)
from cinemind_ml.config import PrepConfig
from cinemind_ml.metadata import (
    CanonicalMediaMetadata,
    load_external_tmdb_metadata_with_stats,
    prepare_canonical_metadata,
)
from cinemind_ml.movielens import (
    ingest_movies_csv,
    ingest_tags_csv,
    iter_validated_ratings_chunks,
    validate_movielens_directory,
)
from cinemind_ml.splitting import (
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    split_user_interactions_chronologically_columnar,
)
from cinemind_ml.tfidf import FrozenTfIdfVocabulary, build_frozen_tfidf_vocabulary
from cinemind_ml.tmdb_mapping import CrosswalkSummary, build_movielens_tmdb_crosswalk


def _get_peak_process_rss_mb() -> float | None:
    """Measures peak OS working set / RSS of the current process when supported."""
    try:
        if sys.platform == "win32":
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE

            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
        else:
            import resource  # POSIX only

            rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform == "darwin":
                return float(rss_kb) / (1024.0 * 1024.0)
            return float(rss_kb) / 1024.0
    except Exception:
        return None
    return None


def export_splits_npz(
    output_dir: Path,
    train: tuple[CanonicalInteraction, ...],
    val: tuple[CanonicalInteraction, ...],
    test: tuple[CanonicalInteraction, ...],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "canonical_splits.npz"

    def _pack(rows: tuple[CanonicalInteraction, ...]) -> dict[str, np.ndarray]:
        return {
            "user_id": np.array([r.ml_user_id for r in rows], dtype=np.int32),
            "tmdb_id": np.array([r.tmdb_id for r in rows], dtype=np.int32),
            "rating": np.array([r.causal_rating for r in rows], dtype=np.float32),
            "timestamp": np.array([r.anchor_timestamp for r in rows], dtype=np.int64),
            "is_positive": np.array([r.is_bpr_positive for r in rows], dtype=np.bool_),
        }

    packed: dict[str, np.ndarray] = {}
    for split_name, rows in (("train", train), ("val", val), ("test", test)):
        for k, arr in _pack(rows).items():
            packed[f"{split_name}_{k}"] = arr

    np.savez(out_path, **packed)
    return out_path


def export_splits_npz_columnar(
    output_dir: Path,
    columns: CanonicalInteractionColumns,
    split_codes: np.ndarray,
) -> Path:
    """Packs train/val/test split arrays directly from columnar buffers."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "canonical_splits.npz"

    packed: dict[str, np.ndarray] = {}
    for split_name, code in (
        ("train", SPLIT_TRAIN),
        ("val", SPLIT_VAL),
        ("test", SPLIT_TEST),
    ):
        mask = split_codes == code
        packed[f"{split_name}_user_id"] = columns.user_id[mask]
        packed[f"{split_name}_tmdb_id"] = columns.tmdb_id[mask]
        packed[f"{split_name}_rating"] = columns.causal_rating[mask]
        packed[f"{split_name}_timestamp"] = columns.anchor_timestamp[mask]
        packed[f"{split_name}_is_positive"] = columns.is_bpr_positive[mask]

    np.savez(out_path, **packed)
    return out_path


def export_frozen_tfidf(
    output_dir: Path,
    vocabulary: FrozenTfIdfVocabulary,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "tfidf_vocab.json"
    out_path.write_text(
        json.dumps(vocabulary.to_ts_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return out_path


def export_crosswalk_and_collision_audits(
    interim_dir: Path,
    crosswalk: CrosswalkSummary,
    collision_audits: tuple[CollisionAuditRecord, ...],
) -> tuple[Path, Path]:
    interim_dir.mkdir(parents=True, exist_ok=True)
    cw_path = interim_dir / "crosswalk_audit.jsonl"
    col_path = interim_dir / "collision_audit.jsonl"

    with cw_path.open("w", encoding="utf-8") as handle:
        for row in crosswalk.audit_rows:
            handle.write(json.dumps(asdict(row), sort_keys=True) + "\n")

    with col_path.open("w", encoding="utf-8") as handle:
        for rec in collision_audits:
            handle.write(json.dumps(asdict(rec), sort_keys=True) + "\n")

    return cw_path, col_path


def export_canonical_metadata(
    processed_dir: Path,
    records: dict[str, CanonicalMediaMetadata],
) -> Path:
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / "canonical_metadata.jsonl"
    with out_path.open("w", encoding="utf-8") as handle:
        for key in sorted(records.keys()):
            handle.write(json.dumps(asdict(records[key]), sort_keys=True) + "\n")
    return out_path


def run_data_preparation_pipeline(config: PrepConfig) -> dict[str, Any]:
    """
    Runs the full deterministic MovieLens + optional TMDB metadata preparation
    pipeline using compact NumPy columnar buffers without training any ML model.
    If raw dataset files are missing, writes an honest `not_run_missing_inputs`
    audit report without fabricating numbers.
    """
    start_time = time.perf_counter()
    use_tracemalloc = bool(config.ingestion.profile_python_memory)
    if use_tracemalloc:
        tracemalloc.start()

    try:
        validation = validate_movielens_directory(config.paths.raw_dir)
        if not validation.valid:
            report = build_missing_inputs_audit_report(config, validation)
            write_audit_reports(config.paths.reports_dir, report)
            return report

        external_load = load_external_tmdb_metadata_with_stats(
            config.paths.tmdb_metadata_path
        )

        # Crosswalk eligibility depends solely on verified MovieLens -> TMDB ID mapping
        # in `links.csv`, never on whether external TMDB metadata is present, partial, or 404.
        crosswalk = build_movielens_tmdb_crosswalk(
            config.paths.raw_dir / "links.csv",
        )

        movies_map, movies_total, movies_skipped = ingest_movies_csv(
            config.paths.raw_dir / "movies.csv"
        )
        tags_summary = ingest_tags_csv(
            config.paths.raw_dir / "tags.csv",
            chunk_size=config.ingestion.chunk_size,
        )

        ratings_total = 0
        ratings_valid = 0
        ratings_skipped = 0

        def _counting_chunks():
            nonlocal ratings_total, ratings_valid, ratings_skipped
            for clean_df, stats in iter_validated_ratings_chunks(
                config.paths.raw_dir / "ratings.csv",
                chunk_size=config.ingestion.chunk_size,
            ):
                ratings_total += stats.total_rows
                ratings_valid += stats.valid_rows
                ratings_skipped += stats.skipped_malformed_rows
                yield clean_df

        collisions = resolve_causal_collisions_columnar(
            _counting_chunks(),
            crosswalk.movie_id_to_tmdb_id,
            config=config.collisions,
        )
        gc.collect()

        splits = split_user_interactions_chronologically_columnar(
            collisions.columns,
            config=config.splitting,
        )

        metadata_result = prepare_canonical_metadata(
            crosswalk=crosswalk,
            movielens_movies=movies_map,
            movielens_tags=tags_summary,
            external_tmdb=external_load.records_by_canonical_id,
            external_load_stats=external_load.stats,
        )

        # Build frozen TF-IDF strictly from training-split unique TMDB IDs (no 25M string set)
        unique_train_tmdb = np.unique(
            splits.columns.tmdb_id[splits.split_codes == SPLIT_TRAIN]
        )
        train_documents: list[tuple[str | None, str | None]] = []
        for tmdb_id_np in unique_train_tmdb.tolist():
            cid = f"movie:{int(tmdb_id_np)}"
            meta = metadata_result.records_by_canonical_id.get(cid)
            if meta is not None:
                train_documents.append((meta.title, meta.overview))

        vocabulary = build_frozen_tfidf_vocabulary(
            documents=train_documents,
            tfidf_config=config.tfidf,
            tokenizer_config=config.tokenizer,
        )

        export_crosswalk_and_collision_audits(
            config.paths.interim_dir,
            crosswalk,
            collisions.collision_audits,
        )
        export_splits_npz_columnar(
            config.paths.processed_dir,
            splits.columns,
            splits.split_codes,
        )
        export_frozen_tfidf(config.paths.processed_dir, vocabulary)
        export_canonical_metadata(
            config.paths.processed_dir,
            metadata_result.records_by_canonical_id,
        )

        peak_tracemalloc_mb: float | None = None
        if use_tracemalloc:
            _, peak_bytes = tracemalloc.get_traced_memory()
            peak_tracemalloc_mb = peak_bytes / (1024.0 * 1024.0)

        peak_rss_mb = _get_peak_process_rss_mb()
        duration = time.perf_counter() - start_time

        report = build_audit_report(
            config=config,
            validation=validation,
            movies_total_rows=movies_total,
            movies_skipped_rows=movies_skipped,
            ratings_total_rows=ratings_total,
            ratings_valid_rows=ratings_valid,
            ratings_skipped_rows=ratings_skipped,
            tags_total_rows=tags_summary.total_rows,
            tags_valid_rows=tags_summary.valid_rows,
            tags_skipped_rows=tags_summary.skipped_malformed_rows,
            crosswalk=crosswalk,
            collisions=collisions,
            splits=splits,
            vocabulary=vocabulary,
            metadata_stats=metadata_result.completeness,
            duration_seconds=duration,
            peak_tracemalloc_mb=peak_tracemalloc_mb,
            peak_rss_mb=peak_rss_mb,
        )
        write_audit_reports(config.paths.reports_dir, report)
        return report
    finally:
        if use_tracemalloc and tracemalloc.is_tracing():
            tracemalloc.stop()
