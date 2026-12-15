from __future__ import annotations

import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cinemind_ml.collisions import (
    CollisionResolutionResult,
    ColumnarCollisionResolutionResult,
)
from cinemind_ml.config import PrepConfig
from cinemind_ml.metadata import MetadataCompletenessStats
from cinemind_ml.movielens import DatasetValidationResult
from cinemind_ml.splitting import (
    ColumnarTemporalSplitResult,
    TemporalSplitResult,
)
from cinemind_ml.tfidf import FrozenTfIdfVocabulary
from cinemind_ml.tmdb_mapping import CrosswalkSummary


def collect_software_versions() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def build_missing_inputs_audit_report(
    config: PrepConfig,
    validation: DatasetValidationResult,
) -> dict[str, Any]:
    return {
        "status": "not_run_missing_inputs",
        "generatedAtUtc": datetime.now(tz=timezone.utc).isoformat(),
        "rawDir": str(config.paths.raw_dir),
        "missingFiles": list(validation.missing_files),
        "schemaErrors": list(validation.schema_errors),
        "softwareVersions": collect_software_versions(),
        "note": "Processing was not performed because required MovieLens input files were missing or invalid.",
    }


def build_audit_report(
    config: PrepConfig,
    validation: DatasetValidationResult,
    movies_total_rows: int,
    movies_skipped_rows: int,
    ratings_total_rows: int,
    ratings_valid_rows: int,
    ratings_skipped_rows: int,
    tags_total_rows: int,
    tags_valid_rows: int,
    tags_skipped_rows: int,
    crosswalk: CrosswalkSummary,
    collisions: CollisionResolutionResult | ColumnarCollisionResolutionResult,
    splits: TemporalSplitResult | ColumnarTemporalSplitResult,
    vocabulary: FrozenTfIdfVocabulary,
    metadata_stats: MetadataCompletenessStats,
    duration_seconds: float,
    peak_tracemalloc_mb: float | None,
    peak_rss_mb: float | None = None,
) -> dict[str, Any]:
    canonical_count = (
        len(collisions.columns)
        if hasattr(collisions, "columns")
        else len(collisions.canonical_interactions)
    )
    return {
        "status": "completed",
        "generatedAtUtc": datetime.now(tz=timezone.utc).isoformat(),
        "softwareVersions": collect_software_versions(),
        "resourceMetrics": {
            "durationSeconds": round(duration_seconds, 4),
            "tracemallocEnabled": peak_tracemalloc_mb is not None,
            "peakPythonTracemallocMb": (
                round(peak_tracemalloc_mb, 3)
                if peak_tracemalloc_mb is not None
                else None
            ),
            "peakProcessRssMb": (
                round(peak_rss_mb, 3) if peak_rss_mb is not None else None
            ),
        },
        "configuration": {
            "chunkSize": config.ingestion.chunk_size,
            "profilePythonMemory": config.ingestion.profile_python_memory,
            "tmdbMetadataConfigured": config.paths.tmdb_metadata_path is not None,
            "positiveRatingThreshold": config.collisions.positive_rating_threshold,
            "excludeThresholdStraddlingConflicts": config.collisions.exclude_threshold_straddling_conflicts,
            "splitRatios": {
                "train": config.splitting.train_ratio,
                "val": config.splitting.val_ratio,
                "test": config.splitting.test_ratio,
                "minUserPositives": config.splitting.min_user_positives,
            },
            "tokenizer": config.tokenizer.to_ts_dict(),
            "tfidf": {
                "versionTag": config.tfidf.version_tag,
                "minDf": config.tfidf.min_df,
                "maxDfRatio": config.tfidf.max_df_ratio,
                "maxVocabSize": config.tfidf.max_vocab_size,
            },
        },
        "inputChecksums": {
            name: asdict(entry)
            for name, entry in sorted(validation.manifests.items())
        },
        "ingestion": {
            "ratings": {
                "totalRows": ratings_total_rows,
                "validRows": ratings_valid_rows,
                "skippedMalformedRows": ratings_skipped_rows,
            },
            "movies": {
                "totalRows": movies_total_rows,
                "validRows": movies_total_rows - movies_skipped_rows,
                "skippedMalformedRows": movies_skipped_rows,
            },
            "tags": {
                "totalRows": tags_total_rows,
                "validRows": tags_valid_rows,
                "skippedMalformedRows": tags_skipped_rows,
            },
        },
        "crosswalk": {
            "totalLinksRows": crosswalk.total_links_rows,
            "mappedMovieCount": crosswalk.mapped_movie_count,
            "mappingCoverage": round(crosswalk.mapping_coverage, 6),
            "unmappedMissingTmdbCount": crosswalk.unmapped_missing_tmdb_count,
            "invalidMovieIdCount": crosswalk.invalid_movie_id_count,
            "invalidTmdbIdCount": crosswalk.invalid_tmdb_id_count,
            "duplicateMovieIdCount": crosswalk.duplicate_movie_id_count,
            "unverifiedTmdbMetadataCount": crosswalk.unverified_tmdb_metadata_count,
            "collisionTmdbCount": crosswalk.collision_tmdb_count,
        },
        "collisions": {
            "rawMappedInteractionsCount": collisions.raw_mapped_interactions_count,
            "unmappedInteractionsDropped": collisions.unmapped_interactions_dropped,
            "canonicalInteractionsCount": canonical_count,
            "collisionGroupCount": collisions.collision_group_count,
            "sameTimestampConflictCount": collisions.same_timestamp_conflict_count,
            "thresholdStraddlingExcludedCount": collisions.threshold_straddling_excluded_count,
            "laterReratingIgnoredCount": collisions.later_rerating_ignored_count,
            "bprPositiveCount": collisions.bpr_positive_count,
            "bprExcludedNegativeOrConflictCount": collisions.bpr_excluded_negative_or_conflict_count,
        },
        "splits": {
            "totalUsers": splits.total_users,
            "sparseTrainOnlyUsers": splits.sparse_train_only_users,
            "train": asdict(splits.train_range),
            "val": asdict(splits.val_range),
            "test": asdict(splits.test_range),
        },
        "vocabulary": {
            "versionTag": vocabulary.version_tag,
            "tokenizerVersion": vocabulary.tokenizer_config.version,
            "corpusSize": vocabulary.corpus_size,
            "termCount": len(vocabulary.terms),
            "unigramCount": vocabulary.unigram_count,
            "bigramCount": vocabulary.bigram_count,
            "candidateTermsBeforeFilter": vocabulary.total_candidate_terms_before_filter,
        },
        "metadataCompleteness": asdict(metadata_stats),
        "metadataEnrichment": {
            "metadataFileConfigured": config.paths.tmdb_metadata_path is not None,
            "metadataFilePresent": metadata_stats.external_metadata_file_present,
            "metadataFetched": metadata_stats.external_total_records > 0,
            "totalMetadataRecords": metadata_stats.external_total_records,
            "successfulRecords": metadata_stats.external_ok_records,
            "notFoundRecords": metadata_stats.external_not_found_records,
            "errorRecords": metadata_stats.external_error_records,
            "duplicateRecords": metadata_stats.external_duplicate_records,
            "invalidRecords": metadata_stats.external_invalid_records,
            "canonicalMatchedOkCount": metadata_stats.with_tmdb_metadata_count,
            "canonicalMissingMetadataCount": metadata_stats.missing_tmdb_metadata_count,
            "canonicalNotFoundCount": metadata_stats.canonical_not_found_count,
            "canonicalErrorCount": metadata_stats.canonical_error_count,
            "canonicalUnfetchedCount": metadata_stats.canonical_unfetched_count,
            "withReleaseDateCount": metadata_stats.with_release_date_count,
            "missingReleaseDateCount": metadata_stats.missing_release_date_count,
            "withRatingCount": metadata_stats.with_rating_count,
            "missingRatingCount": metadata_stats.missing_rating_count,
            "enrichedMissingReleaseDateCount": metadata_stats.enriched_missing_release_date_count,
            "enrichedMissingRatingCount": metadata_stats.enriched_missing_rating_count,
        },
    }


def render_audit_markdown(report: dict[str, Any]) -> str:
    if report.get("status") != "completed":
        return (
            "# CineMind ML Data Preparation Audit\n\n"
            f"- **Status**: `{report.get('status')}`\n"
            f"- **Generated (UTC)**: `{report.get('generatedAtUtc')}`\n"
            f"- **Missing Files**: `{', '.join(report.get('missingFiles', [])) or 'None'}`\n"
            f"- **Note**: {report.get('note', '')}\n"
        )

    cw = report["crosswalk"]
    col = report["collisions"]
    sp = report["splits"]
    voc = report["vocabulary"]
    mc = report["metadataCompleteness"]
    me = report.get("metadataEnrichment", {})
    res = report["resourceMetrics"]

    enrichment_line = (
        f"- External TMDB records: total `{mc.get('external_total_records', 0)}`, "
        f"ok `{mc.get('external_ok_records', 0)}`, "
        f"not_found `{mc.get('external_not_found_records', 0)}`, "
        f"error `{mc.get('external_error_records', 0)}`, "
        f"duplicates `{mc.get('external_duplicate_records', 0)}`, "
        f"invalid `{mc.get('external_invalid_records', 0)}`"
        if me.get("metadataFetched", False)
        else "- External TMDB metadata: not fetched (`0` external records loaded)"
    )

    tm_str = (
        f"{res['peakPythonTracemallocMb']} MB"
        if res.get("peakPythonTracemallocMb") is not None
        else "disabled (--profile-memory off)"
    )
    rss_str = (
        f"{res['peakProcessRssMb']} MB"
        if res.get("peakProcessRssMb") is not None
        else "unavailable"
    )

    return "\n".join(
        [
            "# CineMind ML Data Preparation Audit",
            "",
            f"- **Status**: `{report['status']}`",
            f"- **Generated (UTC)**: `{report['generatedAtUtc']}`",
            f"- **Duration**: `{res['durationSeconds']}s` | **Peak Tracemalloc**: `{tm_str}` | **Peak Process RSS**: `{rss_str}`",
            "",
            "## Crosswalk (`links.csv` -> `movie:{tmdbId}`)",
            f"- Total links rows: `{cw['totalLinksRows']}`",
            f"- Mapped movies: `{cw['mappedMovieCount']}` (`{cw['mappingCoverage'] * 100:.2f}%` coverage)",
            f"- Missing TMDB IDs: `{cw['unmappedMissingTmdbCount']}` | Invalid TMDB IDs: `{cw['invalidTmdbIdCount']}`",
            f"- Collision TMDB IDs (many-to-one): `{cw['collisionTmdbCount']}`",
            "",
            "## Causal Collision Resolution",
            f"- Canonical interactions: `{col['canonicalInteractionsCount']}` (dropped unmapped: `{col['unmappedInteractionsDropped']}`)",
            f"- Collision groups: `{col['collisionGroupCount']}` | Same-ts conflicts: `{col['sameTimestampConflictCount']}` | Threshold-straddling excluded: `{col['thresholdStraddlingExcludedCount']}` | Later re-ratings ignored: `{col['laterReratingIgnoredCount']}`",
            f"- BPR positive interactions: `{col['bprPositiveCount']}` | Excluded negative/conflict: `{col['bprExcludedNegativeOrConflictCount']}`",
            "",
            "## Chronological Splits",
            f"- Users: `{sp['totalUsers']}` (sparse train-only: `{sp['sparseTrainOnlyUsers']}`)",
            f"- Train: `{sp['train']['count']}` ({sp['train']['min_iso_utc']} .. {sp['train']['max_iso_utc']})",
            f"- Val: `{sp['val']['count']}` ({sp['val']['min_iso_utc']} .. {sp['val']['max_iso_utc']})",
            f"- Test: `{sp['test']['count']}` ({sp['test']['min_iso_utc']} .. {sp['test']['max_iso_utc']})",
            "",
            "## Frozen TF-IDF Vocabulary & Metadata",
            f"- Vocab tag: `{voc['versionTag']}` | Tokenizer: `{voc['tokenizerVersion']}` | Corpus docs: `{voc['corpusSize']}` | Terms: `{voc['termCount']}`",
            enrichment_line,
            f"- Metadata completeness: total `{mc['total_canonical_items']}`, with TMDB `{mc['with_tmdb_metadata_count']}`, missing overview `{mc['missing_overview_count']}`, missing genres `{mc['missing_genres_count']}`, missing language `{mc['missing_language_count']}`, missing release date `{mc.get('missing_release_date_count', mc['total_canonical_items'])}`, missing rating `{mc.get('missing_rating_count', mc['total_canonical_items'])}`",
            "",
        ]
    )


def write_audit_reports(
    reports_dir: Path,
    report: dict[str, Any],
) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "audit_report.json"
    md_path = reports_dir / "audit_report.md"

    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_audit_markdown(report), encoding="utf-8")
    return json_path, md_path
