from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from cinemind_ml.cli import main as cli_main
from cinemind_ml.config import (
    CollisionConfig,
    DatasetPathsConfig,
    IngestionConfig,
    PrepConfig,
    SplitConfig,
    TfIdfConfig,
    TokenizerConfig,
    load_prep_config,
)
from cinemind_ml.export import run_data_preparation_pipeline


def _seed_synthetic_workspace(base: Path) -> PrepConfig:
    raw = base / "raw"
    interim = base / "interim"
    processed = base / "processed"
    reports = base / "reports"
    raw.mkdir(parents=True, exist_ok=True)

    (raw / "movies.csv").write_text(
        "movieId,title,genres\n"
        "1,Neon Horizon (2020),Sci-Fi|Thriller\n"
        "2,Silent Orbit (2021),Sci-Fi|Drama\n"
        "3,Cybernetic Dawn (2022),Action|Sci-Fi\n"
        "4,Crimson Valley (2019),Drama\n"
        "5,Glass Harbor (2018),Mystery\n"
        "6,Alt Neon Release (2020),Sci-Fi\n",
        encoding="utf-8",
    )
    (raw / "links.csv").write_text(
        "movieId,imdbId,tmdbId\n"
        "1,0001,1001\n"
        "2,0002,1002\n"
        "3,0003,1003\n"
        "4,0004,1004\n"
        "5,0005,1005\n"
        "6,0006,1001\n",  # Collides onto tmdbId 1001
        encoding="utf-8",
    )
    (raw / "tags.csv").write_text(
        "userId,movieId,tag,timestamp\n"
        "10,1,cyberpunk,1700000010\n",
        encoding="utf-8",
    )
    # User 10 rates 5 distinct canonical items across chronological timestamps
    (raw / "ratings.csv").write_text(
        "userId,movieId,rating,timestamp\n"
        "10,1,4.0,1700000100\n"
        "10,6,4.5,1700000200\n"  # Later duplicate onto tmdb 1001 ignored
        "10,2,4.5,1700000300\n"
        "10,3,5.0,1700000400\n"
        "10,4,4.0,1700000500\n"
        "10,5,4.5,1700000600\n",
        encoding="utf-8",
    )
    tmdb_meta_path = base / "tmdb_meta.json"
    tmdb_meta_path.write_text(
        json.dumps(
            [
                {
                    "tmdbId": 1001,
                    "mediaType": "movie",
                    "title": "Neon Horizon",
                    "overview": "A noir detective investigates cybernetic memories.",
                    "genreIds": [878, 53],
                    "originalLanguage": "en",
                },
                {
                    "tmdbId": 1002,
                    "mediaType": "movie",
                    "title": "Silent Orbit",
                    "overview": "Astronaut repairs orbiting deep space station.",
                    "genreIds": [878, 18],
                    "originalLanguage": "en",
                },
                {
                    "tmdbId": 1003,
                    "mediaType": "movie",
                    "title": "Cybernetic Dawn",
                    "overview": "Detective units uncover a neon conspiracy.",
                    "genreIds": [28, 878],
                    "originalLanguage": "en",
                },
                {
                    "tmdbId": 1004,
                    "mediaType": "movie",
                    "title": "Crimson Valley",
                    "overview": "Family drama set across an autumn valley.",
                    "genreIds": [18],
                    "originalLanguage": "en",
                },
                {
                    "tmdbId": 1005,
                    "mediaType": "movie",
                    "title": "Glass Harbor",
                    "overview": "Harbor mystery during winter fog.",
                    "genreIds": [9648],
                    "originalLanguage": "en",
                },
            ]
        ),
        encoding="utf-8",
    )

    return PrepConfig(
        paths=DatasetPathsConfig(
            raw_dir=raw,
            interim_dir=interim,
            processed_dir=processed,
            reports_dir=reports,
            tmdb_metadata_path=tmdb_meta_path,
        ),
        ingestion=IngestionConfig(chunk_size=100),
        collisions=CollisionConfig(),
        splitting=SplitConfig(),
        tokenizer=TokenizerConfig(),
        tfidf=TfIdfConfig(version_tag="prep-test-v1", min_df=1, max_df_ratio=1.0, max_vocab_size=64),
    )


def test_missing_inputs_writes_honest_not_run_report(tmp_path: Path) -> None:
    cfg = PrepConfig(
        paths=DatasetPathsConfig(
            raw_dir=tmp_path / "missing_raw",
            interim_dir=tmp_path / "interim",
            processed_dir=tmp_path / "processed",
            reports_dir=tmp_path / "reports",
        )
    )
    report = run_data_preparation_pipeline(cfg)
    assert report["status"] == "not_run_missing_inputs"
    assert len(report["missingFiles"]) == 4
    assert (tmp_path / "reports" / "audit_report.json").is_file()
    assert (tmp_path / "reports" / "audit_report.md").is_file()
    assert not (tmp_path / "processed" / "canonical_splits.npz").exists()


def test_full_pipeline_reproducibility_and_artifacts(tmp_path: Path) -> None:
    cfg_a = _seed_synthetic_workspace(tmp_path / "run_a")
    cfg_b = _seed_synthetic_workspace(tmp_path / "run_b")

    report_a = run_data_preparation_pipeline(cfg_a)
    report_b = run_data_preparation_pipeline(cfg_b)

    assert report_a["status"] == "completed"
    assert report_a["crosswalk"]["collisionTmdbCount"] == 1
    assert report_a["collisions"]["laterReratingIgnoredCount"] == 1
    assert report_a["metadataCompleteness"]["with_tmdb_metadata_count"] == 5

    vocab_a = (cfg_a.paths.processed_dir / "tfidf_vocab.json").read_text(encoding="utf-8")
    vocab_b = (cfg_b.paths.processed_dir / "tfidf_vocab.json").read_text(encoding="utf-8")
    assert vocab_a == vocab_b

    meta_a = (cfg_a.paths.processed_dir / "canonical_metadata.jsonl").read_text(encoding="utf-8")
    meta_b = (cfg_b.paths.processed_dir / "canonical_metadata.jsonl").read_text(encoding="utf-8")
    assert meta_a == meta_b

    assert (cfg_a.paths.processed_dir / "canonical_splits.npz").is_file()
    assert (cfg_a.paths.interim_dir / "crosswalk_audit.jsonl").is_file()
    assert (cfg_a.paths.interim_dir / "collision_audit.jsonl").is_file()
    assert (cfg_a.paths.reports_dir / "audit_report.md").is_file()


def test_cli_returns_nonzero_when_default_raw_inputs_absent(tmp_path: Path) -> None:
    cfg_yaml = tmp_path / "prep.yaml"
    cfg_yaml.write_text(
        "paths:\n"
        "  raw_dir: raw_missing\n"
        "  interim_dir: interim\n"
        "  processed_dir: processed\n"
        "  reports_dir: reports\n",
        encoding="utf-8",
    )
    exit_code = cli_main(["--config", str(cfg_yaml)])
    assert exit_code == 1


def test_optional_tracemalloc_flag_and_npz_determinism(tmp_path: Path) -> None:
    cfg_no_prof = _seed_synthetic_workspace(tmp_path / "no_prof")
    report_no_prof = run_data_preparation_pipeline(cfg_no_prof)

    assert report_no_prof["resourceMetrics"]["tracemallocEnabled"] is False
    assert report_no_prof["resourceMetrics"]["peakPythonTracemallocMb"] is None
    assert isinstance(report_no_prof["resourceMetrics"]["peakProcessRssMb"], float)
    assert report_no_prof["resourceMetrics"]["peakProcessRssMb"] > 0.0

    cfg_prof = replace(
        _seed_synthetic_workspace(tmp_path / "with_prof"),
        ingestion=IngestionConfig(chunk_size=100, profile_python_memory=True),
    )
    report_prof = run_data_preparation_pipeline(cfg_prof)

    assert report_prof["resourceMetrics"]["tracemallocEnabled"] is True
    assert isinstance(report_prof["resourceMetrics"]["peakPythonTracemallocMb"], float)
    assert report_prof["resourceMetrics"]["peakPythonTracemallocMb"] >= 0.0

    with (
        np.load(cfg_no_prof.paths.processed_dir / "canonical_splits.npz") as npz_a,
        np.load(cfg_prof.paths.processed_dir / "canonical_splits.npz") as npz_b,
    ):
        assert list(npz_a.files) == list(npz_b.files)
        for key in npz_a.files:
            assert np.array_equal(npz_a[key], npz_b[key])


def test_prep_local_yaml_resolves_nested_movielens_path() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    local_cfg_path = ml_root / "config" / "prep.local.yaml"
    assert local_cfg_path.is_file()

    cfg = load_prep_config(local_cfg_path)
    assert cfg.paths.raw_dir == (ml_root / "data" / "raw" / "ml-25m" / "ml-25m").resolve()
    assert cfg.ingestion.profile_python_memory is False


def test_crosswalk_and_splits_preserved_under_partial_and_failed_metadata(
    tmp_path: Path,
) -> None:
    cfg_none = replace(
        _seed_synthetic_workspace(tmp_path / "no_meta"),
        paths=replace(
            _seed_synthetic_workspace(tmp_path / "no_meta").paths,
            tmdb_metadata_path=None,
        ),
    )
    report_none = run_data_preparation_pipeline(cfg_none)
    assert report_none["crosswalk"]["mappedMovieCount"] == 6
    assert report_none["crosswalk"]["unverifiedTmdbMetadataCount"] == 0
    assert report_none["metadataEnrichment"]["metadataFetched"] is False
    assert report_none["metadataEnrichment"]["totalMetadataRecords"] == 0
    assert report_none["metadataEnrichment"]["canonicalUnfetchedCount"] == 5
    assert report_none["metadataEnrichment"]["withReleaseDateCount"] == 0
    assert report_none["metadataEnrichment"]["missingReleaseDateCount"] == 5
    assert report_none["metadataEnrichment"]["withRatingCount"] == 0
    assert report_none["metadataEnrichment"]["missingRatingCount"] == 5
    md_none = (cfg_none.paths.reports_dir / "audit_report.md").read_text(encoding="utf-8")
    assert "not fetched" in md_none

    # Partial + not_found + error external metadata MUST NOT drop mapped MovieLens items
    cfg_partial = _seed_synthetic_workspace(tmp_path / "partial_meta")
    assert cfg_partial.paths.tmdb_metadata_path is not None
    cfg_partial.paths.tmdb_metadata_path.write_text(
        json.dumps(
            [
                {
                    "tmdbId": 1001,
                    "mediaType": "movie",
                    "title": "Neon Horizon",
                    "overview": "A noir detective investigates cybernetic memories.",
                    "genreIds": [878, 53],
                    "originalLanguage": "en",
                    "releaseDate": "2020-05-01",
                    "voteAverage": 7.8,
                    "voteCount": 420,
                    "status": "ok",
                },
                {
                    "tmdbId": 1002,
                    "mediaType": "movie",
                    "title": "Silent Orbit",
                    "overview": "Astronaut repairs orbiting deep space station.",
                    "genreIds": [878, 18],
                    "originalLanguage": "en",
                    "status": "ok",
                },
                {
                    "tmdbId": 1003,
                    "mediaType": "movie",
                    "status": "not_found",
                    "httpStatus": 404,
                    "source": "tmdb_api_v3",
                },
                {
                    "tmdbId": 1004,
                    "mediaType": "movie",
                    "status": "error",
                    "httpStatus": 503,
                    "source": "tmdb_api_v3",
                },
                # 1005 is omitted altogether (unfetched)
            ]
        ),
        encoding="utf-8",
    )

    report_partial = run_data_preparation_pipeline(cfg_partial)
    assert report_partial["crosswalk"] == report_none["crosswalk"]
    assert report_partial["collisions"] == report_none["collisions"]

    enr = report_partial["metadataEnrichment"]
    assert enr["metadataFetched"] is True
    assert enr["totalMetadataRecords"] == 4
    assert enr["successfulRecords"] == 2
    assert enr["notFoundRecords"] == 1
    assert enr["errorRecords"] == 1
    assert enr["canonicalMatchedOkCount"] == 2
    assert enr["canonicalMissingMetadataCount"] == 3
    assert enr["canonicalNotFoundCount"] == 1
    assert enr["canonicalErrorCount"] == 1
    assert enr["canonicalUnfetchedCount"] == 1
    assert enr["withReleaseDateCount"] == 1
    assert enr["missingReleaseDateCount"] == 4
    assert enr["enrichedMissingReleaseDateCount"] == 1
    assert enr["withRatingCount"] == 1
    assert enr["missingRatingCount"] == 4
    assert enr["enrichedMissingRatingCount"] == 1

    # Splits NPZ must match byte-for-byte in arrays between no-metadata and partial/failed metadata runs
    with (
        np.load(cfg_none.paths.processed_dir / "canonical_splits.npz") as npz_none,
        np.load(cfg_partial.paths.processed_dir / "canonical_splits.npz") as npz_partial,
    ):
        assert list(npz_none.files) == list(npz_partial.files)
        for key in npz_none.files:
            assert np.array_equal(npz_none[key], npz_partial[key])


def test_pipeline_rejects_duplicate_external_metadata_records(tmp_path: Path) -> None:
    import pytest
    from cinemind_ml.metadata import DuplicateExternalMetadataError

    cfg = _seed_synthetic_workspace(tmp_path / "dup_meta")
    assert cfg.paths.tmdb_metadata_path is not None
    cfg.paths.tmdb_metadata_path.write_text(
        json.dumps(
            [
                {"tmdbId": 1001, "mediaType": "movie", "title": "First"},
                {"tmdbId": 1001, "mediaType": "movie", "title": "Duplicate"},
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(DuplicateExternalMetadataError):
        run_data_preparation_pipeline(cfg)



