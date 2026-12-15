from __future__ import annotations

from pathlib import Path

import numpy as np

from cinemind_ml.movielens import (
    ingest_movies_csv,
    ingest_tags_csv,
    iter_validated_ratings_chunks,
    validate_movielens_directory,
)
from cinemind_ml.tmdb_mapping import build_movielens_tmdb_crosswalk


def _write_minimal_movielens_dir(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "movies.csv").write_text(
        'movieId,title,genres\n'
        '1,"Toy Story (1995)",Adventure|Animation|Children|Comedy|Fantasy\n'
        '2,"Jumanji (1995)",Adventure|Children|Fantasy\n'
        'bad,"Broken",Drama\n',
        encoding="utf-8",
    )
    (root / "ratings.csv").write_text(
        "userId,movieId,rating,timestamp\n"
        "10,1,4.5,1600000000\n"
        "10,2,2.0,1600000100\n"
        "11,1,6.0,1600000200\n"  # invalid rating > 5.0
        "11,2,0.0,1600000300\n"  # invalid rating < 0.5
        "bad,1,4.0,1600000400\n"  # invalid userId
        "12,1,3.5,-5\n",  # invalid negative timestamp
        encoding="utf-8",
    )
    (root / "tags.csv").write_text(
        "userId,movieId,tag,timestamp\n"
        "10,1,pixar,1600000010\n"
        "11,1,pixar,1600000020\n"
        "11,1,animation,1600000030\n"
        "12,1,   ,1600000040\n",  # empty tag ignored
        encoding="utf-8",
    )
    (root / "links.csv").write_text(
        "movieId,imdbId,tmdbId\n"
        "1,0114709,862\n"
        "2,0113497,8844.0\n"
        "3,0113228,\n"
        "4,0114885,abc\n"
        "1,0114709,999\n"
        "bad,0112281,123\n"
        "5,0000005,862\n",  # second MovieLens ID mapping to TMDB 862
        encoding="utf-8",
    )


def test_validate_movielens_directory_detects_missing_and_valid_files(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    res_missing = validate_movielens_directory(empty_dir)
    assert not res_missing.valid
    assert len(res_missing.missing_files) == 4

    ml_dir = tmp_path / "ml"
    _write_minimal_movielens_dir(ml_dir)
    res_valid = validate_movielens_directory(ml_dir)
    assert res_valid.valid
    assert res_valid.missing_files == ()
    assert res_valid.schema_errors == ()
    assert set(res_valid.manifests.keys()) == {"ratings.csv", "movies.csv", "tags.csv", "links.csv"}
    for entry in res_valid.manifests.values():
        assert len(entry.sha256) == 64
        assert entry.size_bytes > 0


def test_validate_movielens_directory_detects_bad_headers(tmp_path: Path) -> None:
    ml_dir = tmp_path / "bad_headers"
    _write_minimal_movielens_dir(ml_dir)
    (ml_dir / "ratings.csv").write_text("user_id,movie_id,stars,ts\n", encoding="utf-8")

    res = validate_movielens_directory(ml_dir)
    assert not res.valid
    assert any("ratings.csv" in err for err in res.schema_errors)


def test_chunked_ingestion_dtypes_and_malformed_row_filtering(tmp_path: Path) -> None:
    ml_dir = tmp_path / "ml"
    _write_minimal_movielens_dir(ml_dir)

    movies_map, total_m, skipped_m = ingest_movies_csv(ml_dir / "movies.csv")
    assert total_m == 3
    assert skipped_m == 1
    assert set(movies_map.keys()) == {1, 2}
    assert movies_map[1].title == "Toy Story (1995)"

    tag_summary = ingest_tags_csv(ml_dir / "tags.csv", chunk_size=2)
    assert tag_summary.total_rows == 4
    assert tag_summary.valid_rows == 3
    assert tag_summary.skipped_malformed_rows == 1
    assert set(tag_summary.tags_by_movie_id[1]) == {"pixar", "animation"}

    chunks = list(iter_validated_ratings_chunks(ml_dir / "ratings.csv", chunk_size=2))
    total_rows = sum(stats.total_rows for _, stats in chunks)
    valid_rows = sum(stats.valid_rows for _, stats in chunks)
    skipped_rows = sum(stats.skipped_malformed_rows for _, stats in chunks)

    assert total_rows == 6
    assert valid_rows == 2
    assert skipped_rows == 4

    non_empty = [df for df, _ in chunks if not df.empty]
    assert len(non_empty) == 1
    df = non_empty[0]
    assert df["user_id"].dtype == np.int32
    assert df["movie_id"].dtype == np.int32
    assert df["rating"].dtype == np.float32
    assert df["timestamp"].dtype == np.int64


def test_crosswalk_validation_collisions_and_optional_tmdb_filter(tmp_path: Path) -> None:
    ml_dir = tmp_path / "ml"
    _write_minimal_movielens_dir(ml_dir)

    cw = build_movielens_tmdb_crosswalk(ml_dir / "links.csv")
    assert cw.total_links_rows == 7
    assert cw.mapped_movie_count == 3  # movieIds 1, 2, 5
    assert cw.movie_id_to_tmdb_id == {1: 862, 2: 8844, 5: 862}
    assert cw.movie_id_to_canonical == {
        1: "movie:862",
        2: "movie:8844",
        5: "movie:862",
    }
    assert cw.unmapped_missing_tmdb_count == 1
    assert cw.invalid_tmdb_id_count == 1
    assert cw.duplicate_movie_id_count == 1
    assert cw.invalid_movie_id_count == 1
    assert cw.collision_tmdb_count == 1
    assert cw.collision_groups == {"movie:862": (1, 5)}
    assert len(cw.audit_rows) == 7

    # Optional external TMDB verification rejects tmdb_id=8844 if unverified
    cw_filtered = build_movielens_tmdb_crosswalk(
        ml_dir / "links.csv",
        verified_tmdb_movie_ids={862},
    )
    assert cw_filtered.mapped_movie_count == 2
    assert cw_filtered.unverified_tmdb_metadata_count == 1
    assert 2 not in cw_filtered.movie_id_to_tmdb_id
