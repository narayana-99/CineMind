from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cinemind_ml.metadata import (
    DuplicateExternalMetadataError,
    ExternalMetadataValidationError,
    load_external_tmdb_metadata,
    load_external_tmdb_metadata_with_stats,
    prepare_canonical_metadata,
)


def _stub_crosswalk(tmdb_to_mids: dict[int, tuple[int, ...]]) -> SimpleNamespace:
    return SimpleNamespace(tmdb_id_to_source_movie_ids=tmdb_to_mids)


def _stub_movie(movie_id: int, title: str, genres_raw: str) -> SimpleNamespace:
    return SimpleNamespace(movie_id=movie_id, title=title, genres_raw=genres_raw)


def _stub_tags(tags_by_mid: dict[int, tuple[str, ...]]) -> SimpleNamespace:
    return SimpleNamespace(tags_by_movie_id=tags_by_mid)


def test_load_legacy_external_metadata_backward_compatible(tmp_path: Path) -> None:
    meta_path = tmp_path / "legacy.json"
    meta_path.write_text(
        json.dumps(
            [
                {
                    "tmdbId": 101,
                    "mediaType": "movie",
                    "title": "Legacy Film",
                    "overview": "Classic overview.",
                    "genreIds": [18, 53],
                    "originalLanguage": "en",
                },
                {
                    "tmdb_id": 202,
                    "title": "Snake Case Film",
                    "overview": "",
                    "genre_ids": [35, 35],
                    "original_language": "FR",
                },
            ]
        ),
        encoding="utf-8",
    )

    loaded = load_external_tmdb_metadata_with_stats(meta_path)
    assert loaded.stats.metadata_file_present is True
    assert loaded.stats.total_records == 2
    assert loaded.stats.ok_records == 2
    assert loaded.stats.duplicate_records == 0
    assert loaded.stats.invalid_records == 0

    m101 = loaded.records_by_canonical_id["movie:101"]
    assert m101.status == "ok"
    assert m101.release_date is None
    assert m101.vote_average is None
    assert m101.genre_ids == (18, 53)

    m202 = loaded.records_by_canonical_id["movie:202"]
    assert m202.media_type == "movie"
    assert m202.original_language == "fr"
    assert m202.genre_ids == (35,)


def test_load_extended_optional_fields_jsonl_and_year_inference(tmp_path: Path) -> None:
    meta_path = tmp_path / "enriched.jsonl"
    rows = [
        {
            "tmdbId": 862,
            "mediaType": "movie",
            "title": "Toy Story",
            "originalTitle": "Toy Story",
            "overview": "Led by Woody, Andy's toys live happily.",
            "genreIds": [16, 12, 10751, 35],
            "originalLanguage": "en",
            "releaseDate": "1995-10-30",
            "voteAverage": 8.0,
            "voteCount": 18000,
            "popularity": 105.4,
            "adult": False,
            "imdbId": "tt0114709",
            "status": "ok",
            "httpStatus": 200,
            "fetchedAtUtc": "2026-12-12T10:00:00Z",
            "source": "tmdb_api_v3",
        },
        {
            "tmdbId": 999999,
            "mediaType": "movie",
            "status": "not_found",
            "httpStatus": 404,
            "fetchedAtUtc": "2026-12-12T10:00:01+00:00",
            "source": "tmdb_api_v3",
        },
        {
            "tmdbId": 888888,
            "mediaType": "movie",
            "status": "error",
            "httpStatus": 503,
            "fetchedAtUtc": "2026-12-12T10:00:02Z",
            "source": "tmdb_api_v3",
        },
    ]
    meta_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    result = load_external_tmdb_metadata_with_stats(meta_path)
    assert result.stats.total_records == 3
    assert result.stats.ok_records == 1
    assert result.stats.not_found_records == 1
    assert result.stats.error_records == 1

    toy = result.records_by_canonical_id["movie:862"]
    assert toy.release_date == "1995-10-30"
    assert toy.release_year == 1995
    assert toy.vote_average == 8.0
    assert toy.vote_count == 18000
    assert toy.popularity == 105.4
    assert toy.adult is False
    assert toy.imdb_id == "tt0114709"
    assert toy.http_status == 200
    assert toy.source == "tmdb_api_v3"


@pytest.mark.parametrize(
    "bad_row",
    [
        {"tmdbId": 0, "mediaType": "movie"},
        {"tmdbId": True, "mediaType": "movie"},
        {"tmdbId": 1, "mediaType": "podcast"},
        {"tmdbId": 1, "mediaType": "movie", "status": "pending"},
        {"tmdbId": 1, "mediaType": "movie", "voteAverage": 10.5},
        {"tmdbId": 1, "mediaType": "movie", "voteAverage": -0.1},
        {"tmdbId": 1, "mediaType": "movie", "voteCount": -1},
        {"tmdbId": 1, "mediaType": "movie", "voteCount": True},
        {"tmdbId": 1, "mediaType": "movie", "popularity": -5.0},
        {"tmdbId": 1, "mediaType": "movie", "releaseDate": "1995-02-30"},
        {"tmdbId": 1, "mediaType": "movie", "releaseDate": "1995-10-30", "releaseYear": 1996},
        {"tmdbId": 1, "mediaType": "movie", "releaseYear": 1700},
        {"tmdbId": 1, "mediaType": "movie", "adult": "yes"},
        {"tmdbId": 1, "mediaType": "movie", "httpStatus": 99},
        {"tmdbId": 1, "mediaType": "movie", "fetchedAtUtc": "2026-12-12T10:00:00"},
        {"tmdbId": 1, "mediaType": "movie", "genreIds": [18, -2]},
        {"tmdbId": 1, "mediaType": "movie", "genreIds": [True]},
        {"tmdbId": 1, "mediaType": "movie", "title": 12345},
    ],
)
def test_validation_rejects_malformed_or_out_of_range_fields(
    tmp_path: Path, bad_row: dict[str, object]
) -> None:
    meta_path = tmp_path / "bad.json"
    meta_path.write_text(json.dumps([bad_row]), encoding="utf-8")

    with pytest.raises(ExternalMetadataValidationError):
        load_external_tmdb_metadata(meta_path)


def test_duplicate_detection_raises_by_default_and_allows_cross_media_same_id(
    tmp_path: Path,
) -> None:
    same_id_cross_media = tmp_path / "cross_media.jsonl"
    same_id_cross_media.write_text(
        "\n".join(
            [
                json.dumps({"tmdbId": 500, "mediaType": "movie", "title": "Movie 500"}),
                json.dumps({"tmdbId": 500, "mediaType": "tv", "title": "TV 500"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ok_res = load_external_tmdb_metadata_with_stats(same_id_cross_media)
    assert set(ok_res.records_by_canonical_id.keys()) == {"movie:500", "tv:500"}

    dup_path = tmp_path / "duplicate.jsonl"
    dup_path.write_text(
        "\n".join(
            [
                json.dumps({"tmdbId": 500, "mediaType": "movie", "title": "First"}),
                json.dumps({"tmdbId": 500, "mediaType": "movie", "title": "Overwrite Attempt"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(DuplicateExternalMetadataError):
        load_external_tmdb_metadata(dup_path)

    # Explicit keep_first policy preserves first record deterministically and records duplicate stats
    kept = load_external_tmdb_metadata_with_stats(dup_path, on_duplicate="keep_first")
    assert kept.records_by_canonical_id["movie:500"].title == "First"
    assert kept.stats.total_records == 2
    assert kept.stats.ok_records == 1
    assert kept.stats.duplicate_records == 1
    assert kept.stats.duplicate_keys == ("movie:500",)


def test_non_ok_statuses_treated_as_unavailable_and_audit_stats_honest(
    tmp_path: Path,
) -> None:
    meta_path = tmp_path / "mixed.jsonl"
    meta_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "tmdbId": 1001,
                        "mediaType": "movie",
                        "title": "Verified Title",
                        "overview": "Verified overview.",
                        "genreIds": [18],
                        "originalLanguage": "en",
                        "releaseDate": "2020-01-15",
                        "voteAverage": 7.5,
                        "voteCount": 120,
                        "status": "ok",
                    }
                ),
                json.dumps(
                    {
                        "tmdbId": 1002,
                        "mediaType": "movie",
                        "title": "Minimal Ok Without Date Or Rating",
                        "overview": "Overview present.",
                        "genreIds": [35],
                        "originalLanguage": "en",
                        "status": "ok",
                    }
                ),
                json.dumps(
                    {
                        "tmdbId": 1003,
                        "mediaType": "movie",
                        "title": "Should Be Ignored When 404",
                        "overview": "Should not leak into canonical metadata.",
                        "genreIds": [99],
                        "originalLanguage": "fr",
                        "releaseDate": "2019-01-01",
                        "voteAverage": 9.0,
                        "voteCount": 50,
                        "status": "not_found",
                        "httpStatus": 404,
                    }
                ),
                json.dumps(
                    {
                        "tmdbId": 1004,
                        "mediaType": "movie",
                        "status": "error",
                        "httpStatus": 502,
                    }
                ),
                json.dumps({"tmdbId": 1001, "mediaType": "movie", "title": "Dup"}),
                "{invalid json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    loaded = load_external_tmdb_metadata_with_stats(
        meta_path, on_duplicate="keep_first", strict=False
    )
    assert loaded.stats.total_records == 6
    assert loaded.stats.ok_records == 2
    assert loaded.stats.not_found_records == 1
    assert loaded.stats.error_records == 1
    assert loaded.stats.duplicate_records == 1
    assert loaded.stats.invalid_records == 1

    crosswalk = _stub_crosswalk(
        {1001: (1,), 1002: (2,), 1003: (3,), 1004: (4,), 1005: (5,)}
    )
    movies = {
        1: _stub_movie(1, "ML Title 1", "Drama"),
        2: _stub_movie(2, "ML Title 2", "Comedy"),
        3: _stub_movie(3, "ML Title 3", "Action"),
        4: _stub_movie(4, "ML Title 4", "Sci-Fi"),
        5: _stub_movie(5, "ML Title 5", "Mystery"),
    }
    prepared = prepare_canonical_metadata(
        crosswalk=crosswalk,
        movielens_movies=movies,  # type: ignore[arg-type]
        movielens_tags=_stub_tags({}),  # type: ignore[arg-type]
        external_tmdb=loaded.records_by_canonical_id,
        external_load_stats=loaded.stats,
    )

    stats = prepared.completeness
    assert stats.total_canonical_items == 5
    assert stats.with_tmdb_metadata_count == 2
    assert stats.missing_tmdb_metadata_count == 3
    assert stats.canonical_not_found_count == 1
    assert stats.canonical_error_count == 1
    assert stats.canonical_unfetched_count == 1
    assert stats.with_release_date_count == 1
    assert stats.missing_release_date_count == 4
    assert stats.enriched_missing_release_date_count == 1
    assert stats.with_rating_count == 1
    assert stats.missing_rating_count == 4
    assert stats.enriched_missing_rating_count == 1
    assert stats.external_duplicate_records == 1
    assert stats.external_invalid_records == 1

    rec_404 = prepared.records_by_canonical_id["movie:1003"]
    assert rec_404.has_tmdb_metadata is False
    assert rec_404.tmdb_fetch_status == "not_found"
    assert rec_404.title == "ML Title 3"
    assert rec_404.overview == ""
    assert rec_404.genre_ids == ()
    assert rec_404.release_date is None
    assert rec_404.vote_average is None
