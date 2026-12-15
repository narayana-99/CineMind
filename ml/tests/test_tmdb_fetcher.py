from __future__ import annotations

import http.client
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import cinemind_ml.tmdb_fetcher as fetcher_mod
from cinemind_ml.cli import main as cli_main
from cinemind_ml.metadata import (
    DuplicateExternalMetadataError,
    ExternalMetadataValidationError,
    ExternalTmdbMetadata,
    load_external_tmdb_metadata_with_stats,
)
from cinemind_ml.tmdb_fetcher import (
    CheckpointCorruptionError,
    CheckpointReplacementError,
    FetchRunConfig,
    HttpResponse,
    KeepAliveHttpTransport,
    MissingTmdbCredentialsError,
    RateLimiter,
    TmdbAuthorizationError,
    _CheckpointWriter,
    _retry_journal_path,
    fetch_single_movie_metadata,
    load_and_prepare_checkpoint,
    load_tmdb_movie_ids_from_source,
    main as fetcher_main,
    normalize_tmdb_movie_response,
    run_tmdb_fetch,
)

_DUMMY_TEST_CREDENTIAL = "test_placeholder_read_token_value"


class _FakeClock:
    def __init__(self, initial: float = 1_700_000_000.0) -> None:
        self.now = initial
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def epoch(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _fixed_utc() -> datetime:
    return datetime(2026, 12, 12, 10, 0, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid(*args: object, **kwargs: object) -> object:
        raise AssertionError("Real network access is forbidden during unit tests.")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid)
    monkeypatch.setattr(http.client, "HTTPSConnection", _forbid)
    monkeypatch.setattr(http.client, "HTTPConnection", _forbid)


def _json_response(payload: dict[str, Any], status_code: int = 200) -> HttpResponse:
    return HttpResponse(
        status_code=status_code,
        headers={"Content-Type": "application/json"},
        body=json.dumps(payload).encode("utf-8"),
    )


def test_fetch_single_movie_normalizes_full_metadata_without_append_to_response() -> None:
    seen_requests: list[tuple[str, dict[str, str], float]] = []

    def transport(url: str, headers: dict[str, str], timeout: float) -> HttpResponse:  # type: ignore[override]
        seen_requests.append((url, dict(headers), timeout))
        return _json_response(
            {
                "id": 862,
                "title": "Toy Story",
                "original_title": "Toy Story",
                "overview": "Led by Woody, Andy's toys live happily.",
                "genres": [
                    {"id": 16, "name": "Animation"},
                    {"id": 12, "name": "Adventure"},
                    {"id": 16, "name": "Animation"},
                ],
                "original_language": "EN",
                "release_date": "1995-10-30",
                "vote_average": 8.0,
                "vote_count": 18000,
                "popularity": 105.4,
                "adult": False,
                "imdb_id": "tt0114709",
            }
        )

    cfg = FetchRunConfig(timeout_seconds=7.5, language="en-US")
    rec = fetch_single_movie_metadata(
        862,
        token=_DUMMY_TEST_CREDENTIAL,
        config=cfg,
        transport=transport,  # type: ignore[arg-type]
        utc_now_provider=_fixed_utc,
    )

    assert len(seen_requests) == 1
    url, headers, timeout = seen_requests[0]
    assert url == "https://api.themoviedb.org/3/movie/862?language=en-US"
    assert "append_to_response" not in url
    assert headers["Authorization"] == f"Bearer {_DUMMY_TEST_CREDENTIAL}"
    assert timeout == 7.5

    assert rec.status == "ok"
    assert rec.http_status == 200
    assert rec.tmdb_id == 862
    assert rec.media_type == "movie"
    assert rec.title == "Toy Story"
    assert rec.original_title == "Toy Story"
    assert rec.overview == "Led by Woody, Andy's toys live happily."
    assert rec.genre_ids == (16, 12)
    assert rec.original_language == "en"
    assert rec.release_date == "1995-10-30"
    assert rec.release_year == 1995
    assert rec.vote_average == 8.0
    assert rec.vote_count == 18000
    assert rec.popularity == 105.4
    assert rec.adult is False
    assert rec.imdb_id == "tt0114709"
    assert rec.fetched_at_utc == "2026-12-12T10:00:00+00:00"
    assert rec.source == "tmdb_api_v3"


def test_http_404_recorded_as_not_found_without_retry() -> None:
    calls = 0

    def transport(url: str, headers: Any, timeout: float) -> HttpResponse:
        nonlocal calls
        calls += 1
        return HttpResponse(status_code=404, headers={}, body=b'{"status_code":34}')

    rec = fetch_single_movie_metadata(
        999999,
        token=_DUMMY_TEST_CREDENTIAL,
        config=FetchRunConfig(max_retries=3),
        transport=transport,
        utc_now_provider=_fixed_utc,
    )
    assert calls == 1
    assert rec.status == "not_found"
    assert rec.http_status == 404
    assert rec.overview == ""
    assert rec.genre_ids == ()


@pytest.mark.parametrize("auth_status", [401, 403])
def test_permanent_auth_failures_do_not_retry_and_do_not_leak_token(
    auth_status: int,
) -> None:
    calls = 0

    def transport(url: str, headers: Any, timeout: float) -> HttpResponse:
        nonlocal calls
        calls += 1
        return HttpResponse(status_code=auth_status, headers={}, body=b"{}")

    with pytest.raises(TmdbAuthorizationError) as exc_info:
        fetch_single_movie_metadata(
            100,
            token=_DUMMY_TEST_CREDENTIAL,
            config=FetchRunConfig(max_retries=3),
            transport=transport,
        )

    assert calls == 1
    assert exc_info.value.status_code == auth_status
    assert _DUMMY_TEST_CREDENTIAL not in str(exc_info.value)


def test_429_respects_retry_after_and_clamps_to_max_delay() -> None:
    clock = _FakeClock()
    attempts = 0

    def transport(url: str, headers: Any, timeout: float) -> HttpResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return HttpResponse(
                status_code=429,
                headers={"retry-after": "2.5"},
                body=b"{}",
            )
        if attempts == 2:
            return HttpResponse(
                status_code=429,
                headers={"Retry-After": "999"},
                body=b"{}",
            )
        return _json_response({"id": 55, "title": "Recovered Title"})

    cfg = FetchRunConfig(
        max_retries=2,
        base_retry_delay_seconds=1.0,
        max_retry_delay_seconds=5.0,
    )
    rec = fetch_single_movie_metadata(
        55,
        token=_DUMMY_TEST_CREDENTIAL,
        config=cfg,
        transport=transport,
        sleeper=clock.sleep,
        epoch_clock=clock.epoch,
        utc_now_provider=_fixed_utc,
    )

    assert attempts == 3
    assert rec.status == "ok"
    assert rec.title == "Recovered Title"
    assert clock.sleeps == [2.5, 5.0]


@pytest.mark.parametrize("transient_status", [502, 503, 504])
def test_transient_5xx_retries_and_exhaustion_produces_error_record(
    transient_status: int,
) -> None:
    clock = _FakeClock()
    attempts = 0

    def transport(url: str, headers: Any, timeout: float) -> HttpResponse:
        nonlocal attempts
        attempts += 1
        return HttpResponse(status_code=transient_status, headers={}, body=b"bad gateway")

    cfg = FetchRunConfig(
        max_retries=2,
        base_retry_delay_seconds=1.0,
        max_retry_delay_seconds=10.0,
    )
    rec = fetch_single_movie_metadata(
        77,
        token=_DUMMY_TEST_CREDENTIAL,
        config=cfg,
        transport=transport,
        sleeper=clock.sleep,
        utc_now_provider=_fixed_utc,
        rng=random.Random(42),
    )

    assert attempts == 3
    assert len(clock.sleeps) == 2
    assert rec.status == "error"
    assert rec.http_status == transient_status


def test_network_timeout_and_url_error_retry_exhaustion() -> None:
    clock = _FakeClock()
    attempts = 0

    def transport(url: str, headers: Any, timeout: float) -> HttpResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TimeoutError("read timed out")
        raise urllib.error.URLError("temporary dns error")

    cfg = FetchRunConfig(
        max_retries=2,
        base_retry_delay_seconds=0.5,
        max_retry_delay_seconds=4.0,
    )
    rec = fetch_single_movie_metadata(
        88,
        token=_DUMMY_TEST_CREDENTIAL,
        config=cfg,
        transport=transport,
        sleeper=clock.sleep,
        utc_now_provider=_fixed_utc,
        rng=random.Random(0),
    )

    assert attempts == 3
    assert len(clock.sleeps) == 2
    assert rec.status == "error"
    assert rec.http_status is None


def test_missing_token_fails_clearly_without_network_or_leakage(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TMDB_READ_ACCESS_TOKEN", raising=False)
    ids_path = tmp_path / "ids.txt"
    ids_path.write_text("862\n", encoding="utf-8")
    out_path = tmp_path / "checkpoint.jsonl"

    with pytest.raises(MissingTmdbCredentialsError):
        run_tmdb_fetch([862], out_path, environ={})
    assert not out_path.exists()

    exit_code = fetcher_main(
        ["--ids-file", str(ids_path), "--output", str(out_path)],
        environ={},
    )
    assert exit_code == 1
    captured = json.loads(capsys.readouterr().out)
    assert captured["errorType"] == "MissingTmdbCredentialsError"
    assert "TMDB_READ_ACCESS_TOKEN" in captured["message"]


def test_rate_limiter_enforces_exact_pacing_with_injectable_clock() -> None:
    clock = _FakeClock(initial=100.0)
    limiter = RateLimiter(2.0, clock=clock.monotonic, sleeper=clock.sleep)

    timestamps: list[float] = []
    for _ in range(4):
        limiter.acquire()
        timestamps.append(clock.monotonic())

    assert timestamps == [100.0, 100.5, 101.0, 101.5]
    assert clock.sleeps == [0.5, 0.5, 0.5]


def test_resume_skips_ok_and_not_found_and_optionally_retries_errors(
    tmp_path: Path,
) -> None:
    clock = _FakeClock()
    checkpoint = tmp_path / "tmdb_checkpoint.jsonl"

    def first_transport(url: str, headers: Any, timeout: float) -> HttpResponse:
        if "/movie/1?" in url:
            return _json_response({"id": 1, "title": "Movie One", "overview": "First."})
        if "/movie/2?" in url:
            return HttpResponse(status_code=404, headers={}, body=b"{}")
        if "/movie/3?" in url:
            return HttpResponse(status_code=503, headers={}, body=b"unavailable")
        raise AssertionError(f"Unexpected url {url}")

    summary1 = run_tmdb_fetch(
        [1, 2, 3],
        checkpoint,
        config=FetchRunConfig(max_retries=0, requests_per_second=10.0),
        transport=first_transport,
        clock=clock.monotonic,
        sleeper=clock.sleep,
        epoch_clock=clock.epoch,
        utc_now_provider=_fixed_utc,
        environ={"TMDB_READ_ACCESS_TOKEN": _DUMMY_TEST_CREDENTIAL},
    )
    assert summary1.succeeded_count == 1
    assert summary1.not_found_count == 1
    assert summary1.failed_count == 1
    assert summary1.remaining_count == 0

    # Resume with retry_errors=False skips 1 (ok), 2 (not_found), and 3 (error), fetching only 4
    seen_urls: list[str] = []

    def second_transport(url: str, headers: Any, timeout: float) -> HttpResponse:
        seen_urls.append(url)
        if "/movie/4?" in url:
            return _json_response({"id": 4, "title": "Movie Four", "overview": "Fourth."})
        if "/movie/3?" in url:
            return _json_response({"id": 3, "title": "Movie Three Fixed", "overview": "Fixed."})
        raise AssertionError(f"Should not re-fetch completed url {url}")

    summary2 = run_tmdb_fetch(
        [1, 2, 3, 4],
        checkpoint,
        config=FetchRunConfig(max_retries=0, retry_errors=False, requests_per_second=10.0),
        transport=second_transport,
        clock=clock.monotonic,
        sleeper=clock.sleep,
        epoch_clock=clock.epoch,
        utc_now_provider=_fixed_utc,
        environ={"TMDB_READ_ACCESS_TOKEN": _DUMMY_TEST_CREDENTIAL},
    )
    assert len(seen_urls) == 1 and "/movie/4?" in seen_urls[0]
    assert summary2.already_completed_count == 2
    assert summary2.skipped_previous_error_count == 1
    assert summary2.skipped_count == 3
    assert summary2.succeeded_count == 1
    assert summary2.checkpoint_error_records == 1

    # Resume with retry_errors=True updates movie:3 atomically without duplicate IDs
    seen_urls.clear()
    summary3 = run_tmdb_fetch(
        [1, 2, 3, 4],
        checkpoint,
        config=FetchRunConfig(max_retries=0, retry_errors=True, requests_per_second=10.0),
        transport=second_transport,
        clock=clock.monotonic,
        sleeper=clock.sleep,
        epoch_clock=clock.epoch,
        utc_now_provider=_fixed_utc,
        environ={"TMDB_READ_ACCESS_TOKEN": _DUMMY_TEST_CREDENTIAL},
    )
    assert len(seen_urls) == 1 and "/movie/3?" in seen_urls[0]
    assert summary3.retried_error_count == 1
    assert summary3.succeeded_count == 1
    assert summary3.checkpoint_ok_records == 3
    assert summary3.checkpoint_not_found_records == 1
    assert summary3.checkpoint_error_records == 0
    assert summary3.checkpoint_total_records == 4

    # Task 10.1 strict loader confirms zero duplicates and readable schema
    loaded = load_external_tmdb_metadata_with_stats(checkpoint)
    assert loaded.stats.duplicate_records == 0
    assert loaded.stats.ok_records == 3
    assert loaded.stats.not_found_records == 1
    assert loaded.records_by_canonical_id["movie:3"].title == "Movie Three Fixed"


def test_duplicate_in_existing_checkpoint_raises_and_incomplete_tail_handled_safely(
    tmp_path: Path,
) -> None:
    dup_ckpt = tmp_path / "dup.jsonl"
    dup_ckpt.write_text(
        "\n".join(
            [
                json.dumps({"tmdbId": 10, "mediaType": "movie", "status": "ok", "title": "A"}),
                json.dumps({"tmdbId": 10, "mediaType": "movie", "status": "ok", "title": "B"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(DuplicateExternalMetadataError):
        run_tmdb_fetch(
            [10, 11],
            dup_ckpt,
            config=FetchRunConfig(dry_run=True),
        )

    # Corruption in an earlier non-final line must always fail even with recover_incomplete_tail=True
    mid_corrupt = tmp_path / "mid_corrupt.jsonl"
    mid_corrupt.write_text(
        json.dumps({"tmdbId": 10, "mediaType": "movie", "status": "ok"}) + "\n"
        + "{broken_json_in_middle\n"
        + json.dumps({"tmdbId": 11, "mediaType": "movie", "status": "ok"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(CheckpointCorruptionError):
        run_tmdb_fetch(
            [10, 11],
            mid_corrupt,
            config=FetchRunConfig(dry_run=True, recover_incomplete_tail=True),
        )

    # Incomplete trailing JSON line fails strictly by default, and recovers cleanly when explicitly requested
    tail_corrupt = tmp_path / "tail_corrupt.jsonl"
    tail_corrupt.write_text(
        json.dumps({"tmdbId": 10, "mediaType": "movie", "status": "ok", "title": "Intact"}) + "\n"
        + '{"tmdbId": 11, "status": "ok", "tit',
        encoding="utf-8",
    )
    with pytest.raises(CheckpointCorruptionError):
        run_tmdb_fetch([10, 11], tail_corrupt, config=FetchRunConfig(dry_run=True))

    def transport(url: str, headers: Any, timeout: float) -> HttpResponse:
        assert "/movie/11?" in url
        return _json_response({"id": 11, "title": "Repaired Eleven", "overview": "Clean."})

    resumed = run_tmdb_fetch(
        [10, 11],
        tail_corrupt,
        config=FetchRunConfig(
            max_retries=0,
            requests_per_second=10.0,
            recover_incomplete_tail=True,
        ),
        transport=transport,
        utc_now_provider=_fixed_utc,
        environ={"TMDB_READ_ACCESS_TOKEN": _DUMMY_TEST_CREDENTIAL},
    )
    assert resumed.recovered_incomplete_tail is True
    assert resumed.already_completed_count == 1
    assert resumed.succeeded_count == 1
    assert resumed.checkpoint_total_records == 2


def test_interruption_persists_completed_prefix_for_restart_resume(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "interrupted.jsonl"
    clock = _FakeClock()

    def failing_mid_run(url: str, headers: Any, timeout: float) -> HttpResponse:
        if "/movie/1?" in url:
            return _json_response({"id": 1, "title": "Saved One"})
        if "/movie/2?" in url:
            return _json_response({"id": 2, "title": "Saved Two"})
        return HttpResponse(status_code=401, headers={}, body=b"unauthorized")

    with pytest.raises(TmdbAuthorizationError):
        run_tmdb_fetch(
            [1, 2, 3],
            checkpoint,
            config=FetchRunConfig(max_retries=0, flush_every=1, requests_per_second=10.0),
            transport=failing_mid_run,
            clock=clock.monotonic,
            sleeper=clock.sleep,
            utc_now_provider=_fixed_utc,
            environ={"TMDB_READ_ACCESS_TOKEN": _DUMMY_TEST_CREDENTIAL},
        )

    # First two completed records were flushed before interruption on item #3
    pre_loaded = load_external_tmdb_metadata_with_stats(checkpoint)
    assert set(pre_loaded.records_by_canonical_id.keys()) == {"movie:1", "movie:2"}

    # Restart fetches only remaining movie 3
    called: list[str] = []

    def resume_ok(url: str, headers: Any, timeout: float) -> HttpResponse:
        called.append(url)
        return _json_response({"id": 3, "title": "Saved Three"})

    summary = run_tmdb_fetch(
        [1, 2, 3],
        checkpoint,
        config=FetchRunConfig(max_retries=0, requests_per_second=10.0),
        transport=resume_ok,
        clock=clock.monotonic,
        sleeper=clock.sleep,
        utc_now_provider=_fixed_utc,
        environ={"TMDB_READ_ACCESS_TOKEN": _DUMMY_TEST_CREDENTIAL},
    )
    assert len(called) == 1 and "/movie/3?" in called[0]
    assert summary.already_completed_count == 2
    assert summary.succeeded_count == 1
    assert summary.checkpoint_total_records == 3


def test_id_source_loading_dry_run_and_cli_subcommand(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    npz_path = tmp_path / "splits.npz"
    np.savez(
        npz_path,
        train_tmdb_id=np.array([300, 100, 100], dtype=np.int32),
        val_tmdb_id=np.array([200], dtype=np.int32),
        test_tmdb_id=np.array([400], dtype=np.int32),
    )
    assert load_tmdb_movie_ids_from_source(npz_path, split="train") == [100, 300]
    assert load_tmdb_movie_ids_from_source(npz_path, split="all", limit=3) == [100, 200, 300]

    item_index_path = tmp_path / "item_index.json"
    item_index_path.write_text(
        json.dumps(
            {
                "items": [
                    {"mediaType": "movie", "tmdbId": 862},
                    {"mediaType": "tv", "tmdbId": 999},
                    {"mediaType": "movie", "tmdbId": 8844},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert load_tmdb_movie_ids_from_source(item_index_path) == [862, 8844]

    out_path = tmp_path / "dry_run_ckpt.jsonl"
    exit_code = cli_main(
        [
            "fetch-tmdb",
            "--ids-file",
            str(item_index_path),
            "--output",
            str(out_path),
            "--dry-run",
        ]
    )
    assert exit_code == 0
    assert not out_path.exists()
    summary = json.loads(capsys.readouterr().out)
    assert summary["dryRun"] is True
    assert summary["requested"] == 2
    assert summary["remaining"] == 2
    assert summary["skipped"] == 0


def test_optional_imdb_id_and_language_sanitization_preserves_valid_movies() -> None:
    fetched = "2026-12-12T10:00:00+00:00"

    # Malformed optional imdb_id & weird language do not reject valid 200 OK movie
    sanitized = normalize_tmdb_movie_response(
        901,
        {
            "id": 901,
            "title": "Valid Title With Messy Optional Fields",
            "overview": "Plot remains intact.",
            "genres": [{"id": 18, "name": "Drama"}],
            "imdb_id": "invalid-imdb-tag",
            "original_language": "??unknown??",
        },
        fetched_at_utc=fetched,
    )
    assert sanitized.status == "ok"
    assert sanitized.title == "Valid Title With Messy Optional Fields"
    assert sanitized.overview == "Plot remains intact."
    assert sanitized.genre_ids == (18,)
    assert sanitized.imdb_id is None
    assert sanitized.original_language == ""

    # Valid imdb_id & valid ISO language tags (2-letter, regional) are preserved
    preserved = normalize_tmdb_movie_response(
        902,
        {
            "id": 902,
            "title": "Preserved Tags",
            "genres": [{"id": 35, "name": "Comedy"}],
            "imdb_id": "tt0114709",
            "original_language": "zh-CN",
        },
        fetched_at_utc=fetched,
    )
    assert preserved.imdb_id == "tt0114709"
    assert preserved.original_language == "zh-cn"

    # Required title / ID mismatch validation remains strict
    with pytest.raises(ExternalMetadataValidationError):
        normalize_tmdb_movie_response(
            903,
            {"id": 903, "title": "   "},
            fetched_at_utc=fetched,
        )
    with pytest.raises(ExternalMetadataValidationError):
        normalize_tmdb_movie_response(
            903,
            {"id": 999, "title": "Mismatched ID"},
            fetched_at_utc=fetched,
        )


def test_checkpoint_trailing_newline_repair_and_corruption_preservation(
    tmp_path: Path,
) -> None:
    # 1. Existing checkpoint ending cleanly WITH trailing newline
    with_nl = tmp_path / "with_nl.jsonl"
    with_nl.write_text(
        json.dumps({"tmdbId": 1, "mediaType": "movie", "status": "ok", "title": "One"}) + "\n",
        encoding="utf-8",
    )
    res_nl = run_tmdb_fetch(
        [1, 2],
        with_nl,
        config=FetchRunConfig(max_retries=0, requests_per_second=10.0),
        transport=lambda url, h, t: _json_response({"id": 2, "title": "Two"}),
        utc_now_provider=_fixed_utc,
        environ={"TMDB_READ_ACCESS_TOKEN": _DUMMY_TEST_CREDENTIAL},
    )
    assert res_nl.already_completed_count == 1
    assert res_nl.succeeded_count == 1
    loaded_nl = load_external_tmdb_metadata_with_stats(with_nl)
    assert set(loaded_nl.records_by_canonical_id.keys()) == {"movie:1", "movie:2"}

    # 2. Existing checkpoint ending with a COMPLETE valid JSON object MISSING trailing newline
    no_nl = tmp_path / "missing_nl.jsonl"
    no_nl.write_text(
        json.dumps({"tmdbId": 1, "mediaType": "movie", "status": "ok", "title": "One"})
        + "\n"
        + json.dumps({"tmdbId": 2, "mediaType": "movie", "status": "ok", "title": "Two"}),
        encoding="utf-8",
    )
    assert no_nl.read_bytes()[-1:] != b"\n"

    res_no_nl = run_tmdb_fetch(
        [1, 2, 3],
        no_nl,
        config=FetchRunConfig(max_retries=0, requests_per_second=10.0),
        transport=lambda url, h, t: _json_response({"id": 3, "title": "Three"}),
        utc_now_provider=_fixed_utc,
        environ={"TMDB_READ_ACCESS_TOKEN": _DUMMY_TEST_CREDENTIAL},
    )
    assert res_no_nl.already_completed_count == 2
    assert res_no_nl.succeeded_count == 1
    lines = no_nl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    loaded_no_nl = load_external_tmdb_metadata_with_stats(no_nl)
    assert set(loaded_no_nl.records_by_canonical_id.keys()) == {
        "movie:1",
        "movie:2",
        "movie:3",
    }
    assert loaded_no_nl.records_by_canonical_id["movie:1"].title == "One"
    assert loaded_no_nl.records_by_canonical_id["movie:2"].title == "Two"
    assert loaded_no_nl.records_by_canonical_id["movie:3"].title == "Three"

    # 3. Direct append on malformed incomplete tail MUST raise CheckpointCorruptionError
    corrupt_direct = tmp_path / "corrupt_direct.jsonl"
    corrupt_direct.write_text(
        json.dumps({"tmdbId": 1, "mediaType": "movie", "status": "ok", "title": "One"})
        + '\n{"tmdbId": 2, "title": "Broken',
        encoding="utf-8",
    )
    writer = _CheckpointWriter(corrupt_direct)
    try:
        with pytest.raises(CheckpointCorruptionError):
            writer.record_write(
                ExternalTmdbMetadata(
                    tmdb_id=3,
                    media_type="movie",
                    title="Three",
                    overview="",
                    genre_ids=(),
                    original_language="en",
                ),
                {},
                is_replacement=False,
            )
    finally:
        writer.close()
    # Original corrupted bytes must remain untouched (not silently overwritten)
    assert corrupt_direct.read_text(encoding="utf-8").endswith('"Broken')


class _FakeHttpConn:
    def __init__(self, script: list[Any]) -> None:
        self._script = script
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.closed = False
        self._pending_item: Any = None

    def request(self, method: str, target: str, headers: dict[str, str] | None = None) -> None:
        self.requests.append((method, target, dict(headers or {})))
        if not self._script:
            raise AssertionError("Unexpected HTTP request on mock connection.")
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        self._pending_item = item

    def getresponse(self) -> Any:
        item = self._pending_item
        if isinstance(item, BaseException):
            raise item
        status, headers, body = item

        class _Resp:
            def __init__(self, st: int, hdrs: dict[str, str], data: bytes) -> None:
                self.status = st
                self._hdrs = hdrs
                self._data = data

            def read(self) -> bytes:
                return self._data

            def getheaders(self) -> list[tuple[str, str]]:
                return list(self._hdrs.items())

        return _Resp(status, headers, body)

    def close(self) -> None:
        self.closed = True


def test_keepalive_transport_reuses_and_recreates_on_failure_and_thread_isolation() -> None:
    created_conns: list[_FakeHttpConn] = []
    scripts: list[list[Any]] = [
        [
            (200, {}, b'{"id": 1, "title": "A"}'),
            (200, {}, b'{"id": 2, "title": "B"}'),
            http.client.RemoteDisconnected("peer closed"),
        ],
        [
            (200, {"Connection": "close"}, b'{"id": 3, "title": "C"}'),
        ],
        [
            (200, {}, b'{"id": 4, "title": "D"}'),
        ],
    ]

    def conn_factory(host: str, port: int | None = None, timeout: float = 10.0) -> _FakeHttpConn:
        assert host == "api.themoviedb.org"
        conn = _FakeHttpConn(scripts.pop(0))
        created_conns.append(conn)
        return conn

    transport = KeepAliveHttpTransport(connection_factory=conn_factory)
    try:
        r1 = transport(
            "https://api.themoviedb.org/3/movie/1?language=en-US",
            {"Authorization": "Bearer tok"},
            10.0,
        )
        r2 = transport(
            "https://api.themoviedb.org/3/movie/2?language=en-US",
            {"Authorization": "Bearer tok"},
            10.0,
        )
        assert r1.status_code == 200 and r2.status_code == 200
        # Requests 1 & 2 reused the exact same persistent connection
        assert len(created_conns) == 1
        assert created_conns[0].requests[0][2].get("Connection") == "keep-alive"

        # Request 3 fails with RemoteDisconnected -> closes & discards connection 0
        with pytest.raises(OSError):
            transport(
                "https://api.themoviedb.org/3/movie/3?language=en-US",
                {"Authorization": "Bearer tok"},
                10.0,
            )
        assert created_conns[0].closed is True

        # Next request opens fresh connection 1; server responds Connection: close -> discarded
        r3 = transport(
            "https://api.themoviedb.org/3/movie/3?language=en-US",
            {"Authorization": "Bearer tok"},
            10.0,
        )
        assert r3.status_code == 200
        assert len(created_conns) == 2
        assert created_conns[1].closed is True

        # Next request opens fresh connection 2
        r4 = transport(
            "https://api.themoviedb.org/3/movie/4?language=en-US",
            {"Authorization": "Bearer tok"},
            10.0,
        )
        assert r4.status_code == 200
        assert len(created_conns) == 3

        # Separate worker thread gets its own isolated connection (never shares main thread's conn 2)
        thread_ids_seen: list[int] = []

        def _other_thread() -> None:
            scripts.append([(200, {}, b'{"id": 5, "title": "Thread"}')])
            res = transport(
                "https://api.themoviedb.org/3/movie/5?language=en-US",
                {"Authorization": "Bearer tok"},
                10.0,
            )
            assert res.status_code == 200
            thread_ids_seen.append(threading.get_ident())

        t = threading.Thread(target=_other_thread)
        t.start()
        t.join()
        assert len(thread_ids_seen) == 1
        assert len(created_conns) == 4
    finally:
        transport.close()

    assert all(c.closed for c in created_conns)


def test_bounded_workers_config_validation_global_rate_limit_and_dedupe(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError):
        FetchRunConfig(workers=0)
    with pytest.raises(ValueError):
        FetchRunConfig(workers=7)
    with pytest.raises(ValueError):
        FetchRunConfig(workers=True)  # type: ignore[arg-type]

    # Shared thread-safe monotonic clock tracking per-request start timestamps across 4 workers
    clock_lock = threading.Lock()
    state = {"now": 1_000.0}

    def mono() -> float:
        with clock_lock:
            return state["now"]

    def thread_sleep(dt: float) -> None:
        # Yield briefly so concurrent threads race realistically, without blocking long
        time.sleep(min(0.002, dt))
        with clock_lock:
            if dt > 0:
                state["now"] += dt * 0.05  # advance clock minimally on sleep checks

    # Verify global RateLimiter across 4 concurrent threads never overlaps slot reservations
    limiter = RateLimiter(10.0, clock=lambda: 100.0, sleeper=lambda dt: None)
    slots: list[float] = []
    slots_lock = threading.Lock()
    barrier = threading.Barrier(4)

    orig_reserve_wait: list[float] = []

    def _acquire_worker() -> None:
        barrier.wait()
        for _ in range(3):
            w = limiter.acquire()
            with slots_lock:
                orig_reserve_wait.append(w)

    threads = [threading.Thread(target=_acquire_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # 12 acquisitions at clock=100.0, interval=0.1 -> slot waits must be 0.0, 0.1, ..., 1.1 across all threads
    assert sorted(round(x, 4) for x in orig_reserve_wait) == [
        round(0.1 * i, 4) for i in range(12)
    ]

    # Now test end-to-end run_tmdb_fetch with workers=4, duplicate IDs in input, concurrent checkpoint safety
    ckpt = tmp_path / "concurrent_ckpt.jsonl"
    seen_lock = threading.Lock()
    call_counts: dict[int, int] = {}
    worker_threads: set[int] = set()

    def concurrent_transport(url: str, headers: Any, timeout: float) -> HttpResponse:
        # Extract movie id from `/movie/{id}?`
        tid = int(url.split("/movie/")[1].split("?")[0])
        with seen_lock:
            call_counts[tid] = call_counts.get(tid, 0) + 1
            worker_threads.add(threading.get_ident())
        time.sleep(0.005)
        if tid == 99:
            return HttpResponse(status_code=404, headers={}, body=b"{}")
        return _json_response({"id": tid, "title": f"Movie {tid}", "overview": "Concurrent."})

    # Duplicate IDs 10 and 12 in input must be deduplicated BEFORE worker dispatch
    input_ids = [10, 11, 10, 12, 99, 13, 12, 14, 15, 16, 17, 18]
    summary = run_tmdb_fetch(
        input_ids,
        ckpt,
        config=FetchRunConfig(
            workers=4,
            requests_per_second=1_000.0,
            max_retries=0,
            flush_every=2,
        ),
        transport=concurrent_transport,
        utc_now_provider=_fixed_utc,
        environ={"TMDB_READ_ACCESS_TOKEN": _DUMMY_TEST_CREDENTIAL},
    )

    assert summary.requested_count == 10
    assert summary.succeeded_count == 9
    assert summary.not_found_count == 1
    assert summary.failed_count == 0
    assert summary.total_attempts == 10
    assert summary.total_retries == 0
    assert all(count == 1 for count in call_counts.values())
    assert len(worker_threads) >= 2

    loaded = load_external_tmdb_metadata_with_stats(ckpt, on_duplicate="error", strict=True)
    assert loaded.stats.total_records == 10
    assert loaded.stats.duplicate_records == 0
    assert loaded.stats.invalid_records == 0


def test_concurrent_fail_fast_on_401_preserves_completed_records(
    tmp_path: Path,
) -> None:
    ckpt = tmp_path / "auth_fail_concurrent.jsonl"

    def auth_transport(url: str, headers: Any, timeout: float) -> HttpResponse:
        tid = int(url.split("/movie/")[1].split("?")[0])
        if tid >= 5:
            return HttpResponse(status_code=401, headers={}, body=b"{}")
        return _json_response({"id": tid, "title": f"OK {tid}"})

    with pytest.raises(TmdbAuthorizationError):
        run_tmdb_fetch(
            list(range(1, 20)),
            ckpt,
            config=FetchRunConfig(workers=3, requests_per_second=1_000.0, max_retries=0),
            transport=auth_transport,
            utc_now_provider=_fixed_utc,
            environ={"TMDB_READ_ACCESS_TOKEN": _DUMMY_TEST_CREDENTIAL},
        )

    # Checkpoint remains strictly valid and duplicate-free even after concurrent abort
    if ckpt.exists():
        loaded = load_external_tmdb_metadata_with_stats(ckpt)
        assert loaded.stats.duplicate_records == 0
        assert all(rec.tmdb_id < 5 for rec in loaded.records_by_canonical_id.values())


def test_retry_telemetry_reports_429_5xx_and_timeouts_without_secrets(
    tmp_path: Path,
) -> None:
    clock = _FakeClock()
    ckpt = tmp_path / "telemetry.jsonl"
    attempts_by_id: dict[int, int] = {}

    def flaky_transport(url: str, headers: Any, timeout: float) -> HttpResponse:
        tid = int(url.split("/movie/")[1].split("?")[0])
        attempts_by_id[tid] = attempts_by_id.get(tid, 0) + 1
        attempt = attempts_by_id[tid]
        if tid == 1:
            if attempt <= 2:
                return HttpResponse(status_code=429, headers={"Retry-After": "1"}, body=b"{}")
            return _json_response({"id": 1, "title": "Recovered 429"})
        if tid == 2:
            if attempt == 1:
                return HttpResponse(status_code=503, headers={}, body=b"{}")
            return _json_response({"id": 2, "title": "Recovered 503"})
        if tid == 3:
            raise TimeoutError("simulated timeout")
        if tid == 4:
            return HttpResponse(status_code=404, headers={}, body=b"{}")
        raise AssertionError(f"Unexpected id {tid}")

    summary = run_tmdb_fetch(
        [1, 2, 3, 4],
        ckpt,
        config=FetchRunConfig(
            max_retries=2,
            base_retry_delay_seconds=0.5,
            max_retry_delay_seconds=5.0,
            requests_per_second=100.0,
        ),
        transport=flaky_transport,
        clock=clock.monotonic,
        sleeper=clock.sleep,
        epoch_clock=clock.epoch,
        utc_now_provider=_fixed_utc,
        environ={"TMDB_READ_ACCESS_TOKEN": _DUMMY_TEST_CREDENTIAL},
        rng=random.Random(1),
    )

    assert summary.succeeded_count == 2
    assert summary.not_found_count == 1
    assert summary.failed_count == 1
    # Attempts: id1=3, id2=2, id3=3 (1 + 2 retries), id4=1 => 9 attempts, 5 retries
    assert summary.total_attempts == 9
    assert summary.total_retries == 5
    assert summary.http_429_count == 2
    assert summary.retries_by_status == {429: 2, 503: 1}
    assert summary.network_timeout_count == 3
    assert summary.network_retry_count == 2

    payload = summary.to_summary_dict()
    assert payload["telemetry"] == {
        "totalAttempts": 9,
        "totalRetries": 5,
        "http429Count": 2,
        "retriesByStatus": {"429": 2, "503": 1},
        "networkTimeoutCount": 3,
        "networkRetryCount": 2,
    }
    assert _DUMMY_TEST_CREDENTIAL not in json.dumps(payload)


def test_batched_retry_error_compaction_and_journal_crash_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = tmp_path / "batched.jsonl"
    # Seed 2 ok, 1 not_found, 5 error records
    initial_rows = [
        {"tmdbId": 1, "mediaType": "movie", "status": "ok", "title": "Keep One"},
        {"tmdbId": 2, "mediaType": "movie", "status": "not_found", "httpStatus": 404},
        {"tmdbId": 3, "mediaType": "movie", "status": "error", "httpStatus": 503},
        {"tmdbId": 4, "mediaType": "movie", "status": "error", "httpStatus": 503},
        {"tmdbId": 5, "mediaType": "movie", "status": "error", "httpStatus": 503},
        {"tmdbId": 6, "mediaType": "movie", "status": "error", "httpStatus": 503},
        {"tmdbId": 7, "mediaType": "movie", "status": "error", "httpStatus": 503},
        {"tmdbId": 8, "mediaType": "movie", "status": "error", "httpStatus": 503},  # unrelated error NOT in request list
    ]
    ckpt.write_text(
        "\n".join(json.dumps(r) for r in initial_rows) + "\n",
        encoding="utf-8",
    )

    write_calls = 0
    real_atomic_write = fetcher_mod._atomic_write_jsonl

    def counting_atomic_write(*args: Any, **kwargs: Any) -> None:
        nonlocal write_calls
        write_calls += 1
        real_atomic_write(*args, **kwargs)

    monkeypatch.setattr(fetcher_mod, "_atomic_write_jsonl", counting_atomic_write)

    summary = run_tmdb_fetch(
        [1, 2, 3, 4, 5, 6, 7],
        ckpt,
        config=FetchRunConfig(
            retry_errors=True,
            retry_compact_every=3,
            requests_per_second=1_000.0,
            max_retries=0,
        ),
        transport=lambda url, h, t: _json_response(
            {
                "id": int(url.split("/movie/")[1].split("?")[0]),
                "title": f"Fixed {url.split('/movie/')[1].split('?')[0]}",
            }
        ),
        utc_now_provider=_fixed_utc,
        environ={"TMDB_READ_ACCESS_TOKEN": _DUMMY_TEST_CREDENTIAL},
    )

    # 5 replacements with retry_compact_every=3 -> exactly 2 compactions (at #3 and at close()), NOT 5!
    assert write_calls == 2
    assert summary.retried_error_count == 5
    assert summary.succeeded_count == 5
    assert not _retry_journal_path(ckpt).exists()

    loaded = load_external_tmdb_metadata_with_stats(ckpt, on_duplicate="error", strict=True)
    assert loaded.stats.total_records == 8
    assert loaded.stats.ok_records == 6  # 1 + fixed 3..7
    assert loaded.stats.not_found_records == 1  # 2 preserved
    assert loaded.stats.error_records == 1  # unrelated 8 preserved!
    assert loaded.records_by_canonical_id["movie:1"].title == "Keep One"
    assert loaded.records_by_canonical_id["movie:8"].status == "error"

    # Simulate uncompacted .retry_journal.jsonl left after hard crash -> resume replays safely
    journal = _retry_journal_path(ckpt)
    journal.write_text(
        json.dumps({"tmdbId": 8, "mediaType": "movie", "status": "ok", "title": "Journal Fixed 8"}) + "\n",
        encoding="utf-8",
    )
    recovered, _ = load_and_prepare_checkpoint(ckpt)
    assert recovered["movie:8"].status == "ok"
    assert recovered["movie:8"].title == "Journal Fixed 8"
    assert not journal.exists()


def test_atomic_replace_retries_transient_permission_error_and_preserves_on_permanent_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "ckpt.jsonl"
    target.write_text(
        json.dumps({"tmdbId": 1, "mediaType": "movie", "status": "ok", "title": "Original"}) + "\n",
        encoding="utf-8",
    )

    # Case 1: Transient PermissionError twice then success on 3rd attempt
    real_replace = os.replace
    attempts = 0
    sleep_calls: list[float] = []

    def flaky_replace(src: Any, dst: Any) -> None:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise PermissionError("WinError 32 mock lock")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    fetcher_mod._atomic_write_jsonl(
        target,
        [
            ExternalTmdbMetadata(
                tmdb_id=1,
                media_type="movie",
                title="Updated",
                overview="",
                genre_ids=(),
                original_language="en",
            )
        ],
        sleeper=lambda dt: sleep_calls.append(dt),
    )
    assert attempts == 3
    assert len(sleep_calls) == 2
    assert load_external_tmdb_metadata_with_stats(target).records_by_canonical_id["movie:1"].title == "Updated"

    # Case 2: Permanent PermissionError preserves BOTH original target and temporary file
    def always_locked(src: Any, dst: Any) -> None:
        raise PermissionError("Persistent Windows Defender mock lock")

    monkeypatch.setattr(os, "replace", always_locked)
    with pytest.raises(CheckpointReplacementError) as exc_info:
        fetcher_mod._atomic_write_jsonl(
            target,
            [
                ExternalTmdbMetadata(
                    tmdb_id=1,
                    media_type="movie",
                    title="Attempted Overwrite",
                    overview="",
                    genre_ids=(),
                    original_language="en",
                )
            ],
            sleeper=lambda dt: None,
        )

    assert exc_info.value.target_path == target
    assert exc_info.value.temp_path.is_file()
    # Original checkpoint remains intact & never deleted
    assert load_external_tmdb_metadata_with_stats(target).records_by_canonical_id["movie:1"].title == "Updated"


def test_deterministic_remaining_id_reconciliation_and_helper(
    tmp_path: Path,
) -> None:
    trained = [10, 20, 30, 40, 50]
    pilot = [40, 10]
    remaining = [tid for tid in trained if tid not in set(pilot)]
    assert remaining == [20, 30, 50]
    assert set(remaining).isdisjoint(set(pilot))
    assert (set(remaining) | set(pilot)) == set(trained)

    # Also verify exact workspace reconciliation if real local catalog files are present
    ml_root = Path(__file__).resolve().parents[1]
    idx_path = ml_root / "data" / "artifacts" / "bpr-ml25m-v1.0.0" / "item_index.json"
    pilot_path = ml_root / "data" / "interim" / "pilot_tmdb_ids.txt"
    rem_path = ml_root / "data" / "interim" / "remaining_50903_tmdb_ids.txt"
    if idx_path.is_file() and pilot_path.is_file() and rem_path.is_file():
        trained_ids = load_tmdb_movie_ids_from_source(idx_path)
        pilot_ids = load_tmdb_movie_ids_from_source(pilot_path)
        rem_ids = load_tmdb_movie_ids_from_source(rem_path)
        assert len(trained_ids) == 51203
        assert len(pilot_ids) == 300
        assert len(rem_ids) == 50903
        assert set(pilot_ids).isdisjoint(set(rem_ids))
        assert (set(pilot_ids) | set(rem_ids)) == set(trained_ids)

