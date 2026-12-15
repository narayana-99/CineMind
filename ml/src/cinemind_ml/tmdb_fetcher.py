from __future__ import annotations

import argparse
import concurrent.futures
import csv
import email.utils
import http.client
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal

from cinemind_ml.metadata import (
    DuplicateExternalMetadataError,
    ExternalMetadataValidationError,
    ExternalTmdbMetadata,
    external_metadata_to_json_dict,
    validate_external_tmdb_row,
)

TMDB_API_BASE_URL = "https://api.themoviedb.org/3"
DEFAULT_TOKEN_ENV_VAR = "TMDB_READ_ACCESS_TOKEN"
DEFAULT_SOURCE_NAME = "tmdb_api_v3"
DEFAULT_REQUESTS_PER_SECOND = 2.0
DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_RETRIES = 2
MAX_ALLOWED_RETRIES = 5
DEFAULT_BASE_RETRY_DELAY_SECONDS = 1.0
DEFAULT_MAX_RETRY_DELAY_SECONDS = 30.0
DEFAULT_WORKERS = 1
MAX_ALLOWED_WORKERS = 6
DEFAULT_RETRY_COMPACT_EVERY = 25
DEFAULT_REPLACE_MAX_ATTEMPTS = 5
DEFAULT_REPLACE_BASE_DELAY_SECONDS = 0.05
RETRYABLE_HTTP_STATUS_CODES = frozenset({429, 502, 503, 504})
PERMANENT_AUTH_STATUS_CODES = frozenset({401, 403})

_LANGUAGE_PARAM_RE = re.compile(r"^[a-z]{2}(?:-[A-Z]{2})?$")
_SANITIZED_LANGUAGE_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z]{2,4})?$")
_SANITIZED_IMDB_ID_RE = re.compile(r"^(?:tt)?\d{1,12}$")
_RETRY_AFTER_NUMERIC_RE = re.compile(r"^\d+(?:\.\d+)?$")


class TmdbFetcherError(RuntimeError):
    """Base error raised by the offline TMDB metadata fetcher."""


class MissingTmdbCredentialsError(TmdbFetcherError):
    """Raised when the required TMDB API read-access token env var is absent or empty."""


class TmdbAuthorizationError(TmdbFetcherError):
    """Raised on permanent HTTP 401/403 authentication or authorization failures."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class CheckpointCorruptionError(ExternalMetadataValidationError):
    """Raised when an existing JSONL checkpoint cannot be safely loaded."""


class CheckpointReplacementError(TmdbFetcherError):
    """Raised when atomic checkpoint replacement fails permanently (preserving temp file)."""

    def __init__(self, target_path: Path, temp_path: Path, message: str) -> None:
        super().__init__(message)
        self.target_path = target_path
        self.temp_path = temp_path


class _FetchAborted(RuntimeError):
    """Internal worker sentinel indicating another worker hit permanent auth failure."""


@dataclass(frozen=True)
class HttpResponse:
    status_code: int
    headers: Mapping[str, str]
    body: bytes


HttpTransport = Callable[[str, Mapping[str, str], float], HttpResponse]


@dataclass(frozen=True)
class FetchRunConfig:
    requests_per_second: float = DEFAULT_REQUESTS_PER_SECOND
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    base_retry_delay_seconds: float = DEFAULT_BASE_RETRY_DELAY_SECONDS
    max_retry_delay_seconds: float = DEFAULT_MAX_RETRY_DELAY_SECONDS
    language: str = "en-US"
    flush_every: int = 1
    workers: int = DEFAULT_WORKERS
    retry_compact_every: int = DEFAULT_RETRY_COMPACT_EVERY
    retry_errors: bool = False
    recover_incomplete_tail: bool = False
    dry_run: bool = False
    token_env_var: str = DEFAULT_TOKEN_ENV_VAR
    source: str = DEFAULT_SOURCE_NAME

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.requests_per_second)
            or self.requests_per_second <= 0.0
        ):
            raise ValueError("requests_per_second must be a finite number > 0.")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be a finite number > 0.")
        if (
            not isinstance(self.max_retries, int)
            or isinstance(self.max_retries, bool)
            or not (0 <= self.max_retries <= MAX_ALLOWED_RETRIES)
        ):
            raise ValueError(f"max_retries must be an integer in [0, {MAX_ALLOWED_RETRIES}].")
        if (
            not math.isfinite(self.base_retry_delay_seconds)
            or self.base_retry_delay_seconds < 0.0
        ):
            raise ValueError("base_retry_delay_seconds must be finite and >= 0.")
        if (
            not math.isfinite(self.max_retry_delay_seconds)
            or self.max_retry_delay_seconds < self.base_retry_delay_seconds
        ):
            raise ValueError(
                "max_retry_delay_seconds must be >= base_retry_delay_seconds."
            )
        if not _LANGUAGE_PARAM_RE.match(self.language):
            raise ValueError(
                f"Invalid language {self.language!r}; expected ISO tag such as 'en' or 'en-US'."
            )
        if (
            not isinstance(self.flush_every, int)
            or isinstance(self.flush_every, bool)
            or self.flush_every < 1
        ):
            raise ValueError("flush_every must be an integer >= 1.")
        if (
            not isinstance(self.workers, int)
            or isinstance(self.workers, bool)
            or not (1 <= self.workers <= MAX_ALLOWED_WORKERS)
        ):
            raise ValueError(
                f"workers must be an integer in [1, {MAX_ALLOWED_WORKERS}]."
            )
        if (
            not isinstance(self.retry_compact_every, int)
            or isinstance(self.retry_compact_every, bool)
            or self.retry_compact_every < 1
        ):
            raise ValueError("retry_compact_every must be an integer >= 1.")
        if not self.token_env_var.strip():
            raise ValueError("token_env_var must be a non-empty environment variable name.")


@dataclass(frozen=True)
class FetchAttemptStats:
    attempts: int = 0
    retries: int = 0
    http_429_count: int = 0
    retries_by_status: dict[int, int] = field(default_factory=dict)
    network_timeout_count: int = 0
    network_retry_count: int = 0


@dataclass(frozen=True)
class FetchRunSummary:
    requested_count: int
    already_completed_count: int
    skipped_previous_error_count: int
    retried_error_count: int
    succeeded_count: int
    not_found_count: int
    failed_count: int
    skipped_count: int
    remaining_count: int
    checkpoint_total_records: int
    checkpoint_ok_records: int
    checkpoint_not_found_records: int
    checkpoint_error_records: int
    recovered_incomplete_tail: bool
    dry_run: bool
    checkpoint_path: str
    total_attempts: int = 0
    total_retries: int = 0
    http_429_count: int = 0
    retries_by_status: dict[int, int] = field(default_factory=dict)
    network_timeout_count: int = 0
    network_retry_count: int = 0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "dryRun": self.dry_run,
            "checkpointPath": self.checkpoint_path,
            "requested": self.requested_count,
            "alreadyCompleted": self.already_completed_count,
            "skippedPreviousErrors": self.skipped_previous_error_count,
            "retriedPreviousErrors": self.retried_error_count,
            "successful": self.succeeded_count,
            "notFound": self.not_found_count,
            "failed": self.failed_count,
            "skipped": self.skipped_count,
            "remaining": self.remaining_count,
            "recoveredIncompleteTail": self.recovered_incomplete_tail,
            "checkpointTotals": {
                "total": self.checkpoint_total_records,
                "ok": self.checkpoint_ok_records,
                "not_found": self.checkpoint_not_found_records,
                "error": self.checkpoint_error_records,
            },
            "telemetry": {
                "totalAttempts": self.total_attempts,
                "totalRetries": self.total_retries,
                "http429Count": self.http_429_count,
                "retriesByStatus": {
                    str(k): v for k, v in sorted(self.retries_by_status.items())
                },
                "networkTimeoutCount": self.network_timeout_count,
                "networkRetryCount": self.network_retry_count,
            },
        }


def resolve_tmdb_read_access_token(
    env_var: str = DEFAULT_TOKEN_ENV_VAR,
    environ: Mapping[str, str] | None = None,
) -> str:
    """
    Reads the TMDB read-access token exclusively from the environment without
    returning, logging, or exposing secrets on failure.
    """
    source_env = os.environ if environ is None else environ
    raw = source_env.get(env_var, "")
    token = raw.strip()
    if not token:
        raise MissingTmdbCredentialsError(
            f"Missing TMDB read-access token in environment variable {env_var!r}."
        )
    return token


def _redact_token(message: str, token: str | None) -> str:
    if not token:
        return message
    return message.replace(token, "[REDACTED]")


def urllib_http_transport(
    url: str,
    headers: Mapping[str, str],
    timeout_seconds: float,
) -> HttpResponse:
    """Fallback one-shot Python standard-library HTTP GET transport."""
    request = urllib.request.Request(url=url, headers=dict(headers), method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            status = int(response.getcode() or 200)
            resp_headers = {k: v for k, v in response.headers.items()}
            body = response.read()
            return HttpResponse(status_code=status, headers=resp_headers, body=body)
    except urllib.error.HTTPError as exc:
        resp_headers = {k: v for k, v in exc.headers.items()} if exc.headers else {}
        body = exc.read() if exc.fp is not None else b""
        return HttpResponse(status_code=int(exc.code), headers=resp_headers, body=body)


class KeepAliveHttpTransport:
    """
    Thread-local persistent HTTP/HTTPS transport backed by `http.client.HTTPSConnection`.
    Connections are strictly isolated per thread, validated for `Connection: close`,
    and discarded/recreated automatically after socket or HTTP protocol failures.
    """

    def __init__(
        self,
        connection_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._connection_factory = connection_factory
        self._local = threading.local()
        self._registry_lock = threading.Lock()
        self._all_connections: set[Any] = set()
        self._created_count = 0

    @property
    def created_connection_count(self) -> int:
        with self._registry_lock:
            return self._created_count

    def _get_thread_pool(self) -> dict[tuple[str, str, float], Any]:
        pool = getattr(self._local, "connections", None)
        if pool is None:
            pool = {}
            self._local.connections = pool
        return pool

    def _create_connection(
        self,
        scheme: str,
        host: str,
        port: int | None,
        timeout_seconds: float,
    ) -> Any:
        if self._connection_factory is not None:
            conn = self._connection_factory(host, port=port, timeout=timeout_seconds)
        elif scheme == "https":
            conn = http.client.HTTPSConnection(host, port=port, timeout=timeout_seconds)
        elif scheme == "http":
            conn = http.client.HTTPConnection(host, port=port, timeout=timeout_seconds)
        else:
            raise ValueError(f"Unsupported URL scheme {scheme!r} for KeepAliveHttpTransport.")
        with self._registry_lock:
            self._all_connections.add(conn)
            self._created_count += 1
        return conn

    def _discard_connection(
        self,
        pool: dict[tuple[str, str, float], Any],
        key: tuple[str, str, float],
        conn: Any,
    ) -> None:
        if pool.get(key) is conn:
            pool.pop(key, None)
        with self._registry_lock:
            self._all_connections.discard(conn)
        try:
            conn.close()
        except Exception:
            pass

    def __call__(
        self,
        url: str,
        headers: Mapping[str, str],
        timeout_seconds: float,
    ) -> HttpResponse:
        parsed = urllib.parse.urlsplit(url)
        scheme = parsed.scheme.lower()
        host = parsed.hostname
        if not host or scheme not in ("http", "https"):
            raise ValueError(f"Invalid HTTP(S) URL for TMDB transport: {url!r}")
        port = parsed.port
        target = parsed.path or "/"
        if parsed.query:
            target = f"{target}?{parsed.query}"

        pool = self._get_thread_pool()
        key = (scheme, parsed.netloc, float(timeout_seconds))
        conn = pool.get(key)
        if conn is None:
            conn = self._create_connection(scheme, host, port, float(timeout_seconds))
            pool[key] = conn

        req_headers = dict(headers)
        req_headers.setdefault("Connection", "keep-alive")

        try:
            conn.request("GET", target, headers=req_headers)
            response = conn.getresponse()
            body = response.read()
            status_code = int(response.status)
            resp_headers = {k: v for k, v in response.getheaders()}
        except TimeoutError:
            self._discard_connection(pool, key, conn)
            raise
        except (OSError, http.client.HTTPException) as exc:
            self._discard_connection(pool, key, conn)
            if isinstance(exc, OSError):
                raise
            raise OSError(
                f"Persistent HTTP transport failure ({type(exc).__name__})."
            ) from exc

        conn_header = _get_header_case_insensitive(resp_headers, "Connection")
        if conn_header is not None and "close" in conn_header.lower():
            self._discard_connection(pool, key, conn)

        return HttpResponse(status_code=status_code, headers=resp_headers, body=body)

    def close(self) -> None:
        with self._registry_lock:
            conns = list(self._all_connections)
            self._all_connections.clear()
        pool = getattr(self._local, "connections", None)
        if isinstance(pool, dict):
            pool.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass


class RateLimiter:
    """Thread-safe reserved-slot spacing rate limiter with injectable monotonic clock and sleeper."""

    def __init__(
        self,
        requests_per_second: float,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if not math.isfinite(requests_per_second) or requests_per_second <= 0.0:
            raise ValueError("requests_per_second must be finite and > 0.")
        self._min_interval = 1.0 / requests_per_second
        self._clock = clock
        self._sleeper = sleeper
        self._lock = threading.Lock()
        self._next_allowed_time: float | None = None

    def acquire(self) -> float:
        with self._lock:
            now = float(self._clock())
            if self._next_allowed_time is None or now >= self._next_allowed_time:
                slot_time = now
            else:
                slot_time = self._next_allowed_time
            self._next_allowed_time = slot_time + self._min_interval

        wait = slot_time - float(self._clock())
        if wait > 0.0:
            self._sleeper(wait)
            return wait
        return 0.0


def parse_retry_after_seconds(
    header_value: str | None,
    max_delay_seconds: float,
    now_epoch: float | None = None,
) -> float | None:
    if not header_value:
        return None
    trimmed = header_value.strip()
    if not trimmed:
        return None

    if _RETRY_AFTER_NUMERIC_RE.match(trimmed):
        seconds = float(trimmed)
        if not math.isfinite(seconds) or seconds < 0.0:
            return None
        return min(max_delay_seconds, seconds)

    try:
        parsed_dt = email.utils.parsedate_to_datetime(trimmed)
    except (TypeError, ValueError):
        return None
    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
    now_ts = time.time() if now_epoch is None else now_epoch
    delta = parsed_dt.timestamp() - now_ts
    return min(max_delay_seconds, max(0.0, delta))


def compute_backoff_delay_seconds(
    attempt: int,
    base_delay_seconds: float,
    max_delay_seconds: float,
    rng: random.Random | None = None,
) -> float:
    exponential = base_delay_seconds * (2.0**attempt)
    jitter_cap = min(0.25, base_delay_seconds * 0.25)
    jitter = (rng.random() if rng is not None else random.random()) * jitter_cap
    return min(max_delay_seconds, exponential + jitter)


def _get_header_case_insensitive(
    headers: Mapping[str, str], target_name: str
) -> str | None:
    lowered = target_name.lower()
    for key, value in headers.items():
        if key.lower() == lowered:
            return value
    return None


def build_tmdb_movie_url(tmdb_id: int, language: str = "en-US") -> str:
    if not isinstance(tmdb_id, int) or isinstance(tmdb_id, bool) or tmdb_id <= 0:
        raise ValueError(f"Invalid tmdb_id {tmdb_id!r}; expected positive integer.")
    if not _LANGUAGE_PARAM_RE.match(language):
        raise ValueError(f"Invalid language {language!r}.")
    query = urllib.parse.urlencode({"language": language})
    return f"{TMDB_API_BASE_URL}/movie/{tmdb_id}?{query}"


def _clean_optional_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _clean_valid_release_date(value: Any) -> str | None:
    text = _clean_optional_str(value)
    if text is None or not re.match(r"^\d{4}-\d{2}-\d{2}$", text):
        return None
    try:
        parsed = date.fromisoformat(text)
    except ValueError:
        return None
    if not (1800 <= parsed.year <= 2100):
        return None
    return text


def _sanitize_optional_language(value: Any) -> str | None:
    text = _clean_optional_str(value)
    if text is None:
        return None
    lowered = text.lower()
    if _SANITIZED_LANGUAGE_RE.match(lowered):
        return lowered
    return None


def _sanitize_optional_imdb_id(value: Any) -> str | None:
    text = _clean_optional_str(value)
    if text is None:
        return None
    if _SANITIZED_IMDB_ID_RE.match(text):
        return text
    return None


def normalize_tmdb_movie_response(
    requested_tmdb_id: int,
    payload: Any,
    *,
    fetched_at_utc: str,
    source: str = DEFAULT_SOURCE_NAME,
) -> ExternalTmdbMetadata:
    """
    Normalizes a TMDB API v3 `GET /movie/{tmdb_id}` JSON payload into the
    validated Task 10.1 `ExternalTmdbMetadata` contract without inventing fields.
    Sanitizes malformed optional fields (`imdb_id`, `original_language`) to `None`
    rather than discarding valid responses, while keeping required fields strict.
    """
    if not isinstance(payload, dict):
        raise ExternalMetadataValidationError(
            f"Movie {requested_tmdb_id}: expected JSON object payload."
        )

    payload_id = payload.get("id")
    if payload_id is not None and (
        not isinstance(payload_id, int)
        or isinstance(payload_id, bool)
        or payload_id != requested_tmdb_id
    ):
        raise ExternalMetadataValidationError(
            f"Movie {requested_tmdb_id}: payload id mismatch ({payload_id!r})."
        )

    raw_title = payload.get("title")
    if not isinstance(raw_title, str) or not raw_title.strip():
        raise ExternalMetadataValidationError(
            f"Movie {requested_tmdb_id}: missing or invalid required 'title'."
        )
    title = raw_title.strip()

    raw_genres = payload.get("genres")
    genre_ids: list[int] = []
    if isinstance(raw_genres, list):
        for entry in raw_genres:
            if isinstance(entry, dict):
                gid = entry.get("id")
                if isinstance(gid, int) and not isinstance(gid, bool) and gid > 0:
                    genre_ids.append(gid)
    elif isinstance(payload.get("genre_ids"), list):
        for gid in payload["genre_ids"]:
            if isinstance(gid, int) and not isinstance(gid, bool) and gid > 0:
                genre_ids.append(gid)

    sanitized_language = _sanitize_optional_language(payload.get("original_language"))

    release_date = _clean_valid_release_date(payload.get("release_date"))
    release_year = int(release_date[:4]) if release_date is not None else None

    vote_average_raw = payload.get("vote_average")
    vote_average: float | None = None
    if (
        isinstance(vote_average_raw, (int, float))
        and not isinstance(vote_average_raw, bool)
        and math.isfinite(float(vote_average_raw))
        and 0.0 <= float(vote_average_raw) <= 10.0
    ):
        vote_average = float(vote_average_raw)

    vote_count_raw = payload.get("vote_count")
    vote_count: int | None = None
    if (
        isinstance(vote_count_raw, int)
        and not isinstance(vote_count_raw, bool)
        and vote_count_raw >= 0
    ):
        vote_count = vote_count_raw

    popularity_raw = payload.get("popularity")
    popularity: float | None = None
    if (
        isinstance(popularity_raw, (int, float))
        and not isinstance(popularity_raw, bool)
        and math.isfinite(float(popularity_raw))
        and float(popularity_raw) >= 0.0
    ):
        popularity = float(popularity_raw)

    adult = payload.get("adult") if isinstance(payload.get("adult"), bool) else None
    imdb_id = _sanitize_optional_imdb_id(payload.get("imdb_id"))

    candidate_dict: dict[str, Any] = {
        "tmdbId": requested_tmdb_id,
        "mediaType": "movie",
        "status": "ok",
        "httpStatus": 200,
        "fetchedAtUtc": fetched_at_utc,
        "source": source,
        "title": title,
        "overview": _clean_optional_str(payload.get("overview")) or "",
        "genreIds": list(dict.fromkeys(genre_ids)),
        "originalLanguage": sanitized_language,
    }
    if original_title := _clean_optional_str(payload.get("original_title")):
        candidate_dict["originalTitle"] = original_title
    if release_date is not None:
        candidate_dict["releaseDate"] = release_date
    if release_year is not None:
        candidate_dict["releaseYear"] = release_year
    if vote_average is not None:
        candidate_dict["voteAverage"] = vote_average
    if vote_count is not None:
        candidate_dict["voteCount"] = vote_count
    if popularity is not None:
        candidate_dict["popularity"] = popularity
    if adult is not None:
        candidate_dict["adult"] = adult
    if imdb_id is not None:
        candidate_dict["imdbId"] = imdb_id

    return validate_external_tmdb_row(candidate_dict)


def _make_status_record(
    tmdb_id: int,
    status: Literal["not_found", "error"],
    *,
    http_status: int | None,
    fetched_at_utc: str,
    source: str,
) -> ExternalTmdbMetadata:
    payload: dict[str, Any] = {
        "tmdbId": tmdb_id,
        "mediaType": "movie",
        "status": status,
        "fetchedAtUtc": fetched_at_utc,
        "source": source,
        "title": "",
        "overview": "",
        "genreIds": [],
        "originalLanguage": "",
    }
    if http_status is not None:
        payload["httpStatus"] = http_status
    return validate_external_tmdb_row(payload)


def _is_timeout_exception(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(
        getattr(exc, "reason", None), TimeoutError
    ):
        return True
    return "timed out" in str(exc).lower()


def _fetch_single_movie_with_telemetry(
    tmdb_id: int,
    *,
    token: str,
    config: FetchRunConfig,
    transport: HttpTransport,
    rate_limiter: RateLimiter | None = None,
    sleeper: Callable[[float], None] = time.sleep,
    epoch_clock: Callable[[], float] = time.time,
    utc_now_provider: Callable[[], datetime] | None = None,
    rng: random.Random | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[ExternalTmdbMetadata, FetchAttemptStats]:
    """Internal worker returning both normalized record and per-item retry telemetry."""
    url = build_tmdb_movie_url(tmdb_id, config.language)
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }
    now_dt_fn = utc_now_provider or (lambda: datetime.now(tz=timezone.utc))

    attempts = 0
    retries = 0
    http_429_count = 0
    retries_by_status: dict[int, int] = {}
    network_timeout_count = 0
    network_retry_count = 0

    def _stats() -> FetchAttemptStats:
        return FetchAttemptStats(
            attempts=attempts,
            retries=retries,
            http_429_count=http_429_count,
            retries_by_status=dict(retries_by_status),
            network_timeout_count=network_timeout_count,
            network_retry_count=network_retry_count,
        )

    last_http_status: int | None = None
    for attempt in range(config.max_retries + 1):
        if stop_event is not None and stop_event.is_set():
            raise _FetchAborted()
        if rate_limiter is not None:
            rate_limiter.acquire()
        if stop_event is not None and stop_event.is_set():
            raise _FetchAborted()

        attempts += 1
        try:
            response = transport(url, headers, config.timeout_seconds)
        except (TimeoutError, OSError, urllib.error.URLError, http.client.HTTPException) as exc:
            last_http_status = None
            _ = _redact_token(str(exc), token)
            if _is_timeout_exception(exc):
                network_timeout_count += 1
            if attempt < config.max_retries:
                retries += 1
                network_retry_count += 1
                delay = compute_backoff_delay_seconds(
                    attempt,
                    config.base_retry_delay_seconds,
                    config.max_retry_delay_seconds,
                    rng=rng,
                )
                if delay > 0.0 and (stop_event is None or not stop_event.is_set()):
                    sleeper(delay)
                continue
            return (
                _make_status_record(
                    tmdb_id,
                    "error",
                    http_status=None,
                    fetched_at_utc=now_dt_fn().isoformat(),
                    source=config.source,
                ),
                _stats(),
            )

        status_code = int(response.status_code)
        last_http_status = status_code

        if status_code in PERMANENT_AUTH_STATUS_CODES:
            if stop_event is not None:
                stop_event.set()
            raise TmdbAuthorizationError(
                status_code,
                f"TMDB API rejected credentials with HTTP {status_code} while fetching movie {tmdb_id}.",
            )

        if status_code == 404:
            return (
                _make_status_record(
                    tmdb_id,
                    "not_found",
                    http_status=404,
                    fetched_at_utc=now_dt_fn().isoformat(),
                    source=config.source,
                ),
                _stats(),
            )

        if status_code == 200:
            fetched_iso = now_dt_fn().isoformat()
            try:
                decoded = json.loads(response.body.decode("utf-8"))
                return (
                    normalize_tmdb_movie_response(
                        tmdb_id,
                        decoded,
                        fetched_at_utc=fetched_iso,
                        source=config.source,
                    ),
                    _stats(),
                )
            except (UnicodeDecodeError, json.JSONDecodeError, ExternalMetadataValidationError):
                return (
                    _make_status_record(
                        tmdb_id,
                        "error",
                        http_status=200,
                        fetched_at_utc=fetched_iso,
                        source=config.source,
                    ),
                    _stats(),
                )

        if status_code == 429:
            http_429_count += 1

        if status_code in RETRYABLE_HTTP_STATUS_CODES and attempt < config.max_retries:
            retries += 1
            retries_by_status[status_code] = retries_by_status.get(status_code, 0) + 1
            retry_after_header = _get_header_case_insensitive(
                response.headers, "Retry-After"
            )
            delay = parse_retry_after_seconds(
                retry_after_header,
                config.max_retry_delay_seconds,
                now_epoch=epoch_clock(),
            )
            if delay is None:
                delay = compute_backoff_delay_seconds(
                    attempt,
                    config.base_retry_delay_seconds,
                    config.max_retry_delay_seconds,
                    rng=rng,
                )
            if delay > 0.0 and (stop_event is None or not stop_event.is_set()):
                sleeper(delay)
            continue

        return (
            _make_status_record(
                tmdb_id,
                "error",
                http_status=last_http_status,
                fetched_at_utc=now_dt_fn().isoformat(),
                source=config.source,
            ),
            _stats(),
        )

    return (
        _make_status_record(
            tmdb_id,
            "error",
            http_status=last_http_status,
            fetched_at_utc=now_dt_fn().isoformat(),
            source=config.source,
        ),
        _stats(),
    )


def fetch_single_movie_metadata(
    tmdb_id: int,
    *,
    token: str,
    config: FetchRunConfig,
    transport: HttpTransport = urllib_http_transport,
    rate_limiter: RateLimiter | None = None,
    sleeper: Callable[[float], None] = time.sleep,
    epoch_clock: Callable[[], float] = time.time,
    utc_now_provider: Callable[[], datetime] | None = None,
    rng: random.Random | None = None,
) -> ExternalTmdbMetadata:
    """
    Fetches and validates a single movie from TMDB API v3 (`GET /movie/{tmdb_id}`):
    - HTTP 200 -> normalized `status="ok"` record (or `status="error"` if payload invalid).
    - HTTP 404 -> permanent `status="not_found"` record without retry.
    - HTTP 401/403 -> permanent `TmdbAuthorizationError` raised immediately without retry.
    - HTTP 429/502/503/504 or transient network error/timeout -> bounded retry with
      `Retry-After` or exponential backoff + jitter; exhausted failures yield `status="error"`.
    """
    record, _ = _fetch_single_movie_with_telemetry(
        tmdb_id,
        token=token,
        config=config,
        transport=transport,
        rate_limiter=rate_limiter,
        sleeper=sleeper,
        epoch_clock=epoch_clock,
        utc_now_provider=utc_now_provider,
        rng=rng,
    )
    return record


def _atomic_replace_with_retry(
    tmp_path: Path,
    target_path: Path,
    *,
    sleeper: Callable[[float], None] = time.sleep,
    max_attempts: int = DEFAULT_REPLACE_MAX_ATTEMPTS,
    base_delay_seconds: float = DEFAULT_REPLACE_BASE_DELAY_SECONDS,
) -> None:
    """
    Replaces `target_path` with `tmp_path`, retrying transient Windows `PermissionError`
    locking cleanly. Never deletes `target_path`, and preserves `tmp_path` on permanent failure.
    """
    attempts = max(1, int(max_attempts))
    last_exc: PermissionError | None = None
    for attempt in range(attempts):
        try:
            os.replace(tmp_path, target_path)
            return
        except PermissionError as exc:
            last_exc = exc
            if attempt < attempts - 1:
                delay = min(0.5, base_delay_seconds * (2.0**attempt))
                if delay > 0.0:
                    sleeper(delay)

    raise CheckpointReplacementError(
        target_path=target_path,
        temp_path=tmp_path,
        message=(
            f"Atomic checkpoint replacement failed for {target_path} after {attempts} attempts "
            f"due to file lock ({type(last_exc).__name__ if last_exc else 'PermissionError'}). "
            f"Preserved staged temporary checkpoint at {tmp_path} without modifying {target_path}."
        ),
    ) from last_exc


def _atomic_write_jsonl(
    target_path: Path,
    records: Sequence[ExternalTmdbMetadata],
    *,
    sleeper: Callable[[float], None] = time.sleep,
) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                payload = external_metadata_to_json_dict(record)
                validated = validate_external_tmdb_row(payload)
                serialized = json.dumps(
                    external_metadata_to_json_dict(validated),
                    sort_keys=True,
                )
                handle.write(serialized + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    _atomic_replace_with_retry(tmp_path, target_path, sleeper=sleeper)


def _retry_journal_path(checkpoint_path: Path) -> Path:
    return checkpoint_path.with_name(f".{checkpoint_path.name}.retry_journal.jsonl")


def _parse_jsonl_records(
    file_path: Path,
    *,
    recover_incomplete_tail: bool,
    allow_duplicates: bool,
) -> tuple[list[ExternalTmdbMetadata], bool]:
    raw_text = file_path.read_text(encoding="utf-8")
    non_empty_lines = [
        (idx, line.strip())
        for idx, line in enumerate(raw_text.splitlines(), start=1)
        if line.strip()
    ]
    if not non_empty_lines:
        return [], False

    parsed: list[ExternalTmdbMetadata] = []
    seen_keys: set[str] = set()
    recovered_tail = False
    last_pos = len(non_empty_lines) - 1

    for pos, (line_no, line_text) in enumerate(non_empty_lines):
        try:
            decoded = json.loads(line_text)
        except json.JSONDecodeError as exc:
            if pos == last_pos and recover_incomplete_tail:
                recovered_tail = True
                break
            raise CheckpointCorruptionError(
                f"Corrupted or incomplete JSONL checkpoint at line #{line_no} in {file_path}: {exc}"
            ) from exc

        try:
            record = validate_external_tmdb_row(decoded, index=line_no)
        except ExternalMetadataValidationError as exc:
            raise CheckpointCorruptionError(
                f"Invalid metadata record at line #{line_no} in {file_path}: {exc}"
            ) from exc

        canonical_id = f"{record.media_type}:{record.tmdb_id}"
        if not allow_duplicates and canonical_id in seen_keys:
            raise DuplicateExternalMetadataError(
                f"Duplicate checkpoint record for ({record.media_type!r}, {record.tmdb_id}) at line #{line_no}."
            )
        seen_keys.add(canonical_id)
        parsed.append(record)

    return parsed, recovered_tail


def load_and_prepare_checkpoint(
    checkpoint_path: Path,
    *,
    recover_incomplete_tail: bool = False,
    dry_run: bool = False,
    sleeper: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, ExternalTmdbMetadata], bool]:
    """
    Loads and validates an existing JSONL checkpoint safely (plus any uncompacted
    `.retry_journal.jsonl` left by an interrupted `--retry-errors` batch):
    - Enforces zero duplicate `(media_type, tmdb_id)` records in main checkpoint.
    - Rejects corrupted/incomplete lines by default without silently accepting bad data.
    - When `recover_incomplete_tail=True`, discards ONLY an incomplete JSON trailing line
      (never middle lines) and atomically rewrites the clean valid prefix unless `dry_run=True`.
    """
    if checkpoint_path.exists() and checkpoint_path.is_dir():
        raise CheckpointCorruptionError(
            f"Checkpoint path points to a directory, expected file: {checkpoint_path}"
        )

    records: dict[str, ExternalTmdbMetadata] = {}
    recovered_tail = False

    if checkpoint_path.is_file():
        main_list, main_recovered = _parse_jsonl_records(
            checkpoint_path,
            recover_incomplete_tail=recover_incomplete_tail,
            allow_duplicates=False,
        )
        recovered_tail = main_recovered
        for rec in main_list:
            records[f"{rec.media_type}:{rec.tmdb_id}"] = rec

    journal_path = _retry_journal_path(checkpoint_path)
    journal_replayed = False
    if journal_path.is_file():
        journal_list, journal_recovered = _parse_jsonl_records(
            journal_path,
            recover_incomplete_tail=recover_incomplete_tail,
            allow_duplicates=True,
        )
        if journal_recovered:
            recovered_tail = True
        for rec in journal_list:
            records[f"{rec.media_type}:{rec.tmdb_id}"] = rec
            journal_replayed = True

    if (recovered_tail or journal_replayed) and not dry_run:
        if records or checkpoint_path.is_file():
            _atomic_write_jsonl(
                checkpoint_path, list(records.values()), sleeper=sleeper
            )
        if journal_path.is_file():
            journal_path.unlink(missing_ok=True)

    return records, recovered_tail


def _read_last_line_bytes(path: Path) -> bytes:
    """Reads the final line bytes cleanly from the end of a non-empty file."""
    chunk_size = 4096
    with path.open("rb") as rb:
        rb.seek(0, os.SEEK_END)
        pos = rb.tell()
        buffer = b""
        while pos > 0:
            read_len = min(chunk_size, pos)
            pos -= read_len
            rb.seek(pos)
            chunk = rb.read(read_len)
            newline_idx = chunk.rfind(b"\n")
            if newline_idx != -1:
                return chunk[newline_idx + 1 :] + buffer
            buffer = chunk + buffer
        return buffer


def _ensure_trailing_newline_before_append(path: Path) -> None:
    """
    Verifies a non-empty JSONL checkpoint ends with a newline before appending.
    If a final complete record lacks a trailing newline, repairs the boundary
    without discarding malformed data or bypassing corruption checks.
    """
    if not path.is_file():
        return
    if path.stat().st_size == 0:
        return

    with path.open("rb") as rb:
        rb.seek(-1, os.SEEK_END)
        if rb.read(1) == b"\n":
            return

    last_line_bytes = _read_last_line_bytes(path)
    try:
        last_line_text = last_line_bytes.decode("utf-8").strip()
        decoded = json.loads(last_line_text)
        validate_external_tmdb_row(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError, ExternalMetadataValidationError) as exc:
        raise CheckpointCorruptionError(
            f"Cannot safely append to checkpoint {path}: final line without newline is malformed ({exc})."
        ) from exc

    with path.open("ab") as ab:
        ab.write(b"\n")
        ab.flush()
        os.fsync(ab.fileno())


class _CheckpointWriter:
    """
    Thread-safe checkpoint writer managing:
    - Immediate/batched JSONL appends for new records (with trailing-newline safety)
    - Crash-safe recovery journal + batched atomic compaction for `--retry-errors`
    - Windows-compatible handle closing & lock synchronization
    """

    def __init__(
        self,
        checkpoint_path: Path,
        flush_every: int = 1,
        retry_compact_every: int = DEFAULT_RETRY_COMPACT_EVERY,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self._path = checkpoint_path
        self._journal_path = _retry_journal_path(checkpoint_path)
        self._flush_every = flush_every
        self._retry_compact_every = retry_compact_every
        self._sleeper = sleeper
        self._lock = threading.Lock()
        self._append_handle: Any = None
        self._unflushed_count = 0
        self._journal_handle: Any = None
        self._unflushed_journal_count = 0
        self._pending_replacements = 0
        self._all_records_ref: dict[str, ExternalTmdbMetadata] | None = None
        self._compaction_count = 0

    @property
    def compaction_count(self) -> int:
        with self._lock:
            return self._compaction_count

    def _close_handles_locked(self) -> None:
        if self._append_handle is not None:
            self._append_handle.flush()
            self._append_handle.close()
            self._append_handle = None
            self._unflushed_count = 0
        if self._journal_handle is not None:
            self._journal_handle.flush()
            self._journal_handle.close()
            self._journal_handle = None
            self._unflushed_journal_count = 0

    def _compact_locked(self, all_records: dict[str, ExternalTmdbMetadata]) -> None:
        self._close_handles_locked()
        _atomic_write_jsonl(
            self._path,
            list(all_records.values()),
            sleeper=self._sleeper,
        )
        self._pending_replacements = 0
        self._compaction_count += 1
        if self._journal_path.exists():
            self._journal_path.unlink(missing_ok=True)

    def record_write(
        self,
        record: ExternalTmdbMetadata,
        all_records: dict[str, ExternalTmdbMetadata],
        *,
        is_replacement: bool,
    ) -> None:
        validated = validate_external_tmdb_row(external_metadata_to_json_dict(record))
        canonical_id = f"{validated.media_type}:{validated.tmdb_id}"
        line = json.dumps(external_metadata_to_json_dict(validated), sort_keys=True) + "\n"

        with self._lock:
            all_records[canonical_id] = validated
            self._all_records_ref = all_records

            if is_replacement:
                if self._journal_handle is None:
                    self._journal_path.parent.mkdir(parents=True, exist_ok=True)
                    _ensure_trailing_newline_before_append(self._journal_path)
                    self._journal_handle = self._journal_path.open(
                        "a", encoding="utf-8", newline="\n"
                    )
                self._journal_handle.write(line)
                self._unflushed_journal_count += 1
                if self._unflushed_journal_count >= self._flush_every:
                    self._journal_handle.flush()
                    self._unflushed_journal_count = 0

                self._pending_replacements += 1
                if self._pending_replacements >= self._retry_compact_every:
                    self._compact_locked(all_records)
                return

            if not self._path.exists():
                self._close_handles_locked()
                _atomic_write_jsonl(
                    self._path, [validated], sleeper=self._sleeper
                )
                return

            if self._append_handle is None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                _ensure_trailing_newline_before_append(self._path)
                self._append_handle = self._path.open(
                    "a", encoding="utf-8", newline="\n"
                )

            self._append_handle.write(line)
            self._unflushed_count += 1
            if self._unflushed_count >= self._flush_every:
                self._append_handle.flush()
                self._unflushed_count = 0

    def close(self) -> None:
        with self._lock:
            try:
                if (
                    self._pending_replacements > 0
                    and self._all_records_ref is not None
                ):
                    self._compact_locked(self._all_records_ref)
            finally:
                self._close_handles_locked()


def _dedupe_positive_int_ids(raw_ids: Sequence[int]) -> list[int]:
    unique: dict[int, None] = {}
    for item in raw_ids:
        if isinstance(item, int) and not isinstance(item, bool) and item > 0:
            unique[item] = None
        else:
            raise ValueError(f"Invalid TMDB movie ID {item!r}; expected positive integer.")
    return list(unique.keys())


def run_tmdb_fetch(
    tmdb_ids: Sequence[int],
    checkpoint_path: Path,
    *,
    config: FetchRunConfig | None = None,
    transport: HttpTransport | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
    epoch_clock: Callable[[], float] = time.time,
    utc_now_provider: Callable[[], datetime] | None = None,
    environ: Mapping[str, str] | None = None,
    rng: random.Random | None = None,
) -> FetchRunSummary:
    """
    Executes or previews a resumable offline TMDB metadata acquisition batch.
    Supports thread-local HTTP keep-alive connection reuse, bounded global-rate
    concurrency (`--workers` 1..6), batched `--retry-errors` compaction, and
    detailed retry telemetry. Never modifies MovieLens inputs or splits.
    """
    cfg = config or FetchRunConfig()
    unique_ids = _dedupe_positive_int_ids(tmdb_ids)

    token: str | None = None
    if not cfg.dry_run:
        token = resolve_tmdb_read_access_token(cfg.token_env_var, environ=environ)

    records, recovered_tail = load_and_prepare_checkpoint(
        checkpoint_path,
        recover_incomplete_tail=cfg.recover_incomplete_tail,
        dry_run=cfg.dry_run,
        sleeper=sleeper,
    )

    already_completed = 0
    skipped_previous_error = 0
    to_fetch: list[tuple[int, bool]] = []

    for tid in unique_ids:
        cid = f"movie:{tid}"
        existing = records.get(cid)
        if existing is None:
            to_fetch.append((tid, False))
        elif existing.status in ("ok", "not_found"):
            already_completed += 1
        elif existing.status == "error":
            if cfg.retry_errors:
                to_fetch.append((tid, True))
            else:
                skipped_previous_error += 1

    skipped = already_completed + skipped_previous_error

    if cfg.dry_run:
        return FetchRunSummary(
            requested_count=len(unique_ids),
            already_completed_count=already_completed,
            skipped_previous_error_count=skipped_previous_error,
            retried_error_count=0,
            succeeded_count=0,
            not_found_count=0,
            failed_count=0,
            skipped_count=skipped,
            remaining_count=len(to_fetch),
            checkpoint_total_records=len(records),
            checkpoint_ok_records=sum(1 for r in records.values() if r.status == "ok"),
            checkpoint_not_found_records=sum(
                1 for r in records.values() if r.status == "not_found"
            ),
            checkpoint_error_records=sum(
                1 for r in records.values() if r.status == "error"
            ),
            recovered_incomplete_tail=recovered_tail,
            dry_run=True,
            checkpoint_path=str(checkpoint_path),
        )

    assert token is not None
    owned_transport: KeepAliveHttpTransport | None = None
    active_transport: HttpTransport
    if transport is not None:
        active_transport = transport
    else:
        owned_transport = KeepAliveHttpTransport()
        active_transport = owned_transport

    limiter = RateLimiter(
        cfg.requests_per_second,
        clock=clock,
        sleeper=sleeper,
    )
    writer = _CheckpointWriter(
        checkpoint_path,
        flush_every=cfg.flush_every,
        retry_compact_every=cfg.retry_compact_every,
        sleeper=sleeper,
    )

    succeeded = 0
    not_found = 0
    failed = 0
    retried_errors = 0
    total_attempts = 0
    total_retries = 0
    http_429_count = 0
    retries_by_status: dict[int, int] = {}
    network_timeout_count = 0
    network_retry_count = 0

    def _accumulate(stats: FetchAttemptStats, result: ExternalTmdbMetadata, is_rep: bool) -> None:
        nonlocal succeeded, not_found, failed, retried_errors
        nonlocal total_attempts, total_retries, http_429_count
        nonlocal network_timeout_count, network_retry_count
        total_attempts += stats.attempts
        total_retries += stats.retries
        http_429_count += stats.http_429_count
        network_timeout_count += stats.network_timeout_count
        network_retry_count += stats.network_retry_count
        for code, count in stats.retries_by_status.items():
            retries_by_status[code] = retries_by_status.get(code, 0) + count
        if is_rep:
            retried_errors += 1
        if result.status == "ok":
            succeeded += 1
        elif result.status == "not_found":
            not_found += 1
        else:
            failed += 1

    try:
        if cfg.workers == 1:
            for tid, is_retry_replacement in to_fetch:
                result, stats = _fetch_single_movie_with_telemetry(
                    tid,
                    token=token,
                    config=cfg,
                    transport=active_transport,
                    rate_limiter=limiter,
                    sleeper=sleeper,
                    epoch_clock=epoch_clock,
                    utc_now_provider=utc_now_provider,
                    rng=rng,
                )
                writer.record_write(
                    result,
                    records,
                    is_replacement=is_retry_replacement,
                )
                _accumulate(stats, result, is_retry_replacement)
        else:
            stop_event = threading.Event()
            auth_error: TmdbAuthorizationError | None = None
            worker_error: BaseException | None = None
            max_in_flight = cfg.workers * 4
            task_iter = iter(to_fetch)

            def _worker(tid: int, is_rep: bool) -> tuple[ExternalTmdbMetadata, FetchAttemptStats, bool]:
                rec, st = _fetch_single_movie_with_telemetry(
                    tid,
                    token=token,
                    config=cfg,
                    transport=active_transport,
                    rate_limiter=limiter,
                    sleeper=sleeper,
                    epoch_clock=epoch_clock,
                    utc_now_provider=utc_now_provider,
                    rng=rng,
                    stop_event=stop_event,
                )
                return rec, st, is_rep

            with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.workers) as pool:
                in_flight: set[concurrent.futures.Future[tuple[ExternalTmdbMetadata, FetchAttemptStats, bool]]] = set()

                def _refill() -> None:
                    if stop_event.is_set():
                        return
                    while len(in_flight) < max_in_flight:
                        try:
                            tid, is_rep = next(task_iter)
                        except StopIteration:
                            break
                        in_flight.add(pool.submit(_worker, tid, is_rep))

                _refill()
                while in_flight:
                    done, pending = concurrent.futures.wait(
                        in_flight,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    in_flight = set(pending)
                    for fut in done:
                        try:
                            result, stats, is_rep = fut.result()
                        except _FetchAborted:
                            continue
                        except TmdbAuthorizationError as exc:
                            stop_event.set()
                            if auth_error is None:
                                auth_error = exc
                            continue
                        except BaseException as exc:
                            stop_event.set()
                            if worker_error is None:
                                worker_error = exc
                            continue

                        writer.record_write(
                            result,
                            records,
                            is_replacement=is_rep,
                        )
                        _accumulate(stats, result, is_rep)
                    if not stop_event.is_set():
                        _refill()

            if auth_error is not None:
                raise auth_error
            if worker_error is not None:
                raise worker_error
    finally:
        writer.close()
        if owned_transport is not None:
            owned_transport.close()

    processed_now = succeeded + not_found + failed
    return FetchRunSummary(
        requested_count=len(unique_ids),
        already_completed_count=already_completed,
        skipped_previous_error_count=skipped_previous_error,
        retried_error_count=retried_errors,
        succeeded_count=succeeded,
        not_found_count=not_found,
        failed_count=failed,
        skipped_count=skipped,
        remaining_count=max(0, len(to_fetch) - processed_now),
        checkpoint_total_records=len(records),
        checkpoint_ok_records=sum(1 for r in records.values() if r.status == "ok"),
        checkpoint_not_found_records=sum(
            1 for r in records.values() if r.status == "not_found"
        ),
        checkpoint_error_records=sum(1 for r in records.values() if r.status == "error"),
        recovered_incomplete_tail=recovered_tail,
        dry_run=False,
        checkpoint_path=str(checkpoint_path),
        total_attempts=total_attempts,
        total_retries=total_retries,
        http_429_count=http_429_count,
        retries_by_status=retries_by_status,
        network_timeout_count=network_timeout_count,
        network_retry_count=network_retry_count,
    )


def load_tmdb_movie_ids_from_source(
    source_path: Path,
    *,
    split: Literal["all", "train", "val", "test"] = "all",
    limit: int | None = None,
) -> list[int]:
    """
    Loads unique positive TMDB movie IDs cleanly from canonical pipeline files:
    - `.npz` (`canonical_splits.npz`): `train_tmdb_id`, `val_tmdb_id`, `test_tmdb_id`
    - `.json` (`item_index.json` `{"items": [...]}` or JSON int/dict list)
    - `.jsonl` (`canonical_metadata.jsonl` or `crosswalk_audit.jsonl`)
    - `.csv` (`links.csv` with `tmdbId` header)
    - `.txt` (one positive integer TMDB ID per line)
    """
    if not source_path.is_file():
        raise FileNotFoundError(f"ID source file does not exist: {source_path}")
    if limit is not None and limit < 1:
        raise ValueError("limit must be >= 1 when specified.")

    suffix = source_path.suffix.lower()
    ordered_ids: list[int] = []

    if suffix == ".npz":
        import numpy as np

        key_map = {
            "all": ("train_tmdb_id", "val_tmdb_id", "test_tmdb_id"),
            "train": ("train_tmdb_id",),
            "val": ("val_tmdb_id",),
            "test": ("test_tmdb_id",),
        }
        with np.load(source_path) as npz:
            parts = [np.unique(npz[k]) for k in key_map[split] if k in npz.files]
            if not parts:
                raise ValueError(f"No TMDB ID arrays found in {source_path} for split={split!r}.")
            combined = np.unique(np.concatenate(parts))
            ordered_ids = [int(x) for x in combined.tolist() if int(x) > 0]
    elif suffix == ".json":
        loaded = json.loads(source_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("items"), list):
            for entry in loaded["items"]:
                if isinstance(entry, dict) and entry.get("mediaType", "movie") == "movie":
                    tid = entry.get("tmdbId") or entry.get("tmdb_id")
                    if isinstance(tid, int) and not isinstance(tid, bool) and tid > 0:
                        ordered_ids.append(tid)
        elif isinstance(loaded, list):
            for entry in loaded:
                if isinstance(entry, int) and not isinstance(entry, bool) and entry > 0:
                    ordered_ids.append(entry)
                elif isinstance(entry, dict):
                    tid = entry.get("tmdbId") or entry.get("tmdb_id") or entry.get("id")
                    if isinstance(tid, int) and not isinstance(tid, bool) and tid > 0:
                        ordered_ids.append(tid)
        else:
            raise ValueError(f"Unsupported JSON ID list structure in {source_path}.")
    elif suffix == ".jsonl":
        for line in source_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                continue
            canonical_id = obj.get("canonical_id") or obj.get("canonicalId")
            if isinstance(canonical_id, str) and not canonical_id.startswith("movie:"):
                continue
            tid = obj.get("tmdb_id") or obj.get("tmdbId")
            if tid is None and isinstance(canonical_id, str) and canonical_id.startswith("movie:"):
                raw_tid = canonical_id.split(":", 1)[1]
                if raw_tid.isdigit():
                    tid = int(raw_tid)
            if isinstance(tid, int) and not isinstance(tid, bool) and tid > 0:
                ordered_ids.append(tid)
    elif suffix == ".csv":
        with source_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or "tmdbId" not in reader.fieldnames:
                raise ValueError(f"CSV ID file {source_path} must contain 'tmdbId' column.")
            for row in reader:
                raw_tid = str(row.get("tmdbId") or "").strip()
                if raw_tid.endswith(".0"):
                    raw_tid = raw_tid[:-2]
                if raw_tid.isdigit():
                    tid = int(raw_tid)
                    if tid > 0:
                        ordered_ids.append(tid)
    else:
        for line in source_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.isdigit() and int(stripped) > 0:
                ordered_ids.append(int(stripped))
            else:
                raise ValueError(f"Invalid TMDB ID line {stripped!r} in {source_path}.")

    unique = _dedupe_positive_int_ids(ordered_ids)
    return unique[:limit] if limit is not None else unique


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run CineMind offline resumable TMDB API v3 movie metadata acquisition (Task 10.2)."
    )
    parser.add_argument(
        "--ids-file",
        type=Path,
        required=True,
        help="Path to ID source (.npz, item_index .json, .jsonl, links .csv, or .txt).",
    )
    parser.add_argument(
        "--split",
        choices=("all", "train", "val", "test"),
        default="all",
        help="Split to extract when --ids-file points to a .npz archive (default: all).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of IDs from --ids-file (useful for pilot tests).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSONL checkpoint path.",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=DEFAULT_REQUESTS_PER_SECOND,
        help=f"Maximum requests per second (default: {DEFAULT_REQUESTS_PER_SECOND}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"HTTP connection/read timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"Maximum retries for 429/502/503/504 and transient network errors (default: {DEFAULT_MAX_RETRIES}).",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en-US",
        help="TMDB API language query parameter (default: en-US).",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=1,
        help="Flush checkpoint writes after every N new records (default: 1).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Bounded concurrent worker threads sharing the global rate limiter (1..{MAX_ALLOWED_WORKERS}, default: {DEFAULT_WORKERS}).",
    )
    parser.add_argument(
        "--retry-compact-every",
        type=int,
        default=DEFAULT_RETRY_COMPACT_EVERY,
        help=f"Batch compaction interval when rewriting retried error records (default: {DEFAULT_RETRY_COMPACT_EVERY}).",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Re-attempt TMDB IDs previously recorded with status='error'.",
    )
    parser.add_argument(
        "--recover-incomplete-tail",
        action="store_true",
        help="Safely truncate ONLY an incomplete trailing JSONL line before resuming.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect IDs and checkpoint state without calling TMDB or writing files.",
    )
    parser.add_argument(
        "--token-env",
        type=str,
        default=DEFAULT_TOKEN_ENV_VAR,
        help=f"Environment variable holding TMDB bearer token (default: {DEFAULT_TOKEN_ENV_VAR}).",
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    transport: HttpTransport | None = None,
    environ: Mapping[str, str] | None = None,
) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    cfg = FetchRunConfig(
        requests_per_second=args.rate,
        timeout_seconds=args.timeout,
        max_retries=args.max_retries,
        language=args.language,
        flush_every=args.flush_every,
        workers=args.workers,
        retry_compact_every=args.retry_compact_every,
        retry_errors=args.retry_errors,
        recover_incomplete_tail=args.recover_incomplete_tail,
        dry_run=args.dry_run,
        token_env_var=args.token_env,
    )

    tmdb_ids = load_tmdb_movie_ids_from_source(
        args.ids_file,
        split=args.split,
        limit=args.limit,
    )

    try:
        summary = run_tmdb_fetch(
            tmdb_ids,
            args.output,
            config=cfg,
            transport=transport,
            environ=environ,
        )
    except (
        TmdbFetcherError,
        CheckpointCorruptionError,
        DuplicateExternalMetadataError,
    ) as exc:
        env_map = os.environ if environ is None else environ
        secret = env_map.get(args.token_env)
        print(
            json.dumps(
                {
                    "status": "error",
                    "errorType": type(exc).__name__,
                    "message": _redact_token(str(exc), secret),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 1

    print(json.dumps(summary.to_summary_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
