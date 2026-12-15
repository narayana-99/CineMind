from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from cinemind_ml.movielens import MovieRecord, TagSummary
    from cinemind_ml.tmdb_mapping import CrosswalkSummary

VALID_MEDIA_TYPES = ("movie", "tv")
VALID_FETCH_STATUSES = ("ok", "not_found", "error")
VALID_DUPLICATE_POLICIES = ("error", "keep_first")

_RELEASE_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_LANGUAGE_TAG_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z]{2,4})?$")
_IMDB_ID_RE = re.compile(r"^(?:tt)?\d{1,12}$")

_MIN_YEAR = 1800
_MAX_YEAR = 2100


class ExternalMetadataValidationError(ValueError):
    """Raised when an external TMDB metadata file or record fails validation."""


class DuplicateExternalMetadataError(ExternalMetadataValidationError):
    """Raised when duplicate `(media_type, tmdb_id)` records exist under strict policy."""


@dataclass(frozen=True)
class ExternalTmdbMetadata:
    tmdb_id: int
    media_type: str  # "movie" | "tv"
    title: str
    overview: str
    genre_ids: tuple[int, ...]
    original_language: str
    original_title: str | None = None
    release_date: str | None = None
    release_year: int | None = None
    vote_average: float | None = None
    vote_count: int | None = None
    popularity: float | None = None
    adult: bool | None = None
    imdb_id: str | None = None
    status: str = "ok"  # "ok" | "not_found" | "error"
    http_status: int | None = None
    fetched_at_utc: str | None = None
    source: str | None = None


@dataclass(frozen=True)
class ExternalMetadataLoadStats:
    metadata_file_present: bool
    total_records: int
    ok_records: int
    not_found_records: int
    error_records: int
    duplicate_records: int
    invalid_records: int
    duplicate_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExternalMetadataLoadResult:
    records_by_canonical_id: dict[str, ExternalTmdbMetadata]
    stats: ExternalMetadataLoadStats


@dataclass(frozen=True)
class CanonicalMediaMetadata:
    canonical_id: str
    tmdb_id: int
    media_type: str
    title: str
    overview: str
    genre_ids: tuple[int, ...]
    original_language: str
    movielens_source_movie_ids: tuple[int, ...]
    movielens_tags: tuple[str, ...]
    movielens_genres_raw: tuple[str, ...]
    has_tmdb_metadata: bool
    original_title: str | None = None
    release_date: str | None = None
    release_year: int | None = None
    vote_average: float | None = None
    vote_count: int | None = None
    popularity: float | None = None
    adult: bool | None = None
    imdb_id: str | None = None
    tmdb_fetch_status: str | None = None


@dataclass(frozen=True)
class MetadataCompletenessStats:
    total_canonical_items: int
    with_tmdb_metadata_count: int
    missing_tmdb_metadata_count: int
    missing_overview_count: int
    missing_genres_count: int
    missing_language_count: int
    external_metadata_file_present: bool = False
    external_total_records: int = 0
    external_ok_records: int = 0
    external_not_found_records: int = 0
    external_error_records: int = 0
    external_duplicate_records: int = 0
    external_invalid_records: int = 0
    canonical_not_found_count: int = 0
    canonical_error_count: int = 0
    canonical_unfetched_count: int = 0
    with_release_date_count: int = 0
    missing_release_date_count: int = 0
    with_rating_count: int = 0
    missing_rating_count: int = 0
    enriched_missing_release_date_count: int = 0
    enriched_missing_rating_count: int = 0


@dataclass(frozen=True)
class PreparedMetadataResult:
    records_by_canonical_id: dict[str, CanonicalMediaMetadata]
    completeness: MetadataCompletenessStats


def _first_present(row: dict[str, Any], keys: tuple[str, ...]) -> tuple[bool, Any]:
    for key in keys:
        if key in row and row[key] is not None:
            return True, row[key]
    return False, None


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_optional_str(
    row: dict[str, Any],
    keys: tuple[str, ...],
    field_label: str,
    index: int,
) -> str | None:
    present, value = _first_present(row, keys)
    if not present:
        return None
    if not isinstance(value, str):
        raise ExternalMetadataValidationError(
            f"Record #{index}: field '{field_label}' must be a string or null."
        )
    stripped = value.strip()
    return stripped if stripped else None


def _parse_required_or_empty_str(
    row: dict[str, Any],
    keys: tuple[str, ...],
    field_label: str,
    index: int,
) -> str:
    value = _parse_optional_str(row, keys, field_label, index)
    return value if value is not None else ""


def _parse_genre_ids(row: dict[str, Any], index: int) -> tuple[int, ...]:
    present, raw_genres = _first_present(row, ("genreIds", "genre_ids"))
    if not present:
        return ()
    if not isinstance(raw_genres, (list, tuple)):
        raise ExternalMetadataValidationError(
            f"Record #{index}: field 'genreIds' must be an array of positive integers."
        )
    unique_ids: dict[int, None] = {}
    for gid in raw_genres:
        if not _is_strict_int(gid) or gid <= 0:
            raise ExternalMetadataValidationError(
                f"Record #{index}: invalid genre ID {gid!r}; expected positive integer."
            )
        unique_ids[gid] = None
    return tuple(unique_ids.keys())


def _parse_release_date_and_year(
    row: dict[str, Any],
    index: int,
) -> tuple[str | None, int | None]:
    release_date = _parse_optional_str(
        row, ("releaseDate", "release_date"), "releaseDate", index
    )
    if release_date is not None:
        if not _RELEASE_DATE_RE.match(release_date):
            raise ExternalMetadataValidationError(
                f"Record #{index}: invalid releaseDate {release_date!r}; expected YYYY-MM-DD."
            )
        try:
            parsed_date = date.fromisoformat(release_date)
        except ValueError as exc:
            raise ExternalMetadataValidationError(
                f"Record #{index}: invalid calendar releaseDate {release_date!r}."
            ) from exc
        if not (_MIN_YEAR <= parsed_date.year <= _MAX_YEAR):
            raise ExternalMetadataValidationError(
                f"Record #{index}: releaseDate year {parsed_date.year} out of [{_MIN_YEAR}, {_MAX_YEAR}]."
            )

    present_year, raw_year = _first_present(row, ("releaseYear", "release_year"))
    release_year: int | None = None
    if present_year:
        if not _is_strict_int(raw_year) or not (_MIN_YEAR <= raw_year <= _MAX_YEAR):
            raise ExternalMetadataValidationError(
                f"Record #{index}: invalid releaseYear {raw_year!r}; expected integer in [{_MIN_YEAR}, {_MAX_YEAR}]."
            )
        release_year = raw_year

    if release_date is not None:
        date_year = int(release_date[:4])
        if release_year is not None and release_year != date_year:
            raise ExternalMetadataValidationError(
                f"Record #{index}: releaseYear ({release_year}) contradicts releaseDate ({release_date})."
            )
        if release_year is None:
            release_year = date_year

    return release_date, release_year


def _parse_external_tmdb_row(row: Any, index: int) -> ExternalTmdbMetadata:
    if not isinstance(row, dict):
        raise ExternalMetadataValidationError(
            f"Record #{index}: expected JSON object, got {type(row).__name__}."
        )

    present_id, tmdb_id = _first_present(row, ("tmdbId", "tmdb_id", "id"))
    if not present_id or not _is_strict_int(tmdb_id) or tmdb_id <= 0:
        raise ExternalMetadataValidationError(
            f"Record #{index}: missing or invalid positive integer 'tmdbId'."
        )

    present_media, raw_media_type = _first_present(row, ("mediaType", "media_type"))
    if not present_media:
        media_type = "movie"
    elif isinstance(raw_media_type, str) and raw_media_type.strip() in VALID_MEDIA_TYPES:
        media_type = raw_media_type.strip()
    else:
        raise ExternalMetadataValidationError(
            f"Record #{index}: invalid mediaType {raw_media_type!r}; expected 'movie' or 'tv'."
        )

    status_raw = _parse_optional_str(
        row, ("status", "fetchStatus", "fetch_status"), "status", index
    )
    status = "ok" if status_raw is None else status_raw
    if status not in VALID_FETCH_STATUSES:
        raise ExternalMetadataValidationError(
            f"Record #{index}: invalid status {status!r}; expected one of {VALID_FETCH_STATUSES}."
        )

    present_http, raw_http_status = _first_present(row, ("httpStatus", "http_status"))
    http_status: int | None = None
    if present_http:
        if not _is_strict_int(raw_http_status) or not (100 <= raw_http_status <= 599):
            raise ExternalMetadataValidationError(
                f"Record #{index}: invalid httpStatus {raw_http_status!r}; expected integer in [100, 599]."
            )
        http_status = raw_http_status

    fetched_at_utc = _parse_optional_str(
        row, ("fetchedAtUtc", "fetched_at_utc"), "fetchedAtUtc", index
    )
    if fetched_at_utc is not None:
        try:
            parsed_dt = datetime.fromisoformat(fetched_at_utc.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ExternalMetadataValidationError(
                f"Record #{index}: invalid ISO-8601 fetchedAtUtc {fetched_at_utc!r}."
            ) from exc
        if parsed_dt.tzinfo is None:
            raise ExternalMetadataValidationError(
                f"Record #{index}: fetchedAtUtc must include timezone offset or 'Z'."
            )

    source = _parse_optional_str(
        row, ("source", "sourceIdentifier", "source_identifier"), "source", index
    )
    if source is not None and len(source) > 64:
        raise ExternalMetadataValidationError(
            f"Record #{index}: source identifier exceeds 64 characters."
        )

    title = _parse_required_or_empty_str(row, ("title", "name"), "title", index)
    original_title = _parse_optional_str(
        row, ("originalTitle", "original_title"), "originalTitle", index
    )
    overview = _parse_required_or_empty_str(row, ("overview",), "overview", index)
    genre_ids = _parse_genre_ids(row, index)

    raw_lang = _parse_required_or_empty_str(
        row, ("originalLanguage", "original_language"), "originalLanguage", index
    )
    original_language = raw_lang.lower()
    if original_language and not _LANGUAGE_TAG_RE.match(original_language):
        raise ExternalMetadataValidationError(
            f"Record #{index}: invalid originalLanguage {raw_lang!r}."
        )

    release_date, release_year = _parse_release_date_and_year(row, index)

    present_vote_avg, raw_vote_avg = _first_present(row, ("voteAverage", "vote_average"))
    vote_average: float | None = None
    if present_vote_avg:
        if (
            not _is_strict_number(raw_vote_avg)
            or not math.isfinite(float(raw_vote_avg))
            or not (0.0 <= float(raw_vote_avg) <= 10.0)
        ):
            raise ExternalMetadataValidationError(
                f"Record #{index}: invalid voteAverage {raw_vote_avg!r}; expected finite number in [0, 10]."
            )
        vote_average = float(raw_vote_avg)

    present_vote_count, raw_vote_count = _first_present(row, ("voteCount", "vote_count"))
    vote_count: int | None = None
    if present_vote_count:
        if not _is_strict_int(raw_vote_count) or raw_vote_count < 0:
            raise ExternalMetadataValidationError(
                f"Record #{index}: invalid voteCount {raw_vote_count!r}; expected non-negative integer."
            )
        vote_count = raw_vote_count

    present_pop, raw_pop = _first_present(row, ("popularity",))
    popularity: float | None = None
    if present_pop:
        if (
            not _is_strict_number(raw_pop)
            or not math.isfinite(float(raw_pop))
            or float(raw_pop) < 0.0
        ):
            raise ExternalMetadataValidationError(
                f"Record #{index}: invalid popularity {raw_pop!r}; expected finite number >= 0."
            )
        popularity = float(raw_pop)

    present_adult, raw_adult = _first_present(row, ("adult",))
    adult: bool | None = None
    if present_adult:
        if not isinstance(raw_adult, bool):
            raise ExternalMetadataValidationError(
                f"Record #{index}: field 'adult' must be a boolean or null."
            )
        adult = raw_adult

    imdb_id = _parse_optional_str(row, ("imdbId", "imdb_id"), "imdbId", index)
    if imdb_id is not None and not _IMDB_ID_RE.match(imdb_id):
        raise ExternalMetadataValidationError(
            f"Record #{index}: invalid imdbId {imdb_id!r}."
        )

    return ExternalTmdbMetadata(
        tmdb_id=tmdb_id,
        media_type=media_type,
        title=title,
        overview=overview,
        genre_ids=genre_ids,
        original_language=original_language,
        original_title=original_title,
        release_date=release_date,
        release_year=release_year,
        vote_average=vote_average,
        vote_count=vote_count,
        popularity=popularity,
        adult=adult,
        imdb_id=imdb_id,
        status=status,
        http_status=http_status,
        fetched_at_utc=fetched_at_utc,
        source=source,
    )


def validate_external_tmdb_row(row: Any, index: int = 1) -> ExternalTmdbMetadata:
    """Public validator converting a decoded JSON mapping into `ExternalTmdbMetadata`."""
    return _parse_external_tmdb_row(row, index)


def external_metadata_to_json_dict(record: ExternalTmdbMetadata) -> dict[str, Any]:
    """Serializes an `ExternalTmdbMetadata` record into deterministic JSONL-safe camelCase JSON."""
    payload: dict[str, Any] = {
        "tmdbId": record.tmdb_id,
        "mediaType": record.media_type,
        "status": record.status,
        "title": record.title,
        "overview": record.overview,
        "genreIds": list(record.genre_ids),
        "originalLanguage": record.original_language,
    }
    if record.original_title is not None:
        payload["originalTitle"] = record.original_title
    if record.release_date is not None:
        payload["releaseDate"] = record.release_date
    if record.release_year is not None:
        payload["releaseYear"] = record.release_year
    if record.vote_average is not None:
        payload["voteAverage"] = record.vote_average
    if record.vote_count is not None:
        payload["voteCount"] = record.vote_count
    if record.popularity is not None:
        payload["popularity"] = record.popularity
    if record.adult is not None:
        payload["adult"] = record.adult
    if record.imdb_id is not None:
        payload["imdbId"] = record.imdb_id
    if record.http_status is not None:
        payload["httpStatus"] = record.http_status
    if record.fetched_at_utc is not None:
        payload["fetchedAtUtc"] = record.fetched_at_utc
    if record.source is not None:
        payload["source"] = record.source
    return payload


def load_external_tmdb_metadata_with_stats(
    metadata_path: Path | None,
    *,
    on_duplicate: Literal["error", "keep_first"] = "error",
    strict: bool = True,
) -> ExternalMetadataLoadResult:
    """
    Loads externally supplied TMDB metadata (JSON array or JSONL) without
    making network requests or inventing missing fields.

    Duplicate `(media_type, tmdb_id)` policy:
    - `"error"` (default): raises `DuplicateExternalMetadataError` so duplicate
      records never silently overwrite one another.
    - `"keep_first"`: retains the first valid record deterministically and records
      duplicates in `ExternalMetadataLoadStats`.
    """
    if on_duplicate not in VALID_DUPLICATE_POLICIES:
        raise ValueError(
            f"Invalid on_duplicate policy {on_duplicate!r}; expected one of {VALID_DUPLICATE_POLICIES}."
        )

    if metadata_path is None or not metadata_path.is_file():
        return ExternalMetadataLoadResult(
            records_by_canonical_id={},
            stats=ExternalMetadataLoadStats(
                metadata_file_present=False,
                total_records=0,
                ok_records=0,
                not_found_records=0,
                error_records=0,
                duplicate_records=0,
                invalid_records=0,
            ),
        )

    raw_text = metadata_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return ExternalMetadataLoadResult(
            records_by_canonical_id={},
            stats=ExternalMetadataLoadStats(
                metadata_file_present=True,
                total_records=0,
                ok_records=0,
                not_found_records=0,
                error_records=0,
                duplicate_records=0,
                invalid_records=0,
            ),
        )

    raw_items: list[tuple[int, Any]] = []
    if raw_text.startswith("["):
        try:
            loaded = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ExternalMetadataValidationError(
                f"Invalid JSON in external metadata file {metadata_path}: {exc}"
            ) from exc
        if not isinstance(loaded, list):
            raise ExternalMetadataValidationError(
                f"Expected JSON array in {metadata_path}, got {type(loaded).__name__}."
            )
        raw_items = [(idx + 1, item) for idx, item in enumerate(loaded)]
    else:
        for line_no, line in enumerate(raw_text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                decoded = json.loads(stripped)
            except json.JSONDecodeError as exc:
                if strict:
                    raise ExternalMetadataValidationError(
                        f"Line #{line_no}: invalid JSON ({exc})."
                    ) from exc
                raw_items.append((line_no, None))
                continue
            raw_items.append((line_no, decoded))

    parsed: dict[str, ExternalTmdbMetadata] = {}
    ok_records = 0
    not_found_records = 0
    error_records = 0
    duplicate_records = 0
    invalid_records = 0
    duplicate_keys_seen: set[str] = set()

    for idx, raw_item in raw_items:
        try:
            record = _parse_external_tmdb_row(raw_item, idx)
        except ExternalMetadataValidationError:
            if strict:
                raise
            invalid_records += 1
            continue

        canonical_id = f"{record.media_type}:{record.tmdb_id}"
        if canonical_id in parsed:
            duplicate_records += 1
            duplicate_keys_seen.add(canonical_id)
            if on_duplicate == "error":
                raise DuplicateExternalMetadataError(
                    f"Duplicate external TMDB metadata record for ({record.media_type!r}, {record.tmdb_id}) at record #{idx}."
                )
            continue

        parsed[canonical_id] = record
        if record.status == "ok":
            ok_records += 1
        elif record.status == "not_found":
            not_found_records += 1
        elif record.status == "error":
            error_records += 1

    return ExternalMetadataLoadResult(
        records_by_canonical_id=parsed,
        stats=ExternalMetadataLoadStats(
            metadata_file_present=True,
            total_records=len(raw_items),
            ok_records=ok_records,
            not_found_records=not_found_records,
            error_records=error_records,
            duplicate_records=duplicate_records,
            invalid_records=invalid_records,
            duplicate_keys=tuple(sorted(duplicate_keys_seen)),
        ),
    )


def load_external_tmdb_metadata(
    metadata_path: Path | None,
    *,
    on_duplicate: Literal["error", "keep_first"] = "error",
    strict: bool = True,
) -> dict[str, ExternalTmdbMetadata]:
    """
    Loads externally supplied TMDB metadata (JSON array or JSONL) without
    making network requests or inventing missing fields.
    """
    return load_external_tmdb_metadata_with_stats(
        metadata_path,
        on_duplicate=on_duplicate,
        strict=strict,
    ).records_by_canonical_id


def prepare_canonical_metadata(
    crosswalk: CrosswalkSummary,
    movielens_movies: dict[int, MovieRecord],
    movielens_tags: TagSummary,
    external_tmdb: dict[str, ExternalTmdbMetadata],
    external_load_stats: ExternalMetadataLoadStats | None = None,
) -> PreparedMetadataResult:
    """
    Combines canonical mapped TMDB identities with MovieLens titles/tags and
    externally supplied TMDB metadata:
    - Keeps MovieLens tags distinct from TMDB genres and overviews.
    - Treats external records with `status != "ok"` (`not_found` / `error`) strictly
      as unavailable metadata rather than valid enriched records.
    - Never fabricates missing overviews, languages, release dates, ratings, or TMDB genre IDs.
    """
    records: dict[str, CanonicalMediaMetadata] = {}
    with_tmdb = 0
    missing_tmdb = 0
    missing_overview = 0
    missing_genres = 0
    missing_language = 0
    canonical_not_found = 0
    canonical_error = 0
    canonical_unfetched = 0
    with_release_date = 0
    missing_release_date = 0
    with_rating = 0
    missing_rating = 0
    enriched_missing_release_date = 0
    enriched_missing_rating = 0

    for tmdb_id, source_mids in sorted(crosswalk.tmdb_id_to_source_movie_ids.items()):
        canonical_id = f"movie:{tmdb_id}"
        tmdb_meta = external_tmdb.get(canonical_id)

        ml_titles: list[str] = []
        ml_genres_raw: set[str] = set()
        ml_tags: set[str] = set()

        for mid in source_mids:
            rec = movielens_movies.get(mid)
            if rec is not None:
                ml_titles.append(rec.title)
                if rec.genres_raw and rec.genres_raw != "(no genres listed)":
                    for g in rec.genres_raw.split("|"):
                        if g.strip():
                            ml_genres_raw.add(g.strip())
            for tag in movielens_tags.tags_by_movie_id.get(mid, ()):
                ml_tags.add(tag)

        if tmdb_meta is not None and tmdb_meta.status == "ok":
            with_tmdb += 1
            title = tmdb_meta.title or (ml_titles[0] if ml_titles else "")
            overview = tmdb_meta.overview
            genre_ids = tmdb_meta.genre_ids
            original_language = tmdb_meta.original_language
            has_tmdb = True
            original_title = tmdb_meta.original_title
            release_date = tmdb_meta.release_date
            release_year = tmdb_meta.release_year
            vote_average = tmdb_meta.vote_average
            vote_count = tmdb_meta.vote_count
            popularity = tmdb_meta.popularity
            adult = tmdb_meta.adult
            imdb_id = tmdb_meta.imdb_id
            tmdb_fetch_status: str | None = "ok"

            if release_date is not None:
                with_release_date += 1
            else:
                enriched_missing_release_date += 1

            if vote_average is not None and vote_count is not None:
                with_rating += 1
            else:
                enriched_missing_rating += 1
        else:
            missing_tmdb += 1
            if tmdb_meta is None:
                canonical_unfetched += 1
                tmdb_fetch_status = None
            elif tmdb_meta.status == "not_found":
                canonical_not_found += 1
                tmdb_fetch_status = "not_found"
            elif tmdb_meta.status == "error":
                canonical_error += 1
                tmdb_fetch_status = "error"
            else:
                canonical_unfetched += 1
                tmdb_fetch_status = tmdb_meta.status

            title = ml_titles[0] if ml_titles else ""
            overview = ""
            genre_ids = ()
            original_language = ""
            has_tmdb = False
            original_title = None
            release_date = None
            release_year = None
            vote_average = None
            vote_count = None
            popularity = None
            adult = None
            imdb_id = None

        if not overview:
            missing_overview += 1
        if not genre_ids:
            missing_genres += 1
        if not original_language:
            missing_language += 1
        if release_date is None:
            missing_release_date += 1
        if vote_average is None or vote_count is None:
            missing_rating += 1

        records[canonical_id] = CanonicalMediaMetadata(
            canonical_id=canonical_id,
            tmdb_id=tmdb_id,
            media_type="movie",
            title=title,
            overview=overview,
            genre_ids=genre_ids,
            original_language=original_language,
            movielens_source_movie_ids=source_mids,
            movielens_tags=tuple(sorted(ml_tags)),
            movielens_genres_raw=tuple(sorted(ml_genres_raw)),
            has_tmdb_metadata=has_tmdb,
            original_title=original_title,
            release_date=release_date,
            release_year=release_year,
            vote_average=vote_average,
            vote_count=vote_count,
            popularity=popularity,
            adult=adult,
            imdb_id=imdb_id,
            tmdb_fetch_status=tmdb_fetch_status,
        )

    if external_load_stats is not None:
        ext_file_present = external_load_stats.metadata_file_present
        ext_total = external_load_stats.total_records
        ext_ok = external_load_stats.ok_records
        ext_not_found = external_load_stats.not_found_records
        ext_error = external_load_stats.error_records
        ext_dup = external_load_stats.duplicate_records
        ext_inv = external_load_stats.invalid_records
    else:
        ext_file_present = len(external_tmdb) > 0
        ext_total = len(external_tmdb)
        ext_ok = sum(1 for m in external_tmdb.values() if m.status == "ok")
        ext_not_found = sum(1 for m in external_tmdb.values() if m.status == "not_found")
        ext_error = sum(1 for m in external_tmdb.values() if m.status == "error")
        ext_dup = 0
        ext_inv = 0

    total = len(records)
    return PreparedMetadataResult(
        records_by_canonical_id=records,
        completeness=MetadataCompletenessStats(
            total_canonical_items=total,
            with_tmdb_metadata_count=with_tmdb,
            missing_tmdb_metadata_count=missing_tmdb,
            missing_overview_count=missing_overview,
            missing_genres_count=missing_genres,
            missing_language_count=missing_language,
            external_metadata_file_present=ext_file_present,
            external_total_records=ext_total,
            external_ok_records=ext_ok,
            external_not_found_records=ext_not_found,
            external_error_records=ext_error,
            external_duplicate_records=ext_dup,
            external_invalid_records=ext_inv,
            canonical_not_found_count=canonical_not_found,
            canonical_error_count=canonical_error,
            canonical_unfetched_count=canonical_unfetched,
            with_release_date_count=with_release_date,
            missing_release_date_count=missing_release_date,
            with_rating_count=with_rating,
            missing_rating_count=missing_rating,
            enriched_missing_release_date_count=enriched_missing_release_date,
            enriched_missing_rating_count=enriched_missing_rating,
        ),
    )
