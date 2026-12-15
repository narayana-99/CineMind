from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

EXPECTED_FILES: dict[str, tuple[str, ...]] = {
    "ratings.csv": ("userId", "movieId", "rating", "timestamp"),
    "movies.csv": ("movieId", "title", "genres"),
    "tags.csv": ("userId", "movieId", "tag", "timestamp"),
    "links.csv": ("movieId", "imdbId", "tmdbId"),
}


@dataclass(frozen=True)
class FileManifestEntry:
    file_name: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class DatasetValidationResult:
    valid: bool
    missing_files: tuple[str, ...]
    schema_errors: tuple[str, ...]
    manifests: dict[str, FileManifestEntry]


@dataclass(frozen=True)
class RatingsChunkStats:
    total_rows: int
    valid_rows: int
    skipped_malformed_rows: int


@dataclass(frozen=True)
class MovieRecord:
    movie_id: int
    title: str
    genres_raw: str


@dataclass(frozen=True)
class TagSummary:
    total_rows: int
    valid_rows: int
    skipped_malformed_rows: int
    tags_by_movie_id: dict[int, tuple[str, ...]]


def compute_file_sha256(file_path: Path, buffer_size: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(buffer_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_movielens_directory(raw_dir: Path) -> DatasetValidationResult:
    if not raw_dir.exists() or not raw_dir.is_dir():
        return DatasetValidationResult(
            valid=False,
            missing_files=tuple(sorted(EXPECTED_FILES.keys())),
            schema_errors=(f"Dataset directory does not exist: {raw_dir}",),
            manifests={},
        )

    missing: list[str] = []
    schema_errors: list[str] = []
    manifests: dict[str, FileManifestEntry] = {}

    for file_name, expected_cols in EXPECTED_FILES.items():
        file_path = raw_dir / file_name
        if not file_path.is_file():
            missing.append(file_name)
            continue

        try:
            header_df = pd.read_csv(file_path, nrows=0)
            actual_cols = tuple(str(c).strip() for c in header_df.columns)
            if actual_cols != expected_cols:
                schema_errors.append(
                    f"{file_name}: expected columns {expected_cols}, found {actual_cols}"
                )
        except Exception as exc:  # pragma: no cover - defensive CSV read guard
            schema_errors.append(f"{file_name}: failed to read header ({exc})")
            continue

        manifests[file_name] = FileManifestEntry(
            file_name=file_name,
            size_bytes=file_path.stat().st_size,
            sha256=compute_file_sha256(file_path),
        )

    return DatasetValidationResult(
        valid=len(missing) == 0 and len(schema_errors) == 0,
        missing_files=tuple(missing),
        schema_errors=tuple(schema_errors),
        manifests=manifests,
    )


def ingest_movies_csv(
    movies_path: Path,
) -> tuple[dict[int, MovieRecord], int, int]:
    """Reads movies.csv validating positive integer movieIds and non-empty titles."""
    records: dict[int, MovieRecord] = {}
    total_rows = 0
    skipped_rows = 0

    df = pd.read_csv(
        movies_path,
        dtype={"movieId": "string", "title": "string", "genres": "string"},
        keep_default_na=False,
    )

    for row in df.itertuples(index=False):
        total_rows += 1
        movie_id_num = pd.to_numeric(row.movieId, errors="coerce")
        if pd.isna(movie_id_num) or int(movie_id_num) <= 0 or float(movie_id_num) != int(movie_id_num):
            skipped_rows += 1
            continue

        title = str(row.title).strip()
        if not title:
            skipped_rows += 1
            continue

        movie_id = int(movie_id_num)
        records[movie_id] = MovieRecord(
            movie_id=movie_id,
            title=title,
            genres_raw=str(row.genres).strip(),
        )

    return records, total_rows, skipped_rows


def ingest_tags_csv(tags_path: Path, chunk_size: int = 250_000) -> TagSummary:
    """Chunk-streams tags.csv keeping MovieLens user tags cleanly grouped per movieId."""
    total_rows = 0
    valid_rows = 0
    skipped_rows = 0
    tag_sets: dict[int, set[str]] = {}

    reader = pd.read_csv(
        tags_path,
        chunksize=chunk_size,
        dtype={
            "userId": "string",
            "movieId": "string",
            "tag": "string",
            "timestamp": "string",
        },
        keep_default_na=False,
    )

    for chunk in reader:
        total_rows += len(chunk)
        uid = pd.to_numeric(chunk["userId"], errors="coerce")
        mid = pd.to_numeric(chunk["movieId"], errors="coerce")
        ts = pd.to_numeric(chunk["timestamp"], errors="coerce")
        tags = chunk["tag"].astype("string").str.strip()

        valid_mask = (
            uid.notna()
            & mid.notna()
            & ts.notna()
            & (uid > 0)
            & (mid > 0)
            & (ts >= 0)
            & (uid == uid.astype("float64").apply(np.floor))
            & (mid == mid.astype("float64").apply(np.floor))
            & (ts == ts.astype("float64").apply(np.floor))
            & (tags.str.len() > 0)
        )

        valid_count = int(valid_mask.sum())
        valid_rows += valid_count
        skipped_rows += len(chunk) - valid_count

        if valid_count == 0:
            continue

        valid_mid = mid[valid_mask].astype("int32").to_numpy()
        valid_tags = tags[valid_mask].tolist()

        for movie_id_np, tag_val in zip(valid_mid, valid_tags, strict=True):
            movie_id = int(movie_id_np)
            bucket = tag_sets.get(movie_id)
            if bucket is None:
                bucket = set()
                tag_sets[movie_id] = bucket
            bucket.add(str(tag_val))

    sorted_tags = {
        movie_id: tuple(sorted(values))
        for movie_id, values in sorted(tag_sets.items())
    }

    return TagSummary(
        total_rows=total_rows,
        valid_rows=valid_rows,
        skipped_malformed_rows=skipped_rows,
        tags_by_movie_id=sorted_tags,
    )


def iter_validated_ratings_chunks(
    ratings_path: Path,
    chunk_size: int = 250_000,
) -> Iterator[tuple[pd.DataFrame, RatingsChunkStats]]:
    """
    Yields memory-efficient validated chunks (`int32` userId/movieId,
    `float32` rating, `int64` timestamp) along with per-chunk validation stats.
    Preserves original MovieLens user IDs without touching CineMind UUIDs.
    """
    reader = pd.read_csv(
        ratings_path,
        chunksize=chunk_size,
        dtype={
            "userId": "string",
            "movieId": "string",
            "rating": "string",
            "timestamp": "string",
        },
        keep_default_na=False,
    )

    for chunk in reader:
        chunk_total = len(chunk)
        uid = pd.to_numeric(chunk["userId"], errors="coerce")
        mid = pd.to_numeric(chunk["movieId"], errors="coerce")
        rating = pd.to_numeric(chunk["rating"], errors="coerce")
        ts = pd.to_numeric(chunk["timestamp"], errors="coerce")

        valid_mask = (
            uid.notna()
            & mid.notna()
            & rating.notna()
            & ts.notna()
            & np.isfinite(rating)
            & (uid > 0)
            & (mid > 0)
            & (rating >= 0.5)
            & (rating <= 5.0)
            & (ts >= 0)
            & (uid == np.floor(uid))
            & (mid == np.floor(mid))
            & (ts == np.floor(ts))
        )

        valid_count = int(valid_mask.sum())
        skipped = chunk_total - valid_count

        if valid_count > 0:
            clean_df = pd.DataFrame(
                {
                    "user_id": uid[valid_mask].astype(np.int32).to_numpy(),
                    "movie_id": mid[valid_mask].astype(np.int32).to_numpy(),
                    "rating": rating[valid_mask].astype(np.float32).to_numpy(),
                    "timestamp": ts[valid_mask].astype(np.int64).to_numpy(),
                }
            )
        else:
            clean_df = pd.DataFrame(
                {
                    "user_id": np.empty(0, dtype=np.int32),
                    "movie_id": np.empty(0, dtype=np.int32),
                    "rating": np.empty(0, dtype=np.float32),
                    "timestamp": np.empty(0, dtype=np.int64),
                }
            )

        yield clean_df, RatingsChunkStats(
            total_rows=chunk_total,
            valid_rows=valid_count,
            skipped_malformed_rows=skipped,
        )
