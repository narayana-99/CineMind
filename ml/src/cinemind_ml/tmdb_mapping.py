from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class CrosswalkRowAudit:
    source_movie_id_raw: str
    source_imdb_id_raw: str
    source_tmdb_id_raw: str
    status: str  # "mapped" | "missing_tmdb" | "invalid_movie_id" | "invalid_tmdb_id" | "duplicate_movie_id" | "unverified_tmdb_metadata"
    canonical_id: str | None


@dataclass(frozen=True)
class CrosswalkSummary:
    movie_id_to_tmdb_id: dict[int, int]
    movie_id_to_canonical: dict[int, str]
    tmdb_id_to_source_movie_ids: dict[int, tuple[int, ...]]
    collision_groups: dict[str, tuple[int, ...]]
    audit_rows: tuple[CrosswalkRowAudit, ...]
    total_links_rows: int
    mapped_movie_count: int
    unmapped_missing_tmdb_count: int
    invalid_movie_id_count: int
    invalid_tmdb_id_count: int
    duplicate_movie_id_count: int
    unverified_tmdb_metadata_count: int
    collision_tmdb_count: int

    @property
    def mapping_coverage(self) -> float:
        if self.total_links_rows == 0:
            return 0.0
        return self.mapped_movie_count / self.total_links_rows


def _parse_positive_int(raw: str) -> int | None:
    stripped = raw.strip()
    if not stripped:
        return None
    # Handle pandas-style trailing .0 if exported from float CSVs, e.g. "27205.0"
    if stripped.endswith(".0"):
        stripped = stripped[:-2]
    if not stripped.isdigit():
        return None
    value = int(stripped)
    return value if value > 0 else None


def build_movielens_tmdb_crosswalk(
    links_path: Path,
    verified_tmdb_movie_ids: set[int] | None = None,
) -> CrosswalkSummary:
    """
    Validates MovieLens `links.csv` into canonical `movie:{tmdbId}` identities.
    - Preserves every original row in `audit_rows`.
    - Never invents TV mappings from MovieLens movie IDs.
    - Excludes unmapped/invalid items from collaborative eligibility.
    """
    df = pd.read_csv(
        links_path,
        dtype={"movieId": "string", "imdbId": "string", "tmdbId": "string"},
        keep_default_na=False,
    )

    movie_id_to_tmdb: dict[int, int] = {}
    movie_id_to_canonical: dict[int, str] = {}
    tmdb_sources: dict[int, list[int]] = {}
    audit_rows: list[CrosswalkRowAudit] = []

    seen_movie_ids: set[int] = set()
    missing_tmdb = 0
    invalid_movie_id = 0
    invalid_tmdb_id = 0
    duplicate_movie_id = 0
    unverified_tmdb = 0

    for row in df.itertuples(index=False):
        raw_mid = str(row.movieId)
        raw_imdb = str(row.imdbId)
        raw_tmdb = str(row.tmdbId)

        movie_id = _parse_positive_int(raw_mid)
        if movie_id is None:
            invalid_movie_id += 1
            audit_rows.append(
                CrosswalkRowAudit(
                    source_movie_id_raw=raw_mid,
                    source_imdb_id_raw=raw_imdb,
                    source_tmdb_id_raw=raw_tmdb,
                    status="invalid_movie_id",
                    canonical_id=None,
                )
            )
            continue

        if movie_id in seen_movie_ids:
            duplicate_movie_id += 1
            audit_rows.append(
                CrosswalkRowAudit(
                    source_movie_id_raw=raw_mid,
                    source_imdb_id_raw=raw_imdb,
                    source_tmdb_id_raw=raw_tmdb,
                    status="duplicate_movie_id",
                    canonical_id=None,
                )
            )
            continue
        seen_movie_ids.add(movie_id)

        if not raw_tmdb.strip():
            missing_tmdb += 1
            audit_rows.append(
                CrosswalkRowAudit(
                    source_movie_id_raw=raw_mid,
                    source_imdb_id_raw=raw_imdb,
                    source_tmdb_id_raw=raw_tmdb,
                    status="missing_tmdb",
                    canonical_id=None,
                )
            )
            continue

        tmdb_id = _parse_positive_int(raw_tmdb)
        if tmdb_id is None:
            invalid_tmdb_id += 1
            audit_rows.append(
                CrosswalkRowAudit(
                    source_movie_id_raw=raw_mid,
                    source_imdb_id_raw=raw_imdb,
                    source_tmdb_id_raw=raw_tmdb,
                    status="invalid_tmdb_id",
                    canonical_id=None,
                )
            )
            continue

        if verified_tmdb_movie_ids is not None and tmdb_id not in verified_tmdb_movie_ids:
            unverified_tmdb += 1
            audit_rows.append(
                CrosswalkRowAudit(
                    source_movie_id_raw=raw_mid,
                    source_imdb_id_raw=raw_imdb,
                    source_tmdb_id_raw=raw_tmdb,
                    status="unverified_tmdb_metadata",
                    canonical_id=None,
                )
            )
            continue

        canonical_id = f"movie:{tmdb_id}"
        movie_id_to_tmdb[movie_id] = tmdb_id
        movie_id_to_canonical[movie_id] = canonical_id
        tmdb_sources.setdefault(tmdb_id, []).append(movie_id)

        audit_rows.append(
            CrosswalkRowAudit(
                source_movie_id_raw=raw_mid,
                source_imdb_id_raw=raw_imdb,
                source_tmdb_id_raw=raw_tmdb,
                status="mapped",
                canonical_id=canonical_id,
            )
        )

    sorted_sources = {
        tmdb_id: tuple(sorted(mids))
        for tmdb_id, mids in sorted(tmdb_sources.items())
    }
    collision_groups = {
        f"movie:{tmdb_id}": mids
        for tmdb_id, mids in sorted_sources.items()
        if len(mids) > 1
    }

    return CrosswalkSummary(
        movie_id_to_tmdb_id=movie_id_to_tmdb,
        movie_id_to_canonical=movie_id_to_canonical,
        tmdb_id_to_source_movie_ids=sorted_sources,
        collision_groups=collision_groups,
        audit_rows=tuple(audit_rows),
        total_links_rows=len(df),
        mapped_movie_count=len(movie_id_to_tmdb),
        unmapped_missing_tmdb_count=missing_tmdb,
        invalid_movie_id_count=invalid_movie_id,
        invalid_tmdb_id_count=invalid_tmdb_id,
        duplicate_movie_id_count=duplicate_movie_id,
        unverified_tmdb_metadata_count=unverified_tmdb,
        collision_tmdb_count=len(collision_groups),
    )
