from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from cinemind_ml.config import CollisionConfig


@dataclass(frozen=True)
class RawSourceInteraction:
    source_movie_id: int
    rating: float
    timestamp: int


@dataclass(frozen=True)
class CollisionAuditRecord:
    ml_user_id: int
    tmdb_id: int
    canonical_id: str
    anchor_timestamp: int
    causal_rating: float
    is_bpr_positive: bool
    conflict_category: str  # "none" | "same_timestamp_non_straddling" | "same_timestamp_threshold_straddling" | "later_rerating_ignored"
    source_records: tuple[RawSourceInteraction, ...]


@dataclass(frozen=True)
class CanonicalInteraction:
    ml_user_id: int
    tmdb_id: int
    canonical_id: str
    causal_rating: float
    anchor_timestamp: int
    is_bpr_positive: bool


@dataclass(frozen=True)
class CanonicalInteractionColumns:
    """
    Memory-efficient columnar storage for resolved canonical `(user, movie:{tmdbId})`
    interactions (~21 bytes/row instead of pure-Python dataclass/dict objects).
    Arrays are sorted deterministically by `(user_id ASC, tmdb_id ASC)`.
    """

    user_id: np.ndarray  # int32
    tmdb_id: np.ndarray  # int32
    causal_rating: np.ndarray  # float32
    anchor_timestamp: np.ndarray  # int64
    is_bpr_positive: np.ndarray  # bool_

    def __len__(self) -> int:
        return int(len(self.user_id))

    def to_interactions_tuple(self) -> tuple[CanonicalInteraction, ...]:
        return tuple(
            CanonicalInteraction(
                ml_user_id=int(uid),
                tmdb_id=int(tid),
                canonical_id=f"movie:{int(tid)}",
                causal_rating=float(rating),
                anchor_timestamp=int(ts),
                is_bpr_positive=bool(pos),
            )
            for uid, tid, rating, ts, pos in zip(
                self.user_id.tolist(),
                self.tmdb_id.tolist(),
                self.causal_rating.tolist(),
                self.anchor_timestamp.tolist(),
                self.is_bpr_positive.tolist(),
                strict=True,
            )
        )


@dataclass(frozen=True)
class ColumnarCollisionResolutionResult:
    columns: CanonicalInteractionColumns
    collision_audits: tuple[CollisionAuditRecord, ...]
    raw_mapped_interactions_count: int
    unmapped_interactions_dropped: int
    collision_group_count: int
    same_timestamp_conflict_count: int
    threshold_straddling_excluded_count: int
    later_rerating_ignored_count: int
    bpr_positive_count: int
    bpr_excluded_negative_or_conflict_count: int


@dataclass(frozen=True)
class CollisionResolutionResult:
    canonical_interactions: tuple[CanonicalInteraction, ...]
    collision_audits: tuple[CollisionAuditRecord, ...]
    raw_mapped_interactions_count: int
    unmapped_interactions_dropped: int
    collision_group_count: int
    same_timestamp_conflict_count: int
    threshold_straddling_excluded_count: int
    later_rerating_ignored_count: int
    bpr_positive_count: int
    bpr_excluded_negative_or_conflict_count: int


def _map_movie_ids_to_tmdb(
    movie_ids: np.ndarray,
    movie_id_to_tmdb_id: dict[int, int],
    lut: np.ndarray | None,
    max_lut_mid: int,
) -> np.ndarray:
    if lut is not None:
        clipped = np.where((movie_ids > 0) & (movie_ids <= max_lut_mid), movie_ids, 0)
        return lut[clipped]
    return np.fromiter(
        (movie_id_to_tmdb_id.get(int(mid), 0) for mid in movie_ids.tolist()),
        dtype=np.int32,
        count=len(movie_ids),
    )


def _compare_ratings_threshold(
    ratings_f32: np.ndarray,
    threshold: float,
    chunk_len: int = 1_000_000,
) -> np.ndarray:
    """Computes `rating >= threshold` in bounded slices preserving float64 precision."""
    n = len(ratings_f32)
    out = np.empty(n, dtype=np.bool_)
    for start in range(0, n, chunk_len):
        end = min(n, start + chunk_len)
        out[start:end] = ratings_f32[start:end].astype(np.float64) >= threshold
    return out


def resolve_causal_collisions_columnar(
    ratings_chunks: Iterable[pd.DataFrame],
    movie_id_to_tmdb_id: dict[int, int],
    config: CollisionConfig = CollisionConfig(),
) -> ColumnarCollisionResolutionResult:
    """
    Columnar NumPy implementation of CineMind's causal timestamp collision policy
    for `(ml_user_id, canonical movie:{tmdbId})` groups:
    1. Preserves all original source MovieLens movieIds, ratings, and timestamps in collision audits.
    2. Anchors canonical interaction to the earliest timestamp `t_anchor = min(timestamps)`.
    3. Uses ONLY rating(s) occurring at `t_anchor`; later re-ratings never overwrite or influence it.
    4. If multiple ratings occur at `t_anchor`, computes their arithmetic mean.
    5. Flags same-timestamp conflicts (`max - min > 1e-9`).
    6. Excludes same-timestamp ratings straddling `positive_rating_threshold` (`3.5`) from BPR-positive
       eligibility even when their arithmetic mean >= `3.5`.
    """
    max_mid = max((mid for mid in movie_id_to_tmdb_id if mid > 0), default=0)
    use_lut = 0 < max_mid <= 5_000_000
    tmdb_lut: np.ndarray | None = None
    if use_lut:
        tmdb_lut = np.zeros(max_mid + 1, dtype=np.int32)
        for mid, tid in movie_id_to_tmdb_id.items():
            if mid > 0 and tid > 0:
                tmdb_lut[mid] = tid

    uid_chunks: list[np.ndarray] = []
    tid_chunks: list[np.ndarray] = []
    mid_chunks: list[np.ndarray] = []
    rating_chunks: list[np.ndarray] = []
    ts_chunks: list[np.ndarray] = []

    unmapped_dropped = 0
    raw_mapped_count = 0

    for chunk in ratings_chunks:
        if chunk.empty:
            continue
        mids = chunk["movie_id"].to_numpy(dtype=np.int32, copy=False)
        tids = _map_movie_ids_to_tmdb(mids, movie_id_to_tmdb_id, tmdb_lut, max_mid)
        mapped_mask = tids > 0
        mapped_in_chunk = int(mapped_mask.sum())
        unmapped_dropped += int(len(mids) - mapped_in_chunk)
        if mapped_in_chunk == 0:
            continue

        raw_mapped_count += mapped_in_chunk
        uid_chunks.append(chunk["user_id"].to_numpy(dtype=np.int32, copy=False)[mapped_mask].copy())
        tid_chunks.append(tids[mapped_mask].copy())
        mid_chunks.append(mids[mapped_mask].copy())
        rating_chunks.append(chunk["rating"].to_numpy(dtype=np.float32, copy=False)[mapped_mask].copy())
        ts_chunks.append(chunk["timestamp"].to_numpy(dtype=np.int64, copy=False)[mapped_mask].copy())

    if raw_mapped_count == 0:
        empty_cols = CanonicalInteractionColumns(
            user_id=np.empty(0, dtype=np.int32),
            tmdb_id=np.empty(0, dtype=np.int32),
            causal_rating=np.empty(0, dtype=np.float32),
            anchor_timestamp=np.empty(0, dtype=np.int64),
            is_bpr_positive=np.empty(0, dtype=np.bool_),
        )
        return ColumnarCollisionResolutionResult(
            columns=empty_cols,
            collision_audits=(),
            raw_mapped_interactions_count=0,
            unmapped_interactions_dropped=unmapped_dropped,
            collision_group_count=0,
            same_timestamp_conflict_count=0,
            threshold_straddling_excluded_count=0,
            later_rerating_ignored_count=0,
            bpr_positive_count=0,
            bpr_excluded_negative_or_conflict_count=0,
        )

    user_ids = np.concatenate(uid_chunks)
    del uid_chunks
    tmdb_ids = np.concatenate(tid_chunks)
    del tid_chunks
    source_mids = np.concatenate(mid_chunks)
    del mid_chunks
    ratings = np.concatenate(rating_chunks)
    del rating_chunks
    timestamps = np.concatenate(ts_chunks)
    del ts_chunks

    # Deterministic lexsort by (user_id ASC, tmdb_id ASC, timestamp ASC, source_mid ASC, rating ASC)
    order = np.lexsort((ratings, source_mids, timestamps, tmdb_ids, user_ids))
    user_ids = user_ids[order]
    tmdb_ids = tmdb_ids[order]
    source_mids = source_mids[order]
    ratings = ratings[order]
    timestamps = timestamps[order]
    del order
    gc.collect()

    n = len(user_ids)
    if n == 1:
        is_start = np.array([True], dtype=np.bool_)
    else:
        same_pair = (user_ids[1:] == user_ids[:-1]) & (tmdb_ids[1:] == tmdb_ids[:-1])
        is_start = np.empty(n, dtype=np.bool_)
        is_start[0] = True
        is_start[1:] = ~same_pair
        del same_pair

    group_starts = np.flatnonzero(is_start)
    del is_start
    num_groups = len(group_starts)
    group_ends = np.empty(num_groups, dtype=group_starts.dtype)
    group_ends[:-1] = group_starts[1:]
    group_ends[-1] = n
    group_lens = group_ends - group_starts

    # Baseline values from each group's earliest-timestamp first row
    canonical_users = user_ids[group_starts].copy()
    canonical_tmdbs = tmdb_ids[group_starts].copy()
    canonical_timestamps = timestamps[group_starts].copy()
    canonical_ratings = ratings[group_starts].copy()

    threshold = config.positive_rating_threshold
    canonical_positive = _compare_ratings_threshold(canonical_ratings, threshold)

    collision_group_indices = np.flatnonzero(group_lens > 1)
    audits: list[CollisionAuditRecord] = []

    collision_group_count = int(len(collision_group_indices))
    same_ts_conflict_count = 0
    straddling_excluded_count = 0
    later_rerating_ignored_count = 0

    for g_idx in collision_group_indices.tolist():
        s = int(group_starts[g_idx])
        e = int(group_ends[g_idx])

        ml_user_id = int(canonical_users[g_idx])
        tmdb_id = int(canonical_tmdbs[g_idx])
        canonical_id = f"movie:{tmdb_id}"
        anchor_ts = int(timestamps[s])

        raw_records = tuple(
            RawSourceInteraction(
                source_movie_id=int(source_mids[i]),
                rating=float(ratings[i]),
                timestamp=int(timestamps[i]),
            )
            for i in range(s, e)
        )

        at_anchor = [r for r in raw_records if r.timestamp == anchor_ts]
        later_count = len(raw_records) - len(at_anchor)
        if later_count > 0:
            later_rerating_ignored_count += later_count

        causal_rating = sum(r.rating for r in at_anchor) / len(at_anchor)
        min_anchor_rating = min(r.rating for r in at_anchor)
        max_anchor_rating = max(r.rating for r in at_anchor)

        has_same_ts_conflict = (
            len(at_anchor) > 1 and (max_anchor_rating - min_anchor_rating) > 1e-9
        )
        straddles_threshold = (
            len(at_anchor) > 1
            and min_anchor_rating < threshold
            and max_anchor_rating >= threshold
        )

        is_bpr_positive = causal_rating >= threshold and not (
            config.exclude_threshold_straddling_conflicts and straddles_threshold
        )

        canonical_ratings[g_idx] = np.float32(causal_rating)
        canonical_positive[g_idx] = is_bpr_positive

        if straddles_threshold:
            same_ts_conflict_count += 1
            straddling_excluded_count += 1
            conflict_category = "same_timestamp_threshold_straddling"
        elif has_same_ts_conflict:
            same_ts_conflict_count += 1
            conflict_category = "same_timestamp_non_straddling"
        elif later_count > 0:
            conflict_category = "later_rerating_ignored"
        else:
            conflict_category = "none"

        audits.append(
            CollisionAuditRecord(
                ml_user_id=ml_user_id,
                tmdb_id=tmdb_id,
                canonical_id=canonical_id,
                anchor_timestamp=anchor_ts,
                causal_rating=causal_rating,
                is_bpr_positive=is_bpr_positive,
                conflict_category=conflict_category,
                source_records=raw_records,
            )
        )

    del user_ids, tmdb_ids, source_mids, ratings, timestamps
    del group_starts, group_ends, group_lens, collision_group_indices
    gc.collect()

    bpr_positive_count = int(canonical_positive.sum())
    bpr_excluded_count = num_groups - bpr_positive_count

    columns = CanonicalInteractionColumns(
        user_id=canonical_users,
        tmdb_id=canonical_tmdbs,
        causal_rating=canonical_ratings,
        anchor_timestamp=canonical_timestamps,
        is_bpr_positive=canonical_positive,
    )

    return ColumnarCollisionResolutionResult(
        columns=columns,
        collision_audits=tuple(audits),
        raw_mapped_interactions_count=raw_mapped_count,
        unmapped_interactions_dropped=unmapped_dropped,
        collision_group_count=collision_group_count,
        same_timestamp_conflict_count=same_ts_conflict_count,
        threshold_straddling_excluded_count=straddling_excluded_count,
        later_rerating_ignored_count=later_rerating_ignored_count,
        bpr_positive_count=bpr_positive_count,
        bpr_excluded_negative_or_conflict_count=bpr_excluded_count,
    )


def resolve_causal_collisions(
    ratings_chunks: Iterable[pd.DataFrame],
    movie_id_to_tmdb_id: dict[int, int],
    config: CollisionConfig = CollisionConfig(),
) -> CollisionResolutionResult:
    """
    Preserves the original `CollisionResolutionResult` tuple API on top of the
    columnar collision resolver for small/unit-test workloads.
    """
    res = resolve_causal_collisions_columnar(
        ratings_chunks=ratings_chunks,
        movie_id_to_tmdb_id=movie_id_to_tmdb_id,
        config=config,
    )
    return CollisionResolutionResult(
        canonical_interactions=res.columns.to_interactions_tuple(),
        collision_audits=res.collision_audits,
        raw_mapped_interactions_count=res.raw_mapped_interactions_count,
        unmapped_interactions_dropped=res.unmapped_interactions_dropped,
        collision_group_count=res.collision_group_count,
        same_timestamp_conflict_count=res.same_timestamp_conflict_count,
        threshold_straddling_excluded_count=res.threshold_straddling_excluded_count,
        later_rerating_ignored_count=res.later_rerating_ignored_count,
        bpr_positive_count=res.bpr_positive_count,
        bpr_excluded_negative_or_conflict_count=res.bpr_excluded_negative_or_conflict_count,
    )
