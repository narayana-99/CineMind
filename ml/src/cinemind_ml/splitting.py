from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from cinemind_ml.collisions import CanonicalInteraction, CanonicalInteractionColumns
from cinemind_ml.config import SplitConfig

SPLIT_TRAIN = 0
SPLIT_VAL = 1
SPLIT_TEST = 2


@dataclass(frozen=True)
class SplitDateRange:
    count: int
    min_timestamp: int | None
    max_timestamp: int | None
    min_iso_utc: str | None
    max_iso_utc: str | None


@dataclass(frozen=True)
class ColumnarTemporalSplitResult:
    columns: CanonicalInteractionColumns  # sorted by (user_id, anchor_timestamp, tmdb_id)
    split_codes: np.ndarray  # uint8: 0=train, 1=val, 2=test
    train_range: SplitDateRange
    val_range: SplitDateRange
    test_range: SplitDateRange
    sparse_train_only_users: int
    total_users: int


@dataclass(frozen=True)
class TemporalSplitResult:
    train: tuple[CanonicalInteraction, ...]
    val: tuple[CanonicalInteraction, ...]
    test: tuple[CanonicalInteraction, ...]
    train_range: SplitDateRange
    val_range: SplitDateRange
    test_range: SplitDateRange
    sparse_train_only_users: int
    total_users: int


def _ts_to_iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _compute_date_range_from_array(timestamps: np.ndarray) -> SplitDateRange:
    count = int(len(timestamps))
    if count == 0:
        return SplitDateRange(
            count=0,
            min_timestamp=None,
            max_timestamp=None,
            min_iso_utc=None,
            max_iso_utc=None,
        )
    min_ts = int(timestamps.min())
    max_ts = int(timestamps.max())
    return SplitDateRange(
        count=count,
        min_timestamp=min_ts,
        max_timestamp=max_ts,
        min_iso_utc=_ts_to_iso(min_ts),
        max_iso_utc=_ts_to_iso(max_ts),
    )


def _advance_past_timestamp_ties_array(
    timestamps: np.ndarray,
    cut_index: int,
    user_end: int,
) -> int:
    """
    Prevents exact-timestamp ties from straddling a train/val or val/test
    boundary for the same user by advancing the cut past identical timestamps.
    """
    if cut_index <= 0 or cut_index >= user_end:
        return cut_index
    boundary_ts = int(timestamps[cut_index - 1])
    while cut_index < user_end and int(timestamps[cut_index]) == boundary_ts:
        cut_index += 1
    return cut_index


def validate_temporal_splits_columnar(
    columns: CanonicalInteractionColumns,
    split_codes: np.ndarray,
) -> None:
    """
    Vectorized zero-leakage and zero same-user canonical-item overlap check
    for columnar chronological splits. Raises AssertionError on any violation.
    """
    n = len(columns)
    if len(split_codes) != n:
        raise AssertionError("split_codes length must match columns length.")
    if n == 0:
        return

    uids = columns.user_id
    ts = columns.anchor_timestamp
    tids = columns.tmdb_id

    if n > 1:
        same_user = uids[1:] == uids[:-1]

        # Ensure per-user monotonicity of timestamps and split assignment
        if bool(np.any(same_user & (ts[1:] < ts[:-1]))):
            raise AssertionError("Chronological sort order violated within user block.")
        if bool(np.any(same_user & (split_codes[1:] < split_codes[:-1]))):
            raise AssertionError("Temporal leakage detected: split order decreased within user.")

        # Whenever a user transitions train->val or val->test, timestamp must strictly increase
        split_transition = same_user & (split_codes[1:] > split_codes[:-1])
        if bool(np.any(split_transition & (ts[1:] <= ts[:-1]))):
            raise AssertionError(
                "Temporal leakage detected: identical or earlier timestamp across user split boundary."
            )

        # Ensure users are contiguous (grouped) and no duplicate (user_id, tmdb_id) exists
        order_ut = np.lexsort((tids, uids))
        u_s = uids[order_ut]
        t_s = tids[order_ut]
        if bool(np.any((u_s[1:] == u_s[:-1]) & (t_s[1:] == t_s[:-1]))):
            raise AssertionError(
                "Same-user canonical-item overlap detected across splits."
            )
        del order_ut, u_s, t_s

        # Verify each user appears in a single contiguous block
        user_changes = np.flatnonzero(~same_user) + 1
        block_users = np.empty(len(user_changes) + 1, dtype=uids.dtype)
        block_users[0] = uids[0]
        block_users[1:] = uids[user_changes]
        if len(np.unique(block_users)) != len(block_users):
            raise AssertionError("User blocks must be contiguous and sorted.")


def split_user_interactions_chronologically_columnar(
    columns: CanonicalInteractionColumns,
    config: SplitConfig = SplitConfig(),
) -> ColumnarTemporalSplitResult:
    """
    Memory-efficient chronological 80/10/10 splitter operating directly on
    compact NumPy columns without per-row Python object materialization.
    """
    n = len(columns)
    if n == 0:
        empty_range = SplitDateRange(0, None, None, None, None)
        return ColumnarTemporalSplitResult(
            columns=columns,
            split_codes=np.empty(0, dtype=np.uint8),
            train_range=empty_range,
            val_range=empty_range,
            test_range=empty_range,
            sparse_train_only_users=0,
            total_users=0,
        )

    # Sort deterministically by (user_id ASC, anchor_timestamp ASC, tmdb_id ASC)
    order = np.lexsort((columns.tmdb_id, columns.anchor_timestamp, columns.user_id))
    sorted_cols = CanonicalInteractionColumns(
        user_id=columns.user_id[order],
        tmdb_id=columns.tmdb_id[order],
        causal_rating=columns.causal_rating[order],
        anchor_timestamp=columns.anchor_timestamp[order],
        is_bpr_positive=columns.is_bpr_positive[order],
    )
    del order
    gc.collect()

    uids = sorted_cols.user_id
    ts = sorted_cols.anchor_timestamp
    pos_prefix = np.cumsum(sorted_cols.is_bpr_positive, dtype=np.int64)

    if n == 1:
        user_starts = np.array([0], dtype=np.int64)
    else:
        user_change = uids[1:] != uids[:-1]
        user_starts = np.empty(int(user_change.sum()) + 1, dtype=np.int64)
        user_starts[0] = 0
        user_starts[1:] = np.flatnonzero(user_change) + 1
        del user_change

    num_users = len(user_starts)
    user_ends = np.empty(num_users, dtype=np.int64)
    user_ends[:-1] = user_starts[1:]
    user_ends[-1] = n

    split_codes = np.zeros(n, dtype=np.uint8)  # default 0 = SPLIT_TRAIN
    sparse_users = 0

    for u_idx in range(num_users):
        start = int(user_starts[u_idx])
        end = int(user_ends[u_idx])
        count = end - start
        positive_count = int(pos_prefix[end - 1]) - (int(pos_prefix[start - 1]) if start > 0 else 0)

        if positive_count < config.min_user_positives or count < 3:
            sparse_users += 1
            continue

        raw_train_end = start + max(1, math.floor(count * config.train_ratio))
        train_end = _advance_past_timestamp_ties_array(ts, raw_train_end, end)

        if train_end >= end:
            sparse_users += 1
            continue

        remaining = end - train_end
        if remaining == 1:
            sparse_users += 1
            continue

        raw_val_count = max(1, math.floor(count * config.val_ratio))
        raw_val_end = min(end - 1, train_end + raw_val_count)
        val_end = _advance_past_timestamp_ties_array(ts, raw_val_end, end)

        if val_end >= end:
            split_codes[train_end:end] = SPLIT_TEST
            continue

        split_codes[train_end:val_end] = SPLIT_VAL
        split_codes[val_end:end] = SPLIT_TEST

    del pos_prefix, user_starts, user_ends

    validate_temporal_splits_columnar(sorted_cols, split_codes)

    train_range = _compute_date_range_from_array(ts[split_codes == SPLIT_TRAIN])
    val_range = _compute_date_range_from_array(ts[split_codes == SPLIT_VAL])
    test_range = _compute_date_range_from_array(ts[split_codes == SPLIT_TEST])

    return ColumnarTemporalSplitResult(
        columns=sorted_cols,
        split_codes=split_codes,
        train_range=train_range,
        val_range=val_range,
        test_range=test_range,
        sparse_train_only_users=sparse_users,
        total_users=num_users,
    )


def validate_temporal_splits(
    train: list[CanonicalInteraction] | tuple[CanonicalInteraction, ...],
    val: list[CanonicalInteraction] | tuple[CanonicalInteraction, ...],
    test: list[CanonicalInteraction] | tuple[CanonicalInteraction, ...],
) -> None:
    """
    Asserts zero temporal leakage and zero same-user canonical-item overlap
    across train, validation, and test splits for row-object inputs.
    """
    train_by_user: dict[int, list[CanonicalInteraction]] = {}
    val_by_user: dict[int, list[CanonicalInteraction]] = {}
    test_by_user: dict[int, list[CanonicalInteraction]] = {}

    for row in train:
        train_by_user.setdefault(row.ml_user_id, []).append(row)
    for row in val:
        val_by_user.setdefault(row.ml_user_id, []).append(row)
    for row in test:
        test_by_user.setdefault(row.ml_user_id, []).append(row)

    all_users = set(train_by_user) | set(val_by_user) | set(test_by_user)
    for uid in all_users:
        tr = train_by_user.get(uid, [])
        va = val_by_user.get(uid, [])
        te = test_by_user.get(uid, [])

        tr_items = {x.canonical_id for x in tr}
        va_items = {x.canonical_id for x in va}
        te_items = {x.canonical_id for x in te}

        if (tr_items & va_items) or (tr_items & te_items) or (va_items & te_items):
            raise AssertionError(
                f"Same-user canonical-item overlap detected across splits for user {uid}."
            )

        max_tr = max((x.anchor_timestamp for x in tr), default=None)
        min_va = min((x.anchor_timestamp for x in va), default=None)
        max_va = max((x.anchor_timestamp for x in va), default=None)
        min_te = min((x.anchor_timestamp for x in te), default=None)

        if max_tr is not None and min_va is not None and max_tr >= min_va:
            raise AssertionError(
                f"Temporal leakage between train and val for user {uid}: {max_tr} >= {min_va}."
            )
        if max_tr is not None and min_te is not None and max_tr >= min_te:
            raise AssertionError(
                f"Temporal leakage between train and test for user {uid}: {max_tr} >= {min_te}."
            )
        if max_va is not None and min_te is not None and max_va >= min_te:
            raise AssertionError(
                f"Temporal leakage between val and test for user {uid}: {max_va} >= {min_te}."
            )


def _columns_mask_to_interactions(
    columns: CanonicalInteractionColumns,
    mask: np.ndarray,
) -> tuple[CanonicalInteraction, ...]:
    if not bool(np.any(mask)):
        return ()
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
            columns.user_id[mask].tolist(),
            columns.tmdb_id[mask].tolist(),
            columns.causal_rating[mask].tolist(),
            columns.anchor_timestamp[mask].tolist(),
            columns.is_bpr_positive[mask].tolist(),
            strict=True,
        )
    )


def split_user_interactions_chronologically(
    interactions: tuple[CanonicalInteraction, ...] | list[CanonicalInteraction],
    config: SplitConfig = SplitConfig(),
) -> TemporalSplitResult:
    """
    Preserves the original `TemporalSplitResult` tuple API on top of the
    columnar splitter for small/unit-test workloads.
    """
    cols = CanonicalInteractionColumns(
        user_id=np.array([i.ml_user_id for i in interactions], dtype=np.int32),
        tmdb_id=np.array([i.tmdb_id for i in interactions], dtype=np.int32),
        causal_rating=np.array([i.causal_rating for i in interactions], dtype=np.float32),
        anchor_timestamp=np.array([i.anchor_timestamp for i in interactions], dtype=np.int64),
        is_bpr_positive=np.array([i.is_bpr_positive for i in interactions], dtype=np.bool_),
    )
    res = split_user_interactions_chronologically_columnar(cols, config=config)

    train_t = _columns_mask_to_interactions(res.columns, res.split_codes == SPLIT_TRAIN)
    val_t = _columns_mask_to_interactions(res.columns, res.split_codes == SPLIT_VAL)
    test_t = _columns_mask_to_interactions(res.columns, res.split_codes == SPLIT_TEST)

    validate_temporal_splits(train_t, val_t, test_t)

    return TemporalSplitResult(
        train=train_t,
        val=val_t,
        test=test_t,
        train_range=res.train_range,
        val_range=res.val_range,
        test_range=res.test_range,
        sparse_train_only_users=res.sparse_train_only_users,
        total_users=res.total_users,
    )
