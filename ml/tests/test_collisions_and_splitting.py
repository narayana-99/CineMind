from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cinemind_ml.collisions import (
    CanonicalInteraction,
    CanonicalInteractionColumns,
    resolve_causal_collisions,
    resolve_causal_collisions_columnar,
)
from cinemind_ml.config import CollisionConfig, SplitConfig
from cinemind_ml.splitting import (
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    split_user_interactions_chronologically,
    split_user_interactions_chronologically_columnar,
    validate_temporal_splits,
    validate_temporal_splits_columnar,
)


def _df_from_rows(rows: list[tuple[int, int, float, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])


def test_causal_collision_policy_anchor_average_rerating_and_straddle() -> None:
    # Two MovieLens IDs (10, 20) map to TMDB 550; MovieLens ID 30 maps to TMDB 600; 999 unmapped.
    crosswalk = {10: 550, 20: 550, 30: 600, 40: 700, 50: 800, 60: 900}
    chunks = [
        _df_from_rows(
            [
                # User 1, TMDB 550: earliest t=100 has ratings 3.0 & 4.0 -> mean 3.5, BUT straddles 3.5!
                # Also a later re-rating 5.0 at t=500 must NOT pull timestamp forward or save positivity.
                (1, 10, 3.0, 100),
                (1, 20, 4.0, 100),
                (1, 10, 5.0, 500),
                # User 1, TMDB 600: earliest t=200 has 4.0 & 5.0 (no threshold straddle, mean 4.5 -> positive),
                # later downgrade 1.0 at t=900 must be ignored.
                (1, 30, 4.0, 200),
                (1, 30, 1.0, 900),
                # User 2, TMDB 700: exact threshold boundary 3.5 with single rating -> positive!
                (2, 40, 3.5, 300),
                # User 2, TMDB 800: same-timestamp 2.5 and 3.0 (both < 3.5, mean 2.75) -> non-straddling negative
                (2, 50, 2.5, 400),
                (2, 50, 3.0, 400),
                # Unmapped movie 999 dropped cleanly
                (2, 999, 5.0, 500),
            ]
        )
    ]

    result = resolve_causal_collisions(chunks, crosswalk, CollisionConfig())
    assert result.unmapped_interactions_dropped == 1
    assert result.raw_mapped_interactions_count == 8
    assert len(result.canonical_interactions) == 4

    by_key = {(c.ml_user_id, c.tmdb_id): c for c in result.canonical_interactions}
    u1_550 = by_key[(1, 550)]
    assert u1_550.anchor_timestamp == 100
    assert u1_550.causal_rating == pytest.approx(3.5)
    assert u1_550.is_bpr_positive is False  # Straddled [3.0, 4.0] across 3.5

    u1_600 = by_key[(1, 600)]
    assert u1_600.anchor_timestamp == 200
    assert u1_600.causal_rating == pytest.approx(4.0)
    assert u1_600.is_bpr_positive is True  # Later 1.0 at t=900 ignored

    u2_700 = by_key[(2, 700)]
    assert u2_700.is_bpr_positive is True  # Exact boundary 3.5

    u2_800 = by_key[(2, 800)]
    assert u2_800.causal_rating == pytest.approx(2.75)
    assert u2_800.is_bpr_positive is False

    # Audit preserves all source MovieLens records
    audits = {(a.ml_user_id, a.tmdb_id): a for a in result.collision_audits}
    assert audits[(1, 550)].conflict_category == "same_timestamp_threshold_straddling"
    assert len(audits[(1, 550)].source_records) == 3
    assert audits[(1, 600)].conflict_category == "later_rerating_ignored"
    assert audits[(2, 800)].conflict_category == "same_timestamp_non_straddling"


def test_same_timestamp_two_positives_averaged_is_non_straddling() -> None:
    crosswalk = {10: 100, 20: 100}
    chunks = [_df_from_rows([(7, 10, 3.5, 1000), (7, 20, 4.5, 1000)])]
    res = resolve_causal_collisions(chunks, crosswalk, CollisionConfig())
    assert len(res.canonical_interactions) == 1
    item = res.canonical_interactions[0]
    assert item.causal_rating == pytest.approx(4.0)
    assert item.is_bpr_positive is True
    assert res.threshold_straddling_excluded_count == 0
    assert res.same_timestamp_conflict_count == 1


def test_chronological_splitting_and_leakage_guards() -> None:
    interactions = [
        CanonicalInteraction(
            ml_user_id=1,
            tmdb_id=100 + idx,
            canonical_id=f"movie:{100 + idx}",
            causal_rating=4.5,
            anchor_timestamp=1_000 + idx * 100,
            is_bpr_positive=True,
        )
        for idx in range(10)
    ]
    # Sparse user (<5 positives) stays exclusively in train
    interactions.extend(
        [
            CanonicalInteraction(
                ml_user_id=2,
                tmdb_id=200 + idx,
                canonical_id=f"movie:{200 + idx}",
                causal_rating=4.0,
                anchor_timestamp=2_000 + idx * 100,
                is_bpr_positive=True,
            )
            for idx in range(4)
        ]
    )

    splits = split_user_interactions_chronologically(interactions, SplitConfig())
    validate_temporal_splits(splits.train, splits.val, splits.test)

    u1_train = [x for x in splits.train if x.ml_user_id == 1]
    u1_val = [x for x in splits.val if x.ml_user_id == 1]
    u1_test = [x for x in splits.test if x.ml_user_id == 1]
    assert len(u1_train) == 8
    assert len(u1_val) == 1
    assert len(u1_test) == 1
    assert max(x.anchor_timestamp for x in u1_train) < u1_val[0].anchor_timestamp < u1_test[0].anchor_timestamp

    assert splits.sparse_train_only_users == 1
    assert all(x.ml_user_id == 2 for x in splits.train if x.ml_user_id == 2)
    assert not any(x.ml_user_id == 2 for x in splits.val + splits.test)


def test_timestamp_ties_never_split_across_train_and_val() -> None:
    # 10 interactions where indices 6..8 share identical timestamp 5000
    timestamps = [1000, 2000, 3000, 4000, 4500, 4600, 5000, 5000, 5000, 9000]
    interactions = [
        CanonicalInteraction(1, 300 + i, f"movie:{300 + i}", 4.0, ts, True)
        for i, ts in enumerate(timestamps)
    ]
    splits = split_user_interactions_chronologically(interactions, SplitConfig())
    validate_temporal_splits(splits.train, splits.val, splits.test)
    train_ts = {x.anchor_timestamp for x in splits.train}
    val_test_ts = {x.anchor_timestamp for x in splits.val + splits.test}
    assert train_ts.isdisjoint(val_test_ts)


def test_validate_temporal_splits_rejects_leakage_and_duplicate_pairs() -> None:
    t1 = CanonicalInteraction(1, 10, "movie:10", 4.0, 500, True)
    v1 = CanonicalInteraction(1, 11, "movie:11", 4.0, 400, True)  # val earlier than train!
    with pytest.raises(AssertionError):
        validate_temporal_splits((t1,), (v1,), ())

    dup_val = CanonicalInteraction(1, 10, "movie:10", 4.0, 600, True)  # same user+item in train & val
    with pytest.raises(AssertionError):
        validate_temporal_splits((t1,), (dup_val,), ())


def test_columnar_validate_temporal_splits_rejects_leakage_and_duplicate_pairs() -> None:
    # Duplicate (user, tmdb) across splits
    cols_dup = CanonicalInteractionColumns(
        user_id=np.array([1, 1], dtype=np.int32),
        tmdb_id=np.array([10, 10], dtype=np.int32),
        causal_rating=np.array([4.0, 4.5], dtype=np.float32),
        anchor_timestamp=np.array([100, 200], dtype=np.int64),
        is_bpr_positive=np.array([True, True], dtype=np.bool_),
    )
    with pytest.raises(AssertionError, match="overlap"):
        validate_temporal_splits_columnar(
            cols_dup,
            np.array([SPLIT_TRAIN, SPLIT_VAL], dtype=np.uint8),
        )

    # Identical timestamp across train->val boundary
    cols_tie = CanonicalInteractionColumns(
        user_id=np.array([1, 1], dtype=np.int32),
        tmdb_id=np.array([10, 11], dtype=np.int32),
        causal_rating=np.array([4.0, 4.5], dtype=np.float32),
        anchor_timestamp=np.array([500, 500], dtype=np.int64),
        is_bpr_positive=np.array([True, True], dtype=np.bool_),
    )
    with pytest.raises(AssertionError, match="Temporal leakage"):
        validate_temporal_splits_columnar(
            cols_tie,
            np.array([SPLIT_TRAIN, SPLIT_VAL], dtype=np.uint8),
        )

    # Split regression within same user (val before train)
    cols_order = CanonicalInteractionColumns(
        user_id=np.array([1, 1], dtype=np.int32),
        tmdb_id=np.array([10, 11], dtype=np.int32),
        causal_rating=np.array([4.0, 4.5], dtype=np.float32),
        anchor_timestamp=np.array([500, 600], dtype=np.int64),
        is_bpr_positive=np.array([True, True], dtype=np.bool_),
    )
    with pytest.raises(AssertionError, match="split order decreased"):
        validate_temporal_splits_columnar(
            cols_order,
            np.array([SPLIT_VAL, SPLIT_TRAIN], dtype=np.uint8),
        )


def test_columnar_determinism_and_input_immutability() -> None:
    crosswalk = {10: 550, 20: 550, 30: 600, 40: 700, 50: 800, 60: 900, 70: 950}
    raw_df = pd.DataFrame(
        {
            "user_id": np.array([2, 1, 1, 1, 1, 1, 1, 1], dtype=np.int32),
            "movie_id": np.array([30, 70, 60, 50, 40, 30, 20, 10], dtype=np.int32),
            "rating": np.array([4.5, 4.0, 4.5, 4.0, 4.5, 4.0, 4.0, 3.0], dtype=np.float32),
            "timestamp": np.array([100, 700, 600, 500, 400, 300, 100, 100], dtype=np.int64),
        }
    )
    raw_df_copy = raw_df.copy(deep=True)
    crosswalk_snapshot = dict(crosswalk)

    res_a = resolve_causal_collisions_columnar([raw_df], crosswalk, CollisionConfig())
    res_b = resolve_causal_collisions_columnar([raw_df], crosswalk, CollisionConfig())

    pd.testing.assert_frame_equal(raw_df, raw_df_copy)
    assert crosswalk == crosswalk_snapshot
    assert np.array_equal(res_a.columns.user_id, res_b.columns.user_id)
    assert np.array_equal(res_a.columns.tmdb_id, res_b.columns.tmdb_id)
    assert np.array_equal(res_a.columns.causal_rating, res_b.columns.causal_rating)
    assert np.array_equal(res_a.columns.anchor_timestamp, res_b.columns.anchor_timestamp)
    assert np.array_equal(res_a.columns.is_bpr_positive, res_b.columns.is_bpr_positive)
    assert res_a.collision_audits == res_b.collision_audits

    cols_before_u = res_a.columns.user_id.copy()
    cols_before_ts = res_a.columns.anchor_timestamp.copy()

    split_a = split_user_interactions_chronologically_columnar(res_a.columns, SplitConfig())
    split_b = split_user_interactions_chronologically_columnar(res_a.columns, SplitConfig())

    # Input CanonicalInteractionColumns arrays were not mutated in place
    assert np.array_equal(res_a.columns.user_id, cols_before_u)
    assert np.array_equal(res_a.columns.anchor_timestamp, cols_before_ts)

    assert np.array_equal(split_a.split_codes, split_b.split_codes)
    assert np.array_equal(split_a.columns.tmdb_id, split_b.columns.tmdb_id)
    assert int((split_a.split_codes == SPLIT_TRAIN).sum()) == 5
    assert int((split_a.split_codes == SPLIT_VAL).sum()) == 1
    assert int((split_a.split_codes == SPLIT_TEST).sum()) == 1
    assert split_a.sparse_train_only_users == 1
    assert split_a.total_users == 2

