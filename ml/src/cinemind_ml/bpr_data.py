from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class SplitInteractionArrays:
    """Compact contiguous integer arrays for a single dataset split (no dense matrices)."""

    user_idx: np.ndarray  # int32 [0..num_users-1]
    item_idx: np.ndarray  # int32 [0..num_items-1]
    is_positive: np.ndarray  # bool_

    def __len__(self) -> int:
        return int(len(self.user_idx))

    @property
    def positive_count(self) -> int:
        return int(self.is_positive.sum())

    @property
    def below_threshold_count(self) -> int:
        return int(len(self.is_positive) - int(self.is_positive.sum()))

    @property
    def memory_bytes(self) -> int:
        return (
            int(self.user_idx.nbytes)
            + int(self.item_idx.nbytes)
            + int(self.is_positive.nbytes)
        )


@dataclass(frozen=True)
class DatasetMemoryStats:
    user_count: int
    item_count: int
    train_interaction_count: int
    train_positive_count: int
    train_below_threshold_count: int
    val_interaction_count: int
    val_positive_count: int
    test_interaction_count: int
    test_positive_count: int
    dtypes: dict[str, str]
    estimated_memory_bytes: int
    estimated_memory_mb: float


@dataclass(frozen=True)
class CompactBprDataset:
    """
    Memory-efficient, dense-matrix-free interaction container loaded from
    `canonical_splits.npz`, preserving deterministic sorted ID mappings:
      - `unique_user_ids[user_idx]` -> original MovieLens `userId`
      - `unique_tmdb_ids[item_idx]` -> canonical TMDB `movieId` (`movie:{tmdbId}`)
    """

    unique_user_ids: np.ndarray  # int32
    unique_tmdb_ids: np.ndarray  # int32
    train: SplitInteractionArrays
    val: SplitInteractionArrays
    test: SplitInteractionArrays
    train_pos_user_idx: np.ndarray  # int32
    train_pos_item_idx: np.ndarray  # int32
    train_candidate_item_indices: np.ndarray  # int32 sorted unique item_idx appearing in train

    @property
    def stats(self) -> DatasetMemoryStats:
        total_bytes = (
            int(self.unique_user_ids.nbytes)
            + int(self.unique_tmdb_ids.nbytes)
            + self.train.memory_bytes
            + self.val.memory_bytes
            + self.test.memory_bytes
            + int(self.train_pos_user_idx.nbytes)
            + int(self.train_pos_item_idx.nbytes)
            + int(self.train_candidate_item_indices.nbytes)
        )
        return DatasetMemoryStats(
            user_count=int(len(self.unique_user_ids)),
            item_count=int(len(self.unique_tmdb_ids)),
            train_interaction_count=len(self.train),
            train_positive_count=self.train.positive_count,
            train_below_threshold_count=self.train.below_threshold_count,
            val_interaction_count=len(self.val),
            val_positive_count=self.val.positive_count,
            test_interaction_count=len(self.test),
            test_positive_count=self.test.positive_count,
            dtypes={
                "unique_user_ids": str(self.unique_user_ids.dtype),
                "unique_tmdb_ids": str(self.unique_tmdb_ids.dtype),
                "split_user_idx": str(self.train.user_idx.dtype),
                "split_item_idx": str(self.train.item_idx.dtype),
                "split_is_positive": str(self.train.is_positive.dtype),
            },
            estimated_memory_bytes=total_bytes,
            estimated_memory_mb=round(total_bytes / (1024.0 * 1024.0), 3),
        )

    def iter_positive_batches(
        self,
        batch_size: int,
        seed: int = 42,
        epoch: int = 0,
        shuffle: bool = True,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """
        Yields deterministic `(user_idx, pos_item_idx)` mini-batches strictly from
        `train_pos_*` without allocating full dense matrices or Python dicts.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        n = int(len(self.train_pos_user_idx))
        if n == 0:
            return

        if shuffle:
            rng = np.random.default_rng(int(seed) + int(epoch))
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                yield self.train_pos_user_idx[idx], self.train_pos_item_idx[idx]
        else:
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                yield (
                    self.train_pos_user_idx[start:end],
                    self.train_pos_item_idx[start:end],
                )


def _require_npz_keys(npz: np.lib.npyio.NpzFile) -> None:
    required = (
        "train_user_id",
        "train_tmdb_id",
        "train_is_positive",
        "val_user_id",
        "val_tmdb_id",
        "val_is_positive",
        "test_user_id",
        "test_tmdb_id",
        "test_is_positive",
    )
    missing = [key for key in required if key not in npz.files]
    if missing:
        raise ValueError(
            f"NPZ archive is missing required arrays for BPR & negative-sampling exclusions: {missing}"
        )


def _map_ids_sorted(raw_ids: np.ndarray, unique_sorted: np.ndarray) -> np.ndarray:
    return np.searchsorted(unique_sorted, raw_ids).astype(np.int32)


def load_bpr_dataset_from_npz(npz_path: Path | str) -> CompactBprDataset:
    """
    Loads compact user/item interaction splits from `canonical_splits.npz`,
    skipping unused rating/timestamp arrays and keeping train/val/test strictly separate.
    """
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"Prepared dataset NPZ not found: {path}")

    with np.load(path, allow_pickle=False) as npz:
        _require_npz_keys(npz)

        raw_train_u = np.asarray(npz["train_user_id"], dtype=np.int32)
        raw_train_i = np.asarray(npz["train_tmdb_id"], dtype=np.int32)
        train_pos = np.asarray(npz["train_is_positive"], dtype=np.bool_)

        raw_val_u = np.asarray(npz["val_user_id"], dtype=np.int32)
        raw_val_i = np.asarray(npz["val_tmdb_id"], dtype=np.int32)
        val_pos = np.asarray(npz["val_is_positive"], dtype=np.bool_)

        raw_test_u = np.asarray(npz["test_user_id"], dtype=np.int32)
        raw_test_i = np.asarray(npz["test_tmdb_id"], dtype=np.int32)
        test_pos = np.asarray(npz["test_is_positive"], dtype=np.bool_)

    unique_users = np.unique(np.concatenate([raw_train_u, raw_val_u, raw_test_u])).astype(np.int32)
    unique_items = np.unique(np.concatenate([raw_train_i, raw_val_i, raw_test_i])).astype(np.int32)

    if len(unique_users) == 0 or len(unique_items) == 0:
        raise ValueError("Cannot build BprDataset from empty user or item arrays.")

    train_arrays = SplitInteractionArrays(
        user_idx=_map_ids_sorted(raw_train_u, unique_users),
        item_idx=_map_ids_sorted(raw_train_i, unique_items),
        is_positive=train_pos,
    )
    del raw_train_u, raw_train_i

    val_arrays = SplitInteractionArrays(
        user_idx=_map_ids_sorted(raw_val_u, unique_users),
        item_idx=_map_ids_sorted(raw_val_i, unique_items),
        is_positive=val_pos,
    )
    del raw_val_u, raw_val_i

    test_arrays = SplitInteractionArrays(
        user_idx=_map_ids_sorted(raw_test_u, unique_users),
        item_idx=_map_ids_sorted(raw_test_i, unique_items),
        is_positive=test_pos,
    )
    del raw_test_u, raw_test_i

    train_pos_users = np.ascontiguousarray(train_arrays.user_idx[train_arrays.is_positive], dtype=np.int32)
    train_pos_items = np.ascontiguousarray(train_arrays.item_idx[train_arrays.is_positive], dtype=np.int32)
    train_candidate_items = np.unique(train_arrays.item_idx).astype(np.int32)

    return CompactBprDataset(
        unique_user_ids=unique_users,
        unique_tmdb_ids=unique_items,
        train=train_arrays,
        val=val_arrays,
        test=test_arrays,
        train_pos_user_idx=train_pos_users,
        train_pos_item_idx=train_pos_items,
        train_candidate_item_indices=train_candidate_items,
    )
