from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cinemind_ml.bpr_data import CompactBprDataset


@dataclass(frozen=True)
class NegativeSampleBatch:
    """
    Filtered training triples `(user_idx, pos_item_idx, neg_item_idx)` excluding any
    users with zero eligible unobserved negative candidates.
    """

    user_idx: np.ndarray  # int32
    pos_item_idx: np.ndarray  # int32
    neg_item_idx: np.ndarray  # int32 (sampled unobserved candidates, NOT confirmed dislikes)
    skipped_no_candidate_count: int


def _nth_unexcluded_scalar(sorted_excluded: np.ndarray, rank: int) -> int:
    """
    Given strictly sorted unique `sorted_excluded` ints in `[0, M)` and
    `0 <= rank < M - len(sorted_excluded)`, returns the exact `rank`-th
    unexcluded integer in `O(log E)` time with zero loops/retries.
    """
    n_excl = int(len(sorted_excluded))
    lo = 0
    hi = n_excl
    while lo < hi:
        mid = (lo + hi) // 2
        if int(sorted_excluded[mid]) - mid <= rank:
            lo = mid + 1
        else:
            hi = mid
    return rank + lo


def _contains_scalar(sorted_arr: np.ndarray, value: int) -> bool:
    if len(sorted_arr) == 0:
        return False
    pos = int(np.searchsorted(sorted_arr, value))
    return pos < len(sorted_arr) and int(sorted_arr[pos]) == value


class BprNegativeSampler:
    """
    Reproducible, memory-efficient BPR negative sampler using a compact CSR
    exclusion structure (`indptr`, `indices`) built over the user's COMPLETE
    interaction history across train (positive AND below-threshold `< 3.5`),
    validation, and test splits.

    Unobserved items sampled here represent missing/uninteracted candidates only
    and are never treated as confirmed dislikes.
    """

    def __init__(
        self,
        num_users: int,
        candidate_item_indices: np.ndarray,
        all_user_indices: np.ndarray,
        all_item_indices: np.ndarray,
        seed: int = 42,
    ) -> None:
        if num_users < 1:
            raise ValueError("num_users must be >= 1.")

        cand = np.unique(np.asarray(candidate_item_indices, dtype=np.int32))
        if len(cand) == 0:
            raise ValueError("candidate_item_indices must contain at least one item.")

        u_all = np.asarray(all_user_indices, dtype=np.int32)
        i_all = np.asarray(all_item_indices, dtype=np.int32)
        if len(u_all) != len(i_all):
            raise ValueError("all_user_indices and all_item_indices must have identical lengths.")

        self.num_users = int(num_users)
        self.candidate_items = np.ascontiguousarray(cand, dtype=np.int32)
        self.num_candidates = int(len(self.candidate_items))
        self.seed = int(seed)

        # Restrict exclusion CSR strictly to items present in `candidate_items`,
        # storing dense candidate positions `[0 .. num_candidates - 1]`.
        if len(u_all) == 0:
            self.indptr = np.zeros(self.num_users + 1, dtype=np.int64)
            self.indices = np.empty(0, dtype=np.int32)
            return

        cand_pos = np.searchsorted(self.candidate_items, i_all)
        in_pool = (cand_pos < self.num_candidates) & (
            self.candidate_items[np.minimum(cand_pos, self.num_candidates - 1)] == i_all
        )

        u_f = u_all[in_pool]
        c_f = cand_pos[in_pool].astype(np.int32)

        if len(u_f) == 0:
            self.indptr = np.zeros(self.num_users + 1, dtype=np.int64)
            self.indices = np.empty(0, dtype=np.int32)
            return

        order = np.lexsort((c_f, u_f))
        u_s = u_f[order]
        c_s = c_f[order]
        del order, u_f, c_f

        if len(u_s) > 1:
            is_unique = np.empty(len(u_s), dtype=np.bool_)
            is_unique[0] = True
            is_unique[1:] = (u_s[1:] != u_s[:-1]) | (c_s[1:] != c_s[:-1])
            u_s = u_s[is_unique]
            c_s = c_s[is_unique]
            del is_unique

        counts = np.bincount(u_s, minlength=self.num_users).astype(np.int64)
        indptr = np.zeros(self.num_users + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])

        self.indptr = indptr
        self.indices = np.ascontiguousarray(c_s, dtype=np.int32)

    @classmethod
    def from_dataset(
        cls,
        dataset: CompactBprDataset,
        seed: int = 42,
        restrict_to_train_items: bool = True,
    ) -> BprNegativeSampler:
        """
        Builds a full-history CSR sampler excluding:
          - train positives (`>= 3.5`)
          - train below-threshold / excluded (`< 3.5`)
          - validation interactions
          - test interactions
        """
        candidate_items = (
            dataset.train_candidate_item_indices
            if restrict_to_train_items
            else np.arange(len(dataset.unique_tmdb_ids), dtype=np.int32)
        )
        all_users = np.concatenate(
            [dataset.train.user_idx, dataset.val.user_idx, dataset.test.user_idx]
        )
        all_items = np.concatenate(
            [dataset.train.item_idx, dataset.val.item_idx, dataset.test.item_idx]
        )
        return cls(
            num_users=len(dataset.unique_user_ids),
            candidate_item_indices=candidate_items,
            all_user_indices=all_users,
            all_item_indices=all_items,
            seed=seed,
        )

    @property
    def memory_bytes(self) -> int:
        return (
            int(self.candidate_items.nbytes)
            + int(self.indptr.nbytes)
            + int(self.indices.nbytes)
        )

    def excluded_count_for_user(self, user_idx: int) -> int:
        u = int(user_idx)
        return int(self.indptr[u + 1] - self.indptr[u])

    def eligible_candidate_count_for_user(self, user_idx: int) -> int:
        return max(0, self.num_candidates - self.excluded_count_for_user(user_idx))

    def has_eligible_negatives(self, user_idx: int) -> bool:
        return self.eligible_candidate_count_for_user(user_idx) > 0

    def eligible_mask_for_users(self, user_indices: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(user_indices, dtype=np.int32)
        excl_counts = self.indptr[u_arr + 1] - self.indptr[u_arr]
        return excl_counts < self.num_candidates

    def _sample_single_candidate_pos(self, user_idx: int, rng: np.random.Generator) -> int:
        s = int(self.indptr[user_idx])
        e = int(self.indptr[user_idx + 1])
        excluded = self.indices[s:e]
        k = self.num_candidates - len(excluded)
        if k <= 0:
            raise ValueError(f"User {user_idx} has no eligible negative candidates.")

        # Rejection fast path when candidate pool isn't mostly exhausted
        if len(excluded) * 2 < self.num_candidates:
            for _ in range(8):
                draw = int(rng.integers(0, self.num_candidates))
                if not _contains_scalar(excluded, draw):
                    return draw

        # Exact O(log E) collision-free uniform rank selection over K remaining items
        rank = int(rng.integers(0, k))
        return _nth_unexcluded_scalar(excluded, rank)

    def sample_for_user(
        self,
        user_idx: int,
        count: int = 1,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Deterministically samples `count` unobserved item indices (`dataset.item_idx` space)
        for `user_idx`, returning an empty array when the user has 0 eligible candidates.
        """
        if count < 1:
            raise ValueError("count must be >= 1.")
        if not self.has_eligible_negatives(user_idx):
            return np.empty(0, dtype=np.int32)

        gen = rng if rng is not None else np.random.default_rng(self.seed + int(user_idx))
        drawn_pos = np.empty(count, dtype=np.int32)
        for idx in range(count):
            drawn_pos[idx] = self._sample_single_candidate_pos(user_idx, gen)
        return self.candidate_items[drawn_pos]

    def sample_batch(
        self,
        user_idx_batch: np.ndarray,
        pos_item_idx_batch: np.ndarray,
        rng: np.random.Generator | None = None,
        step_offset: int = 0,
    ) -> NegativeSampleBatch:
        """
        Samples one unobserved negative item per valid `(user, pos_item)` pair,
        cleanly skipping users who have zero eligible unobserved candidates.
        """
        u_arr = np.asarray(user_idx_batch, dtype=np.int32)
        p_arr = np.asarray(pos_item_idx_batch, dtype=np.int32)
        if len(u_arr) != len(p_arr):
            raise ValueError("user_idx_batch and pos_item_idx_batch must match in length.")

        eligible_mask = self.eligible_mask_for_users(u_arr)
        skipped = int(len(u_arr) - int(eligible_mask.sum()))
        if skipped > 0:
            u_arr = u_arr[eligible_mask]
            p_arr = p_arr[eligible_mask]

        n = len(u_arr)
        if n == 0:
            return NegativeSampleBatch(
                user_idx=np.empty(0, dtype=np.int32),
                pos_item_idx=np.empty(0, dtype=np.int32),
                neg_item_idx=np.empty(0, dtype=np.int32),
                skipped_no_candidate_count=skipped,
            )

        gen = rng if rng is not None else np.random.default_rng(self.seed + int(step_offset))

        # Vectorized draw + fast collision check over CSR slices
        drawn_pos = gen.integers(0, self.num_candidates, size=n, dtype=np.int32)
        for idx in range(n):
            u = int(u_arr[idx])
            excluded = self.indices[int(self.indptr[u]) : int(self.indptr[u + 1])]
            if _contains_scalar(excluded, int(drawn_pos[idx])):
                drawn_pos[idx] = self._sample_single_candidate_pos(u, gen)

        return NegativeSampleBatch(
            user_idx=np.ascontiguousarray(u_arr, dtype=np.int32),
            pos_item_idx=np.ascontiguousarray(p_arr, dtype=np.int32),
            neg_item_idx=np.ascontiguousarray(self.candidate_items[drawn_pos], dtype=np.int32),
            skipped_no_candidate_count=skipped,
        )
