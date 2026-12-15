from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from cinemind_ml.bpr_data import CompactBprDataset, SplitInteractionArrays
from cinemind_ml.bpr_model import BprMatrixFactorization

SEGMENT_ORDER: tuple[str, ...] = ("cold", "sparse", "medium", "established")


@dataclass(frozen=True)
class KMetricSummary:
    k: int
    precision: float
    recall: float
    ndcg: float
    hit_rate: float
    catalog_coverage: float


@dataclass(frozen=True)
class EvaluationResult:
    split_name: str
    evaluated_user_count: int
    skipped_users_no_eligible_positives: int
    total_eligible_relevant_items: int
    candidate_catalog_size: int
    metrics_by_k: dict[int, KMetricSummary]

    def get_metric(self, metric_name: str) -> float:
        """Resolves `<Metric>@<K>` such as `NDCG@10` or `Recall@20`."""
        if "@" not in metric_name:
            raise ValueError(f"Metric name must use '<Metric>@<K>' format, got {metric_name!r}.")
        prefix, raw_k = metric_name.split("@", 1)
        k = int(raw_k)
        summary = self.metrics_by_k.get(k)
        if summary is None:
            raise ValueError(f"Cutoff K={k} was not evaluated (available: {sorted(self.metrics_by_k)}).")

        normalized = prefix.strip().lower()
        mapping = {
            "precision": summary.precision,
            "recall": summary.recall,
            "ndcg": summary.ndcg,
            "hit_rate": summary.hit_rate,
            "hitrate": summary.hit_rate,
            "catalog_coverage": summary.catalog_coverage,
            "coverage": summary.catalog_coverage,
        }
        if normalized not in mapping:
            raise ValueError(f"Unsupported metric prefix {prefix!r}.")
        return mapping[normalized]


@dataclass(frozen=True)
class SegmentEvaluationSummary:
    segment_name: str
    definition: str
    total_validation_users: int
    validation_users_with_positives: int
    evaluated_user_count: int
    skipped_users_no_eligible_positives: int
    total_eligible_relevant_items: int
    distinct_recommended_items_by_k: dict[int, int]
    metrics_by_k: dict[int, KMetricSummary]


@dataclass(frozen=True)
class SegmentedEvaluationResult:
    overall: EvaluationResult
    total_split_users: int
    split_users_with_positives: int
    distinct_recommended_items_by_k: dict[int, int]
    batches_processed: int
    failed_batches: int
    max_score_matrix_shape: tuple[int, int]
    segments: dict[str, SegmentEvaluationSummary]


def _build_sorted_csr(
    num_users: int,
    user_indices: np.ndarray,
    item_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Builds compact deduplicated sorted CSR `(indptr: int64, indices: int32)` per user."""
    if len(user_indices) == 0:
        return np.zeros(num_users + 1, dtype=np.int64), np.empty(0, dtype=np.int32)

    order = np.lexsort((item_indices, user_indices))
    u_s = user_indices[order]
    i_s = item_indices[order]

    if len(u_s) > 1:
        is_unique = np.empty(len(u_s), dtype=np.bool_)
        is_unique[0] = True
        is_unique[1:] = (u_s[1:] != u_s[:-1]) | (i_s[1:] != i_s[:-1])
        u_s = u_s[is_unique]
        i_s = i_s[is_unique]

    counts = np.bincount(u_s, minlength=num_users).astype(np.int64)
    indptr = np.zeros(num_users + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return indptr, np.ascontiguousarray(i_s, dtype=np.int32)


def _map_items_to_candidate_positions(
    sorted_candidates: np.ndarray,
    user_indices: np.ndarray,
    item_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Filters `(user, item)` pairs to those present in `sorted_candidates`, returning candidate positions."""
    if len(user_indices) == 0 or len(sorted_candidates) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    m = len(sorted_candidates)
    pos = np.searchsorted(sorted_candidates, item_indices)
    valid = (pos < m) & (sorted_candidates[np.minimum(pos, m - 1)] == item_indices)
    return user_indices[valid].astype(np.int32), pos[valid].astype(np.int32)


def classify_user_train_segments(dataset: CompactBprDataset) -> np.ndarray:
    """
    Assigns mutually exclusive segment codes based strictly on each user's
    training-positive count:
      0 = cold (0 positives)
      1 = sparse (1-4 positives)
      2 = medium (5-19 positives)
      3 = established (>= 20 positives)
    """
    num_users = len(dataset.unique_user_ids)
    pos_counts = np.bincount(dataset.train_pos_user_idx, minlength=num_users)
    codes = np.zeros(num_users, dtype=np.int32)
    codes[(pos_counts >= 1) & (pos_counts <= 4)] = 1
    codes[(pos_counts >= 5) & (pos_counts <= 19)] = 2
    codes[pos_counts >= 20] = 3
    return codes


_SEGMENT_DEFINITIONS: dict[str, str] = {
    "cold": "0 training-positive interactions",
    "sparse": "1-4 training-positive interactions",
    "medium": "5-19 training-positive interactions",
    "established": ">= 20 training-positive interactions",
}


def _empty_metrics(clean_ks: tuple[int, ...]) -> dict[int, KMetricSummary]:
    return {
        k: KMetricSummary(k=k, precision=0.0, recall=0.0, ndcg=0.0, hit_rate=0.0, catalog_coverage=0.0)
        for k in clean_ks
    }


@torch.no_grad()
def _evaluate_topk_core(
    model: BprMatrixFactorization,
    dataset: CompactBprDataset,
    eval_split: SplitInteractionArrays,
    split_name: str,
    k_values: tuple[int, ...],
    user_batch_size: int,
    max_eval_users: int | None,
    eval_seed: int,
    mask_splits: tuple[SplitInteractionArrays, ...] | None = None,
) -> SegmentedEvaluationResult:
    if user_batch_size < 1:
        raise ValueError("user_batch_size must be >= 1.")
    clean_ks = tuple(sorted({int(k) for k in k_values}))
    if not clean_ks or clean_ks[0] < 1:
        raise ValueError("k_values must contain positive integers.")

    model.eval()
    device = model.device
    num_users = len(dataset.unique_user_ids)
    candidates = np.ascontiguousarray(np.sort(dataset.train_candidate_item_indices), dtype=np.int32)
    num_candidates = int(len(candidates))

    seg_codes = classify_user_train_segments(dataset)
    all_split_users = np.unique(eval_split.user_idx) if len(eval_split) > 0 else np.empty(0, dtype=np.int32)
    total_split_users = int(len(all_split_users))

    eval_pos_mask = eval_split.is_positive
    raw_eval_users = eval_split.user_idx[eval_pos_mask]
    raw_eval_items = eval_split.item_idx[eval_pos_mask]
    unique_eval_users_with_any_pos = np.unique(raw_eval_users) if len(raw_eval_users) > 0 else np.empty(0, dtype=np.int32)
    split_users_with_positives = int(len(unique_eval_users_with_any_pos))

    def _empty_segmented(skipped_count: int) -> SegmentedEvaluationResult:
        empty_segs = {}
        for seg_idx, seg_name in enumerate(SEGMENT_ORDER):
            val_u_seg = int((seg_codes[all_split_users] == seg_idx).sum()) if total_split_users > 0 else 0
            pos_u_seg = int((seg_codes[unique_eval_users_with_any_pos] == seg_idx).sum()) if split_users_with_positives > 0 else 0
            empty_segs[seg_name] = SegmentEvaluationSummary(
                segment_name=seg_name,
                definition=_SEGMENT_DEFINITIONS[seg_name],
                total_validation_users=val_u_seg,
                validation_users_with_positives=pos_u_seg,
                evaluated_user_count=0,
                skipped_users_no_eligible_positives=pos_u_seg,
                total_eligible_relevant_items=0,
                distinct_recommended_items_by_k={k: 0 for k in clean_ks},
                metrics_by_k=_empty_metrics(clean_ks),
            )
        return SegmentedEvaluationResult(
            overall=EvaluationResult(
                split_name=split_name,
                evaluated_user_count=0,
                skipped_users_no_eligible_positives=skipped_count,
                total_eligible_relevant_items=0,
                candidate_catalog_size=num_candidates,
                metrics_by_k=_empty_metrics(clean_ks),
            ),
            total_split_users=total_split_users,
            split_users_with_positives=split_users_with_positives,
            distinct_recommended_items_by_k={k: 0 for k in clean_ks},
            batches_processed=0,
            failed_batches=0,
            max_score_matrix_shape=(0, num_candidates),
            segments=empty_segs,
        )

    if num_candidates == 0 or len(eval_split) == 0:
        return _empty_segmented(split_users_with_positives)

    # 1. Observed interaction exclusion CSR across `mask_splits` (defaults strictly to train only)
    effective_mask_splits = (dataset.train,) if mask_splits is None else tuple(mask_splits)
    non_empty_masks = [s for s in effective_mask_splits if len(s) > 0]
    if non_empty_masks:
        mask_users_raw = (
            non_empty_masks[0].user_idx
            if len(non_empty_masks) == 1
            else np.concatenate([s.user_idx for s in non_empty_masks])
        )
        mask_items_raw = (
            non_empty_masks[0].item_idx
            if len(non_empty_masks) == 1
            else np.concatenate([s.item_idx for s in non_empty_masks])
        )
        tr_u, tr_c = _map_items_to_candidate_positions(candidates, mask_users_raw, mask_items_raw)
        train_indptr, train_cands = _build_sorted_csr(num_users, tr_u, tr_c)
    else:
        train_indptr = np.zeros(num_users + 1, dtype=np.int64)
        train_cands = np.empty(0, dtype=np.int32)

    # 2. Held-out positive targets mapped to candidate space
    ev_u, ev_c = _map_items_to_candidate_positions(candidates, raw_eval_users, raw_eval_items)
    eval_indptr, eval_cands = _build_sorted_csr(num_users, ev_u, ev_c)

    eligible_eval_users: list[int] = []
    filtered_eval_cands_by_user: dict[int, np.ndarray] = {}
    for uid_np in unique_eval_users_with_any_pos.tolist():
        u = int(uid_np)
        u_ev = eval_cands[int(eval_indptr[u]) : int(eval_indptr[u + 1])]
        if len(u_ev) == 0:
            continue
        u_tr = train_cands[int(train_indptr[u]) : int(train_indptr[u + 1])]
        if len(u_tr) > 0:
            keep = np.isin(u_ev, u_tr, assume_unique=True, invert=True)
            u_ev = u_ev[keep]
        if len(u_ev) > 0:
            eligible_eval_users.append(u)
            filtered_eval_cands_by_user[u] = u_ev

    skipped_no_eligible = int(split_users_with_positives - len(eligible_eval_users))
    if not eligible_eval_users:
        return _empty_segmented(skipped_no_eligible)

    eval_users_arr = np.array(eligible_eval_users, dtype=np.int32)
    if max_eval_users is not None and len(eval_users_arr) > max_eval_users:
        rng = np.random.default_rng(int(eval_seed))
        chosen = np.sort(rng.choice(len(eval_users_arr), size=max_eval_users, replace=False))
        eval_users_arr = eval_users_arr[chosen]

    k_max = min(max(clean_ks), num_candidates)
    cand_tensor = torch.as_tensor(candidates, dtype=torch.long, device=device)
    cand_emb = model.item_embeddings(cand_tensor)  # (M, D)
    cand_bias = model.item_bias(cand_tensor).squeeze(-1)  # (M,)

    # Overall accumulators
    prec_sums = {k: 0.0 for k in clean_ks}
    rec_sums = {k: 0.0 for k in clean_ks}
    ndcg_sums = {k: 0.0 for k in clean_ks}
    hit_sums = {k: 0.0 for k in clean_ks}
    recommended_union: dict[int, set[int]] = {k: set() for k in clean_ks}
    total_relevant_items = 0

    # Per-segment accumulators
    seg_eval_counts = [0, 0, 0, 0]
    seg_rel_counts = [0, 0, 0, 0]
    seg_prec = [{k: 0.0 for k in clean_ks} for _ in range(4)]
    seg_rec = [{k: 0.0 for k in clean_ks} for _ in range(4)]
    seg_ndcg = [{k: 0.0 for k in clean_ks} for _ in range(4)]
    seg_hit = [{k: 0.0 for k in clean_ks} for _ in range(4)]
    seg_union: list[dict[int, set[int]]] = [{k: set() for k in clean_ks} for _ in range(4)]

    discounts = np.array([1.0 / math.log2(r + 2) for r in range(k_max)], dtype=np.float64)
    batches_processed = 0
    failed_batches = 0
    max_batch_rows = 0

    for start in range(0, len(eval_users_arr), user_batch_size):
        batch_users = eval_users_arr[start : start + user_batch_size]
        b_len = int(len(batch_users))
        if b_len > max_batch_rows:
            max_batch_rows = b_len
        batches_processed += 1

        u_tensor = torch.as_tensor(batch_users, dtype=torch.long, device=device)
        u_emb = model.user_embeddings(u_tensor)  # (B, D)

        # (B, M) scores strictly for bounded user batch
        scores = u_emb @ cand_emb.T + cand_bias.unsqueeze(0)

        # Single vectorized batch mask over all observed train items in batch
        mask_row_parts: list[np.ndarray] = []
        mask_col_parts: list[np.ndarray] = []
        for row_i, uid_np in enumerate(batch_users.tolist()):
            u = int(uid_np)
            excl = train_cands[int(train_indptr[u]) : int(train_indptr[u + 1])]
            if len(excl) > 0:
                mask_row_parts.append(np.full(len(excl), row_i, dtype=np.int64))
                mask_col_parts.append(excl.astype(np.int64, copy=False))
        if mask_row_parts:
            r_t = torch.as_tensor(np.concatenate(mask_row_parts), dtype=torch.long, device=device)
            c_t = torch.as_tensor(np.concatenate(mask_col_parts), dtype=torch.long, device=device)
            scores[r_t, c_t] = float("-inf")

        # Deterministic tie-breaking: stable descending sort keeps lowest cand_pos first
        _, sorted_indices = torch.sort(scores, dim=1, descending=True, stable=True)
        topk_cand_pos = sorted_indices[:, :k_max].detach().to("cpu").numpy()

        for row_i, uid_np in enumerate(batch_users.tolist()):
            u = int(uid_np)
            seg_idx = int(seg_codes[u])
            rel_sorted = filtered_eval_cands_by_user[u]
            n_rel = int(len(rel_sorted))
            total_relevant_items += n_rel
            seg_eval_counts[seg_idx] += 1
            seg_rel_counts[seg_idx] += n_rel

            ranked = topk_cand_pos[row_i]
            pos_in_rel = np.searchsorted(rel_sorted, ranked)
            hits = (pos_in_rel < n_rel) & (
                rel_sorted[np.minimum(pos_in_rel, n_rel - 1)] == ranked
            )
            hit_floats = hits.astype(np.float64)

            for k in clean_ks:
                eff_k = min(k, num_candidates)
                k_hits = hit_floats[:eff_k]
                num_hits = float(k_hits.sum())

                p_val = num_hits / float(k)
                r_val = num_hits / float(n_rel)
                h_val = 1.0 if num_hits > 0.0 else 0.0
                dcg = float((k_hits * discounts[:eff_k]).sum())
                ideal_hits = min(eff_k, n_rel)
                idcg = float(discounts[:ideal_hits].sum())
                ndcg_val = (dcg / idcg) if idcg > 0.0 else 0.0

                prec_sums[k] += p_val
                rec_sums[k] += r_val
                hit_sums[k] += h_val
                ndcg_sums[k] += ndcg_val

                seg_prec[seg_idx][k] += p_val
                seg_rec[seg_idx][k] += r_val
                seg_hit[seg_idx][k] += h_val
                seg_ndcg[seg_idx][k] += ndcg_val

                for c_pos in ranked[:eff_k].tolist():
                    c_int = int(c_pos)
                    recommended_union[k].add(c_int)
                    seg_union[seg_idx][k].add(c_int)

    n_eval = int(len(eval_users_arr))
    overall_metrics = {
        k: KMetricSummary(
            k=k,
            precision=prec_sums[k] / n_eval,
            recall=rec_sums[k] / n_eval,
            ndcg=ndcg_sums[k] / n_eval,
            hit_rate=hit_sums[k] / n_eval,
            catalog_coverage=len(recommended_union[k]) / float(num_candidates),
        )
        for k in clean_ks
    }
    distinct_by_k = {k: len(recommended_union[k]) for k in clean_ks}

    segments_out: dict[str, SegmentEvaluationSummary] = {}
    for seg_idx, seg_name in enumerate(SEGMENT_ORDER):
        val_u_seg = int((seg_codes[all_split_users] == seg_idx).sum()) if total_split_users > 0 else 0
        pos_u_seg = int((seg_codes[unique_eval_users_with_any_pos] == seg_idx).sum()) if split_users_with_positives > 0 else 0
        s_eval = seg_eval_counts[seg_idx]
        s_skip = pos_u_seg - s_eval
        if s_eval > 0:
            s_metrics = {
                k: KMetricSummary(
                    k=k,
                    precision=seg_prec[seg_idx][k] / s_eval,
                    recall=seg_rec[seg_idx][k] / s_eval,
                    ndcg=seg_ndcg[seg_idx][k] / s_eval,
                    hit_rate=seg_hit[seg_idx][k] / s_eval,
                    catalog_coverage=len(seg_union[seg_idx][k]) / float(num_candidates),
                )
                for k in clean_ks
            }
        else:
            s_metrics = _empty_metrics(clean_ks)

        segments_out[seg_name] = SegmentEvaluationSummary(
            segment_name=seg_name,
            definition=_SEGMENT_DEFINITIONS[seg_name],
            total_validation_users=val_u_seg,
            validation_users_with_positives=pos_u_seg,
            evaluated_user_count=s_eval,
            skipped_users_no_eligible_positives=s_skip,
            total_eligible_relevant_items=seg_rel_counts[seg_idx],
            distinct_recommended_items_by_k={k: len(seg_union[seg_idx][k]) for k in clean_ks},
            metrics_by_k=s_metrics,
        )

    overall_res = EvaluationResult(
        split_name=split_name,
        evaluated_user_count=n_eval,
        skipped_users_no_eligible_positives=skipped_no_eligible,
        total_eligible_relevant_items=total_relevant_items,
        candidate_catalog_size=num_candidates,
        metrics_by_k=overall_metrics,
    )
    return SegmentedEvaluationResult(
        overall=overall_res,
        total_split_users=total_split_users,
        split_users_with_positives=split_users_with_positives,
        distinct_recommended_items_by_k=distinct_by_k,
        batches_processed=batches_processed,
        failed_batches=failed_batches,
        max_score_matrix_shape=(max_batch_rows, num_candidates),
        segments=segments_out,
    )


@torch.no_grad()
def evaluate_topk_on_split(
    model: BprMatrixFactorization,
    dataset: CompactBprDataset,
    eval_split: SplitInteractionArrays,
    split_name: str = "validation",
    k_values: tuple[int, ...] = (10, 20),
    user_batch_size: int = 256,
    max_eval_users: int | None = None,
    eval_seed: int = 42,
    mask_splits: tuple[SplitInteractionArrays, ...] | None = None,
) -> EvaluationResult:
    """
    Batched, memory-efficient top-K ranking evaluation on held-out positives.
    """
    return _evaluate_topk_core(
        model=model,
        dataset=dataset,
        eval_split=eval_split,
        split_name=split_name,
        k_values=k_values,
        user_batch_size=user_batch_size,
        max_eval_users=max_eval_users,
        eval_seed=eval_seed,
        mask_splits=mask_splits,
    ).overall


@torch.no_grad()
def evaluate_topk_segmented_on_split(
    model: BprMatrixFactorization,
    dataset: CompactBprDataset,
    eval_split: SplitInteractionArrays,
    split_name: str = "validation",
    k_values: tuple[int, ...] = (10,),
    user_batch_size: int = 256,
    max_eval_users: int | None = None,
    eval_seed: int = 42,
    mask_splits: tuple[SplitInteractionArrays, ...] | None = None,
) -> SegmentedEvaluationResult:
    """
    Full/segmented top-K validation evaluation reporting both overall metrics and
    mutually exclusive user training-positive density segments (cold, sparse, medium, established).
    """
    return _evaluate_topk_core(
        model=model,
        dataset=dataset,
        eval_split=eval_split,
        split_name=split_name,
        k_values=k_values,
        user_batch_size=user_batch_size,
        max_eval_users=max_eval_users,
        eval_seed=eval_seed,
        mask_splits=mask_splits,
    )
