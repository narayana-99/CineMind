from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cinemind_ml.bpr_data import (
    CompactBprDataset,
    SplitInteractionArrays,
    load_bpr_dataset_from_npz,
)
from cinemind_ml.bpr_eval import evaluate_topk_on_split, evaluate_topk_segmented_on_split
from cinemind_ml.bpr_model import BprMatrixFactorization, BprModelConfig
from cinemind_ml.bpr_sampler import BprNegativeSampler
from cinemind_ml.bpr_train import (
    BprTrainingConfig,
    load_training_checkpoint,
    save_training_checkpoint,
    train_bpr_model,
)


def _make_learnable_synthetic_dataset(tmp_path: Path) -> CompactBprDataset:
    """
    Creates a tiny clean learnable synthetic collaborative dataset:
      - 6 users, 8 items (items 1..8)
      - Cluster A users (1, 2, 3) like items [1, 2, 3] (val [4]), dislike [5, 6]
      - Cluster B users (4, 5, 6) like items [5, 6, 7] (val [8]), dislike [1, 2]
      - Test items held out separately to ensure validation ignores test completely.
    """
    train_rows = [
        # Cluster A positives + below-threshold dislikes
        (1, 1, True), (1, 2, True), (1, 3, True), (1, 5, False),
        (2, 1, True), (2, 2, True), (2, 3, True), (2, 6, False),
        (3, 1, True), (3, 2, True), (3, 5, False),
        # Cluster B positives + below-threshold dislikes
        (4, 5, True), (4, 6, True), (4, 7, True), (4, 1, False),
        (5, 5, True), (5, 6, True), (5, 7, True), (5, 2, False),
        (6, 5, True), (6, 6, True), (6, 1, False),
    ]
    val_rows = [
        (1, 4, True),
        (2, 4, True),
        (3, 3, True),
        (4, 8, True),
        (5, 8, True),
        (6, 7, True),
    ]
    test_rows = [
        (1, 8, True),
        (4, 4, True),
    ]

    npz_path = tmp_path / "learnable_splits.npz"
    np.savez(
        npz_path,
        train_user_id=np.array([r[0] for r in train_rows], dtype=np.int32),
        train_tmdb_id=np.array([r[1] for r in train_rows], dtype=np.int32),
        train_is_positive=np.array([r[2] for r in train_rows], dtype=np.bool_),
        val_user_id=np.array([r[0] for r in val_rows], dtype=np.int32),
        val_tmdb_id=np.array([r[1] for r in val_rows], dtype=np.int32),
        val_is_positive=np.array([r[2] for r in val_rows], dtype=np.bool_),
        test_user_id=np.array([r[0] for r in test_rows], dtype=np.int32),
        test_tmdb_id=np.array([r[1] for r in test_rows], dtype=np.int32),
        test_is_positive=np.array([r[2] for r in test_rows], dtype=np.bool_),
    )
    return load_bpr_dataset_from_npz(npz_path)


def test_training_config_validation() -> None:
    cfg = BprTrainingConfig(embedding_dim=32, batch_size=1024)
    assert cfg.embedding_dim == 32
    assert cfg.batch_size == 1024

    with pytest.raises(ValueError, match="embedding_dim"):
        BprTrainingConfig(embedding_dim=128)
    with pytest.raises(ValueError, match="enforce_benchmark_grid"):
        BprTrainingConfig(embedding_dim=64, batch_size=512)
    with pytest.raises(ValueError, match="learning_rate"):
        BprTrainingConfig(learning_rate=0.0)
    with pytest.raises(ValueError, match="l2_reg"):
        BprTrainingConfig(l2_reg=-0.1)
    with pytest.raises(ValueError, match="early_stopping_patience"):
        BprTrainingConfig(early_stopping_patience=0)
    with pytest.raises(ValueError, match="monitor_metric"):
        BprTrainingConfig(k_values=(10,), monitor_metric="NDCG@20")


@pytest.mark.parametrize("embedding_dim", [32, 64])
def test_training_loop_determinism_finite_loss_and_updates_cpu(
    tmp_path: Path, embedding_dim: int
) -> None:
    ds = _make_learnable_synthetic_dataset(tmp_path)
    sampler = BprNegativeSampler.from_dataset(ds, seed=42)

    cfg = BprTrainingConfig(
        embedding_dim=embedding_dim,
        batch_size=4,
        enforce_benchmark_grid=False,
        learning_rate=5e-2,
        l2_reg=1e-4,
        epochs=4,
        num_negatives=2,
        seed=42,
        device="cpu",
        k_values=(2, 4),
        monitor_metric="NDCG@4",
        eval_user_batch_size=2,
    )

    run_a = train_bpr_model(ds, sampler, cfg)
    run_b = train_bpr_model(ds, sampler, cfg)

    assert run_a.epochs_completed == 4
    assert all(math.isfinite(ep.mean_total_loss) for ep in run_a.epoch_history)
    assert run_a.epoch_history[0].telemetry.device == "cpu"
    assert run_a.epoch_history[0].telemetry.peak_cuda_allocated_mb is None
    assert run_a.epoch_history[0].telemetry.host_interaction_arrays_mb >= 0.0

    # Strict seed determinism
    assert torch.equal(
        run_a.model.item_embeddings.weight, run_b.model.item_embeddings.weight
    )
    assert torch.equal(
        run_a.model.user_embeddings.weight, run_b.model.user_embeddings.weight
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_training_loop_cuda_execution_and_telemetry(tmp_path: Path) -> None:
    ds = _make_learnable_synthetic_dataset(tmp_path)
    sampler = BprNegativeSampler.from_dataset(ds, seed=99)

    cfg = BprTrainingConfig(
        embedding_dim=32,
        batch_size=1024,
        learning_rate=1e-2,
        epochs=3,
        seed=99,
        device="cuda",
        k_values=(2, 4),
        monitor_metric="NDCG@4",
        eval_user_batch_size=2,
    )
    run = train_bpr_model(ds, sampler, cfg)
    assert run.epochs_completed == 3
    ep0 = run.epoch_history[0]
    assert ep0.telemetry.device == "cuda"
    assert ep0.telemetry.peak_cuda_allocated_mb is not None
    assert ep0.telemetry.peak_cuda_reserved_mb is not None
    assert torch.isfinite(run.model.item_embeddings.weight).all()


def test_exact_topk_metrics_tie_breaking_coverage_and_exclusions() -> None:
    """
    Constructs exact scores to verify Precision@K, Recall@K, NDCG@K, HitRate@K,
    CatalogCoverage@K, train-history masking, test isolation, and deterministic tie-breaking.
    """
    # 2 users, 5 train candidate items [0, 1, 2, 3, 4]
    ds = CompactBprDataset(
        unique_user_ids=np.array([1, 2], dtype=np.int32),
        unique_tmdb_ids=np.array([10, 20, 30, 40, 50], dtype=np.int32),
        train=SplitInteractionArrays(
            user_idx=np.array([0, 0, 1], dtype=np.int32),
            item_idx=np.array([0, 4, 0], dtype=np.int32),  # u0 saw 0(+), 4(dislike); u1 saw 0(+)
            is_positive=np.array([True, False, True], dtype=np.bool_),
        ),
        val=SplitInteractionArrays(
            user_idx=np.array([0, 0, 1], dtype=np.int32),
            item_idx=np.array([2, 3, 4], dtype=np.int32),  # u0 relevant={2,3}; u1 relevant={4}
            is_positive=np.array([True, True, True], dtype=np.bool_),
        ),
        test=SplitInteractionArrays(
            # Test interaction (u1, 1) must NOT mask item 1 during validation!
            user_idx=np.array([1], dtype=np.int32),
            item_idx=np.array([1], dtype=np.int32),
            is_positive=np.array([True], dtype=np.bool_),
        ),
        train_pos_user_idx=np.array([0, 1], dtype=np.int32),
        train_pos_item_idx=np.array([0, 0], dtype=np.int32),
        train_candidate_item_indices=np.array([0, 1, 2, 3, 4], dtype=np.int32),
    )

    model = BprMatrixFactorization(
        BprModelConfig(num_users=2, num_items=5, embedding_dim=32, device="cpu")
    )
    with torch.no_grad():
        model.user_embeddings.weight.zero_()
        model.item_embeddings.weight.zero_()
        model.item_bias.weight.zero_()
        # Both users share zero user embedding -> score comes strictly from item_bias:
        # item 0: +100.0 (masked by train for BOTH users!), item 1: +5.0, item 2: +2.0, item 3: +2.0 (tie with 2!), item 4: +1.0 (masked for u0, relevant for u1)
        model.item_bias.weight[:, 0] = torch.tensor([100.0, 5.0, 2.0, 2.0, 1.0])

    # Evaluated with batch_size=1 to test batched user processing without dense matrix
    ev = evaluate_topk_on_split(
        model, ds, ds.val, k_values=(2, 3), user_batch_size=1
    )

    assert ev.evaluated_user_count == 2
    assert ev.skipped_users_no_eligible_positives == 0
    assert ev.total_eligible_relevant_items == 3

    # Rankings after masking train history:
    # u0: item 0 & 4 masked -> [1 (5.0), 2 (2.0, tie-break before 3), 3 (2.0)]. Note 1 not masked by test!
    #   At K=2: recs=[1, 2], hits=[0, 1] -> P@2=0.5, R@2=0.5, HR@2=1.0
    #   DCG@2 = 1/log2(3), IDCG@2 = 1/log2(2) + 1/log2(3) -> NDCG@2
    # u1: item 0 masked (test item 1 NOT masked!) -> [1 (5.0), 2 (2.0), 3 (2.0), 4 (1.0)]
    #   At K=2: recs=[1, 2], hits=[0, 0] -> P@2=0, R@2=0, HR@2=0, NDCG@2=0
    m2 = ev.metrics_by_k[2]
    expected_u0_ndcg2 = (1.0 / math.log2(3)) / (1.0 / math.log2(2) + 1.0 / math.log2(3))
    assert m2.precision == pytest.approx(0.25)
    assert m2.recall == pytest.approx(0.25)
    assert m2.hit_rate == pytest.approx(0.5)
    assert m2.ndcg == pytest.approx(expected_u0_ndcg2 / 2.0)
    # Distinct recommended items across both users at K=2: {1, 2} out of 5 = 0.4
    assert m2.catalog_coverage == pytest.approx(2.0 / 5.0)

    # Confirm deterministic tie-breaking chose item 2 before item 3 at K=2 for u1 too (coverage 2/5, not 3/5)
    m3 = ev.metrics_by_k[3]
    # At K=3 u0 gets [1, 2, 3] (both hits!), u1 gets [1, 2, 3] -> union = {1, 2, 3} -> 3/5 = 0.6
    assert m3.catalog_coverage == pytest.approx(3.0 / 5.0)


def test_sparse_or_empty_validation_handled_explicitly(tmp_path: Path) -> None:
    ds = _make_learnable_synthetic_dataset(tmp_path)
    model = BprMatrixFactorization(BprModelConfig(num_users=6, num_items=8, embedding_dim=32, device="cpu"))

    empty_val = SplitInteractionArrays(
        user_idx=np.empty(0, dtype=np.int32),
        item_idx=np.empty(0, dtype=np.int32),
        is_positive=np.empty(0, dtype=np.bool_),
    )
    ev = evaluate_topk_on_split(model, ds, empty_val, k_values=(5,))
    assert ev.evaluated_user_count == 0
    assert ev.metrics_by_k[5].ndcg == 0.0

    # Validation split with only negative/below-threshold interactions yields 0 evaluated users
    neg_only_val = SplitInteractionArrays(
        user_idx=np.array([0], dtype=np.int32),
        item_idx=np.array([3], dtype=np.int32),
        is_positive=np.array([False], dtype=np.bool_),
    )
    ev2 = evaluate_topk_on_split(model, ds, neg_only_val, k_values=(5,))
    assert ev2.evaluated_user_count == 0

    # Validation item missing from training catalog is excluded cleanly
    unseen_item_val = SplitInteractionArrays(
        user_idx=np.array([0], dtype=np.int32),
        item_idx=np.array([99], dtype=np.int32),  # not in train_candidate_item_indices
        is_positive=np.array([True], dtype=np.bool_),
    )
    ev3 = evaluate_topk_on_split(model, ds, unseen_item_val, k_values=(5,))
    assert ev3.evaluated_user_count == 0
    assert ev3.skipped_users_no_eligible_positives == 1


def test_early_stopping_and_best_state_restoration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = _make_learnable_synthetic_dataset(tmp_path)
    sampler = BprNegativeSampler.from_dataset(ds, seed=11)

    # Simulated validation sequence: peaks at epoch 2 (0.80), then drops at epochs 3 and 4 -> early stops at epoch 4
    from cinemind_ml import bpr_train
    from cinemind_ml.bpr_eval import EvaluationResult, KMetricSummary

    scores_seq = iter([0.40, 0.80, 0.60, 0.50, 0.30])
    captured_weights: dict[int, torch.Tensor] = {}

    def _fake_eval(model, dataset, eval_split, **kwargs):
        ep = len(captured_weights) + 1
        captured_weights[ep] = model.item_embeddings.weight.detach().cpu().clone()
        s = next(scores_seq)
        return EvaluationResult(
            split_name="validation",
            evaluated_user_count=6,
            skipped_users_no_eligible_positives=0,
            total_eligible_relevant_items=6,
            candidate_catalog_size=8,
            metrics_by_k={4: KMetricSummary(4, s, s, s, s, s)},
        )

    monkeypatch.setattr(bpr_train, "evaluate_topk_on_split", _fake_eval)

    cfg = BprTrainingConfig(
        embedding_dim=32,
        batch_size=4,
        enforce_benchmark_grid=False,
        learning_rate=1e-2,
        epochs=6,
        seed=11,
        device="cpu",
        early_stopping_patience=2,
        k_values=(4,),
        monitor_metric="NDCG@4",
    )
    res = train_bpr_model(ds, sampler, cfg)
    assert res.stopped_early is True
    assert res.epochs_completed == 4
    assert res.best_epoch == 2
    assert res.best_monitored_score == pytest.approx(0.80)
    # Returned model weights must match epoch 2 (best), NOT epoch 4 (final)
    assert torch.equal(res.model.item_embeddings.weight.cpu(), captured_weights[2])
    assert not torch.equal(res.model.item_embeddings.weight.cpu(), captured_weights[4])


def test_checkpoint_save_validation_and_exact_resume(tmp_path: Path) -> None:
    ds = _make_learnable_synthetic_dataset(tmp_path)
    sampler = BprNegativeSampler.from_dataset(ds, seed=7)
    ckpt_dir = tmp_path / "ckpts"

    cfg_full = BprTrainingConfig(
        embedding_dim=32,
        batch_size=4,
        enforce_benchmark_grid=False,
        learning_rate=2e-2,
        epochs=4,
        seed=7,
        device="cpu",
        k_values=(4,),
        monitor_metric="NDCG@4",
        eval_user_batch_size=2,
        checkpoint_dir=ckpt_dir,
        save_every_epoch=True,
    )
    full_run = train_bpr_model(ds, sampler, cfg_full)
    assert (ckpt_dir / "epoch_2.pt").is_file()
    assert (ckpt_dir / "last.pt").is_file()
    assert (ckpt_dir / "best.pt").is_file()

    # Incompatible embedding dim / user count rejected cleanly
    with pytest.raises(ValueError, match="embedding_dim"):
        load_training_checkpoint(ckpt_dir / "epoch_2.pt", 6, 8, expected_embedding_dim=64)
    with pytest.raises(ValueError, match="shape"):
        load_training_checkpoint(ckpt_dir / "epoch_2.pt", 99, 8, expected_embedding_dim=32)

    # Resuming from epoch_2 and running through epoch 4 produces identical final weights
    resumed_run = train_bpr_model(
        ds,
        sampler,
        BprTrainingConfig(
            embedding_dim=32,
            batch_size=4,
            enforce_benchmark_grid=False,
            learning_rate=2e-2,
            epochs=4,
            seed=7,
            device="cpu",
            k_values=(4,),
            monitor_metric="NDCG@4",
            eval_user_batch_size=2,
        ),
        resume_from_checkpoint=ckpt_dir / "epoch_2.pt",
    )
    assert resumed_run.epochs_completed == 4
    assert torch.allclose(
        full_run.model.item_embeddings.weight,
        resumed_run.model.item_embeddings.weight,
    )
    assert torch.allclose(
        full_run.model.user_embeddings.weight,
        resumed_run.model.user_embeddings.weight,
    )

    # Atomic save rejects bad checkpoint payload on reload
    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"checkpoint_format": "unknown_v0"}, bad_ckpt)
    with pytest.raises(ValueError, match="Unsupported checkpoint format"):
        load_training_checkpoint(bad_ckpt, 6, 8, expected_embedding_dim=32)

    # Interruption via should_stop saves last checkpoint cleanly without crash
    stop_calls = {"count": 0}

    def _stop_after_one() -> bool:
        stop_calls["count"] += 1
        return stop_calls["count"] > 2

    ckpt_int_dir = tmp_path / "int_ckpts"
    int_run = train_bpr_model(
        ds,
        sampler,
        BprTrainingConfig(
            embedding_dim=32,
            batch_size=4,
            enforce_benchmark_grid=False,
            epochs=5,
            seed=7,
            device="cpu",
            k_values=(4,),
            monitor_metric="NDCG@4",
            checkpoint_dir=ckpt_int_dir,
        ),
        should_stop=_stop_after_one,
    )
    assert int_run.interrupted is True
    assert (ckpt_int_dir / "last.pt").is_file()
    # Direct save helper writes atomically with zero lingering .tmp files
    manual_ckpt = tmp_path / "manual.pt"
    save_training_checkpoint(
        manual_ckpt,
        int_run.model,
        int_run.model.create_adam_optimizer(),
        int_run.config,
        epoch=0,
        best_epoch=None,
        best_monitored_score=None,
        best_model_state_dict=None,
        best_validation_result=None,
        epochs_without_improvement=0,
        epoch_history=[],
    )
    assert manual_ckpt.is_file()
    assert not any(tmp_path.glob("manual.pt.tmp.*"))


def test_segmented_evaluation_matches_overall_and_handles_empty_segments(tmp_path: Path) -> None:
    ds = _make_learnable_synthetic_dataset(tmp_path)
    model = BprMatrixFactorization(BprModelConfig(num_users=6, num_items=8, embedding_dim=32, device="cpu"))

    plain = evaluate_topk_on_split(model, ds, ds.val, k_values=(4,), user_batch_size=2)
    segmented = evaluate_topk_segmented_on_split(model, ds, ds.val, k_values=(4,), user_batch_size=2)

    assert segmented.overall == plain
    assert segmented.failed_batches == 0
    assert segmented.batches_processed == 1
    assert segmented.max_score_matrix_shape[0] <= 2
    assert segmented.segments["cold"].evaluated_user_count == 0
    assert segmented.segments["sparse"].evaluated_user_count == 2
    assert segmented.segments["sparse"].skipped_users_no_eligible_positives == 4
    assert segmented.segments["medium"].evaluated_user_count == 0
    assert segmented.segments["established"].evaluated_user_count == 0
    assert segmented.segments["sparse"].metrics_by_k[4] == plain.metrics_by_k[4]


def test_test_evaluation_masks_train_and_val_while_validation_masks_train_only() -> None:
    """
    Step 9A regression test verifying all masking rules:
      - Training catalog remains strictly training-eligible items.
      - Validation eval (`mask_splits=None`) masks ONLY train history (positives & <3.5).
      - Test eval (`mask_splits=(ds.train, ds.val)`) masks BOTH train and val histories
        (including positives and below-threshold <3.5 interactions in both splits).
      - Test positives remain eligible as targets.
      - Evaluation does not mutate any model parameters.
    """
    # 1 user (0), 6 training catalog items (0..5)
    # train: item 0 (+), item 1 (<3.5 dislike)
    # val:   item 2 (+), item 3 (<3.5 dislike)
    # test:  item 4 (+), item 5 (<3.5 dislike)
    ds = CompactBprDataset(
        unique_user_ids=np.array([101], dtype=np.int32),
        unique_tmdb_ids=np.array([10, 20, 30, 40, 50, 60], dtype=np.int32),
        train=SplitInteractionArrays(
            user_idx=np.array([0, 0], dtype=np.int32),
            item_idx=np.array([0, 1], dtype=np.int32),
            is_positive=np.array([True, False], dtype=np.bool_),
        ),
        val=SplitInteractionArrays(
            user_idx=np.array([0, 0], dtype=np.int32),
            item_idx=np.array([2, 3], dtype=np.int32),
            is_positive=np.array([True, False], dtype=np.bool_),
        ),
        test=SplitInteractionArrays(
            user_idx=np.array([0, 0], dtype=np.int32),
            item_idx=np.array([4, 5], dtype=np.int32),
            is_positive=np.array([True, False], dtype=np.bool_),
        ),
        train_pos_user_idx=np.array([0], dtype=np.int32),
        train_pos_item_idx=np.array([0], dtype=np.int32),
        train_candidate_item_indices=np.array([0, 1, 2, 3, 4, 5], dtype=np.int32),
    )

    model = BprMatrixFactorization(BprModelConfig(num_users=1, num_items=6, embedding_dim=32, device="cpu"))
    with torch.no_grad():
        model.user_embeddings.weight.zero_()
        model.item_embeddings.weight.zero_()
        # Bias scores strictly order: train (0:100, 1:90) > val (2:80, 3:70) > test_neg (5:10) > test_pos (4:50)
        # Wait: make item 4 (+50) beat item 5 (+10) so masking val (items 2 & 3) promotes item 4 to rank 1!
        model.item_bias.weight[:, 0] = torch.tensor([100.0, 90.0, 80.0, 70.0, 50.0, 10.0])

    weights_before = {k: v.clone() for k, v in model.state_dict().items()}
    catalog_before = ds.train_candidate_item_indices.copy()

    # 1. Validation eval (`mask_splits=None`) masks train (0, 1) ONLY, NOT val (2, 3) -> val target 2 is Rank 1!
    val_res = evaluate_topk_on_split(model, ds, ds.val, split_name="validation", k_values=(1, 2))
    assert val_res.candidate_catalog_size == 6
    assert val_res.metrics_by_k[1].hit_rate == pytest.approx(1.0)
    assert val_res.metrics_by_k[1].ndcg == pytest.approx(1.0)

    # 2. Unmasked test (`mask_splits=None`) sees val items (2:80, 3:70) steal top-2 before test target (4:50)
    test_train_only = evaluate_topk_on_split(model, ds, ds.test, split_name="test", k_values=(1, 2))
    assert test_train_only.metrics_by_k[1].hit_rate == pytest.approx(0.0)
    assert test_train_only.metrics_by_k[2].hit_rate == pytest.approx(0.0)

    # 3. Corrected masked test (`mask_splits=(ds.train, ds.val)`) masks BOTH train (0, 1) AND val (2, 3)!
    # Remaining unmasked candidate items are [4 (score 50.0), 5 (score 10.0)] -> test positive 4 hits Rank 1!
    test_masked = evaluate_topk_segmented_on_split(
        model,
        ds,
        ds.test,
        split_name="test",
        k_values=(1, 2),
        mask_splits=(ds.train, ds.val),
    )
    assert test_masked.overall.evaluated_user_count == 1
    assert test_masked.overall.candidate_catalog_size == 6
    assert test_masked.overall.metrics_by_k[1].hit_rate == pytest.approx(1.0)
    assert test_masked.overall.metrics_by_k[1].ndcg == pytest.approx(1.0)
    assert test_masked.overall.metrics_by_k[2].precision == pytest.approx(0.5)

    # 4. Candidate catalog and all model parameters remain completely unchanged
    assert np.array_equal(ds.train_candidate_item_indices, catalog_before)
    for key, orig_tensor in weights_before.items():
        assert torch.equal(model.state_dict()[key], orig_tensor)


