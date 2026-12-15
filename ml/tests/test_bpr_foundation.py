from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cinemind_ml.bpr_data import load_bpr_dataset_from_npz
from cinemind_ml.bpr_model import (
    BprMatrixFactorization,
    BprModelConfig,
    resolve_torch_device,
)
from cinemind_ml.bpr_sampler import BprNegativeSampler


def _write_synthetic_splits_npz(npz_path: Path) -> Path:
    """
    Synthetic 4-user, 6-item (raw TMDB IDs 100..600) split fixture:
      - User 10: positives [100, 200], explicit dislike (<3.5) [300], val [400], test [500]
                 -> ONLY eligible negative in train items is 600 (if 600 is in train).
      - User 20: positives [100, 300, 600], val [200] -> eligible negatives: 400, 500
      - User 30: interacted with EVERY candidate train item [100,200,300,400,500,600] across
                 positives and dislikes -> 0 eligible negative candidates!
      - User 40: positives [400, 500], dislike [100], test [200] -> eligible negatives: 300, 600
    """
    train_u = np.array([10, 10, 10, 20, 20, 20, 30, 30, 30, 30, 30, 30, 40, 40, 40], dtype=np.int32)
    train_i = np.array([100, 200, 300, 100, 300, 600, 100, 200, 300, 400, 500, 600, 400, 500, 100], dtype=np.int32)
    train_r = np.array([4.5, 4.0, 2.0, 4.0, 5.0, 3.5, 4.5, 4.0, 2.5, 1.5, 4.0, 5.0, 4.5, 4.0, 1.0], dtype=np.float32)
    train_t = np.arange(100, 100 + len(train_u), dtype=np.int64)
    train_p = np.array([True, True, False, True, True, True, True, True, False, False, True, True, True, True, False], dtype=np.bool_)

    val_u = np.array([10, 20], dtype=np.int32)
    val_i = np.array([400, 200], dtype=np.int32)
    val_r = np.array([4.5, 4.0], dtype=np.float32)
    val_t = np.array([500, 501], dtype=np.int64)
    val_p = np.array([True, True], dtype=np.bool_)

    test_u = np.array([10, 40], dtype=np.int32)
    test_i = np.array([500, 200], dtype=np.int32)
    test_r = np.array([4.0, 4.5], dtype=np.float32)
    test_t = np.array([900, 901], dtype=np.int64)
    test_p = np.array([True, True], dtype=np.bool_)

    np.savez(
        npz_path,
        train_user_id=train_u,
        train_tmdb_id=train_i,
        train_rating=train_r,
        train_timestamp=train_t,
        train_is_positive=train_p,
        val_user_id=val_u,
        val_tmdb_id=val_i,
        val_rating=val_r,
        val_timestamp=val_t,
        val_is_positive=val_p,
        test_user_id=test_u,
        test_tmdb_id=test_i,
        test_rating=test_r,
        test_timestamp=test_t,
        test_is_positive=test_p,
    )
    return npz_path


@pytest.mark.parametrize("embedding_dim", [32, 64])
def test_bpr_model_score_loss_gradient_and_deterministic_init(embedding_dim: int) -> None:
    cfg_a = BprModelConfig(
        num_users=5,
        num_items=8,
        embedding_dim=embedding_dim,
        l2_reg=1e-4,
        learning_rate=1e-2,
        seed=123,
        device="cpu",
    )
    model_a = BprMatrixFactorization(cfg_a)
    model_b = BprMatrixFactorization(cfg_a)

    assert torch.equal(model_a.user_embeddings.weight, model_b.user_embeddings.weight)
    assert torch.equal(model_a.item_embeddings.weight, model_b.item_embeddings.weight)
    assert torch.equal(model_a.item_bias.weight, model_b.item_bias.weight)

    # Set known parameters to check exact score + logsigmoid loss formula
    with torch.no_grad():
        model_a.user_embeddings.weight.zero_()
        model_a.item_embeddings.weight.zero_()
        model_a.item_bias.weight.zero_()
        model_a.user_embeddings.weight[0, 0] = 2.0
        model_a.item_embeddings.weight[1, 0] = 1.5
        model_a.item_bias.weight[1, 0] = 0.5  # pos score = 3.0 + 0.5 = 3.5
        model_a.item_embeddings.weight[2, 0] = -0.5
        model_a.item_bias.weight[2, 0] = 0.25  # neg score = -1.0 + 0.25 = -0.75

    u = torch.tensor([0], dtype=torch.long)
    p = torch.tensor([1], dtype=torch.long)
    n = torch.tensor([2], dtype=torch.long)

    pos_s, neg_s = model_a(u, p, n)
    assert pos_s.item() == pytest.approx(3.5)
    assert neg_s.item() == pytest.approx(-0.75)

    total_loss, rank_loss, reg_loss = model_a.compute_bpr_loss(u, p, n, l2_reg=0.0)
    expected_rank = -math.log(1.0 / (1.0 + math.exp(-(3.5 - (-0.75)))))
    assert rank_loss.item() == pytest.approx(expected_rank, abs=1e-6)
    assert reg_loss.item() == pytest.approx(0.0)
    assert total_loss.item() == pytest.approx(expected_rank, abs=1e-6)

    # Gradient update step decreases pairwise loss cleanly
    opt = model_a.create_adam_optimizer()
    loss_before, _, _ = model_a.compute_bpr_loss(u, p, n)
    opt.zero_grad()
    loss_before.backward()
    assert model_a.user_embeddings.weight.grad is not None
    assert model_a.item_embeddings.weight.grad is not None
    assert model_a.item_bias.weight.grad is not None
    opt.step()

    loss_after, _, _ = model_a.compute_bpr_loss(u, p, n)
    assert loss_after.item() < loss_before.item()

    # Artifact compatibility check: (num_items, embedding_dim + 1) float32_le
    exported = model_a.export_item_factors_float32_le()
    assert exported.shape == (8, embedding_dim + 1)
    assert exported.dtype == np.dtype("<f4")
    assert np.all(np.isfinite(exported))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_bpr_model_cuda_execution_and_cpu_parity() -> None:
    cfg_cpu = BprModelConfig(num_users=10, num_items=16, embedding_dim=64, seed=77, device="cpu")
    cfg_gpu = BprModelConfig(num_users=10, num_items=16, embedding_dim=64, seed=77, device="cuda")

    assert resolve_torch_device("cuda").type == "cuda"
    m_cpu = BprMatrixFactorization(cfg_cpu)
    m_gpu = BprMatrixFactorization(cfg_gpu)

    # Identical deterministic initial weights between CPU and CUDA
    assert torch.allclose(m_cpu.user_embeddings.weight, m_gpu.user_embeddings.weight.cpu())

    u = torch.tensor([0, 1, 2], dtype=torch.long)
    p = torch.tensor([3, 4, 5], dtype=torch.long)
    n = torch.tensor([6, 7, 8], dtype=torch.long)

    l_cpu, _, _ = m_cpu.compute_bpr_loss(u, p, n)
    l_gpu, _, _ = m_gpu.compute_bpr_loss(u.cuda(), p.cuda(), n.cuda())
    torch.cuda.synchronize()
    assert l_gpu.cpu().item() == pytest.approx(l_cpu.item(), abs=1e-6)

    opt = m_gpu.create_adam_optimizer()
    opt.zero_grad()
    l_gpu.backward()
    opt.step()
    torch.cuda.synchronize()
    assert torch.isfinite(m_gpu.item_embeddings.weight).all()


def test_compact_data_loader_integrity_and_separation(tmp_path: Path) -> None:
    npz_path = _write_synthetic_splits_npz(tmp_path / "splits.npz")
    ds = load_bpr_dataset_from_npz(npz_path)

    stats = ds.stats
    assert stats.user_count == 4
    assert stats.item_count == 6
    assert stats.train_interaction_count == 15
    assert stats.train_positive_count == 11
    assert stats.train_below_threshold_count == 4
    assert stats.val_interaction_count == 2
    assert stats.test_interaction_count == 2
    assert stats.estimated_memory_bytes > 0
    assert stats.dtypes["split_user_idx"] == "int32"

    # Batches contain ONLY training positives (11 total) and exclude below-threshold interactions
    batches_a = list(ds.iter_positive_batches(batch_size=4, seed=99, epoch=0, shuffle=True))
    batches_b = list(ds.iter_positive_batches(batch_size=4, seed=99, epoch=0, shuffle=True))
    assert sum(len(u) for u, _ in batches_a) == 11
    u10_idx = int(np.searchsorted(ds.unique_user_ids, 10))
    item300_idx = int(np.searchsorted(ds.unique_tmdb_ids, 300))
    yielded_pairs = {
        (int(u), int(i))
        for ua, ia in batches_a
        for u, i in zip(ua.tolist(), ia.tolist(), strict=True)
    }
    assert (u10_idx, item300_idx) not in yielded_pairs
    for (ua, ia), (ub, ib) in zip(batches_a, batches_b, strict=True):
        assert np.array_equal(ua, ub)
        assert np.array_equal(ia, ib)


def test_negative_sampler_exclusions_reproducibility_and_exhausted_users(tmp_path: Path) -> None:
    npz_path = _write_synthetic_splits_npz(tmp_path / "splits.npz")
    ds = load_bpr_dataset_from_npz(npz_path)

    sampler_a = BprNegativeSampler.from_dataset(ds, seed=2026)
    sampler_b = BprNegativeSampler.from_dataset(ds, seed=2026)

    # Compact CSR check (no dense matrix or dict allocation)
    assert sampler_a.memory_bytes < 4096

    # Resolve mapped user/item indices
    u10 = int(np.searchsorted(ds.unique_user_ids, 10))
    u20 = int(np.searchsorted(ds.unique_user_ids, 20))
    u30 = int(np.searchsorted(ds.unique_user_ids, 30))
    tmdb_600 = int(np.searchsorted(ds.unique_tmdb_ids, 600))
    tmdb_400 = int(np.searchsorted(ds.unique_tmdb_ids, 400))
    tmdb_500 = int(np.searchsorted(ds.unique_tmdb_ids, 500))

    # User 10 interacted with 100,200 (pos), 300 (dislike), 400 (val), 500 (test) -> ONLY 600 is eligible!
    assert sampler_a.eligible_candidate_count_for_user(u10) == 1
    sampled_u10 = sampler_a.sample_for_user(u10, count=10)
    assert np.all(sampled_u10 == tmdb_600)

    # User 20 interacted with 100,300,600 (train) and 200 (val) -> only 400 or 500 eligible
    assert sampler_a.eligible_candidate_count_for_user(u20) == 2
    sampled_u20 = sampler_a.sample_for_user(u20, count=20)
    assert set(sampled_u20.tolist()).issubset({tmdb_400, tmdb_500})

    # User 30 interacted with ALL 6 items -> 0 eligible candidates -> returns empty safely!
    assert sampler_a.has_eligible_negatives(u30) is False
    assert len(sampler_a.sample_for_user(u30, count=5)) == 0

    # Batch sampling reproduces deterministically and skips user 30 pairs cleanly
    batch_u = np.array([u10, u30, u20], dtype=np.int32)
    batch_p = np.array([0, 0, 0], dtype=np.int32)
    res_a = sampler_a.sample_batch(batch_u, batch_p, step_offset=5)
    res_b = sampler_b.sample_batch(batch_u, batch_p, step_offset=5)

    assert res_a.skipped_no_candidate_count == 1
    assert len(res_a.user_idx) == 2
    assert np.array_equal(res_a.user_idx, res_b.user_idx)
    assert np.array_equal(res_a.neg_item_idx, res_b.neg_item_idx)
    assert res_a.neg_item_idx[0] == tmdb_600
    assert int(res_a.neg_item_idx[1]) in {tmdb_400, tmdb_500}


def test_compact_memory_scales_linearly_without_dense_matrix() -> None:
    num_users = 1000
    num_items = 1000
    dense_matrix_bytes = num_users * num_items * 4  # 4,000,000 bytes if dense float32

    u_all = np.arange(num_users, dtype=np.int32)
    i_all = (u_all * 7) % num_items
    cand = np.arange(num_items, dtype=np.int32)
    sampler = BprNegativeSampler(
        num_users=num_users,
        candidate_item_indices=cand,
        all_user_indices=u_all,
        all_item_indices=i_all,
        seed=42,
    )
    assert sampler.memory_bytes < dense_matrix_bytes * 0.01  # < 1% of dense matrix size

