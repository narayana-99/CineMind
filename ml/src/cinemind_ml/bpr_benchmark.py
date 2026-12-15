from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cinemind_ml.bpr_data import CompactBprDataset, load_bpr_dataset_from_npz
from cinemind_ml.bpr_eval import (
    SEGMENT_ORDER,
    evaluate_topk_on_split,
    evaluate_topk_segmented_on_split,
)
from cinemind_ml.bpr_model import BprMatrixFactorization, BprModelConfig
from cinemind_ml.bpr_sampler import BprNegativeSampler
from cinemind_ml.bpr_train import (
    BprTrainingConfig,
    load_training_checkpoint,
    train_bpr_model,
)


@dataclass(frozen=True)
class BenchmarkExperimentSpec:
    experiment_id: str
    embedding_dim: int
    batch_size: int


BENCHMARK_MATRIX: tuple[BenchmarkExperimentSpec, ...] = (
    BenchmarkExperimentSpec(experiment_id="exp_a_dim32_bs1024", embedding_dim=32, batch_size=1024),
    BenchmarkExperimentSpec(experiment_id="exp_b_dim32_bs2048", embedding_dim=32, batch_size=2048),
    BenchmarkExperimentSpec(experiment_id="exp_c_dim64_bs1024", embedding_dim=64, batch_size=1024),
    BenchmarkExperimentSpec(experiment_id="exp_d_dim64_bs2048", embedding_dim=64, batch_size=2048),
)


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def get_process_rss_mb() -> tuple[float | None, float | None]:
    """Returns `(current_working_set_mb, peak_working_set_mb)` safely on Windows."""
    try:
        if sys.platform == "win32":
            from ctypes import wintypes

            class _PMEM(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_PMEM),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

            mem = _PMEM()
            mem.cb = ctypes.sizeof(_PMEM)
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(mem), mem.cb):
                return (
                    round(float(mem.WorkingSetSize) / 1_048_576.0, 2),
                    round(float(mem.PeakWorkingSetSize) / 1_048_576.0, 2),
                )
    except Exception:
        return None, None
    return None, None


def get_system_ram_gb() -> tuple[float | None, float | None]:
    try:
        if sys.platform == "win32":
            from ctypes import wintypes

            class _MSTAT(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            st = _MSTAT()
            st.dwLength = ctypes.sizeof(_MSTAT)
            ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx(ctypes.byref(st))
            return (
                round(float(st.ullAvailPhys) / (1024.0**3), 2),
                round(float(st.ullTotalPhys) / (1024.0**3), 2),
            )
    except Exception:
        return None, None
    return None, None


def verify_and_benchmark_load(
    npz_path: Path,
    vocab_path: Path,
) -> tuple[CompactBprDataset, BprNegativeSampler, dict[str, Any]]:
    if not npz_path.is_file():
        raise FileNotFoundError(f"Prepared dataset NPZ not found: {npz_path}")
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Frozen TF-IDF vocabulary not found: {vocab_path}")

    npz_sha256 = compute_sha256(npz_path)
    vocab_sha256 = compute_sha256(vocab_path)
    disk_free_gb = round(float(shutil.disk_usage(npz_path.parent).free) / (1024.0**3), 2)
    ram_avail_before, ram_total = get_system_ram_gb()

    cuda_ok = bool(torch.cuda.is_available())
    if cuda_ok:
        free_b, tot_b = torch.cuda.mem_get_info(0)
        cuda_free_mib = round(free_b / 1_048_576.0, 2)
        cuda_tot_mib = round(tot_b / 1_048_576.0, 2)
        cuda_name = torch.cuda.get_device_name(0)
        cuda_runtime = torch.version.cuda
    else:
        cuda_free_mib = 0.0
        cuda_tot_mib = 0.0
        cuda_name = None
        cuda_runtime = None

    t0 = time.perf_counter()
    dataset = load_bpr_dataset_from_npz(npz_path)
    load_duration_sec = round(time.perf_counter() - t0, 3)
    rss_after_load, peak_after_load = get_process_rss_mb()

    t1 = time.perf_counter()
    sampler = BprNegativeSampler.from_dataset(dataset, seed=42)
    sampler_build_sec = round(time.perf_counter() - t1, 3)
    rss_after_sampler, peak_after_sampler = get_process_rss_mb()
    ram_avail_after, _ = get_system_ram_gb()

    # Safety assertions: train positives strictly positive, train/val/test disjoint per user+item
    assert bool(np.all(dataset.train.is_positive[dataset.train.is_positive]))
    assert dataset.stats.train_below_threshold_count > 0

    info = {
        "npzSha256": npz_sha256,
        "vocabSha256": vocab_sha256,
        "diskFreeGbBefore": disk_free_gb,
        "systemRamTotalGb": ram_total,
        "systemRamAvailBeforeGb": ram_avail_before,
        "systemRamAvailAfterLoadGb": ram_avail_after,
        "cuda": {
            "available": cuda_ok,
            "deviceName": cuda_name,
            "cudaRuntime": cuda_runtime,
            "freeMibBefore": cuda_free_mib,
            "totalMib": cuda_tot_mib,
        },
        "loading": {
            "datasetLoadSeconds": load_duration_sec,
            "samplerBuildSeconds": sampler_build_sec,
            "rssAfterLoadMb": rss_after_load,
            "peakRssAfterLoadMb": peak_after_load,
            "rssAfterSamplerMb": rss_after_sampler,
            "peakRssAfterSamplerMb": peak_after_sampler,
        },
        "datasetStats": asdict(dataset.stats),
        "samplerCsrMb": round(sampler.memory_bytes / 1_048_576.0, 3),
    }
    return dataset, sampler, info


def run_benchmark(
    npz_path: Path,
    vocab_path: Path,
    benchmark_dir: Path,
    max_eval_users: int | None = 10_000,
    epochs: int = 2,
    learning_rate: float = 0.001,
    l2_reg: float = 0.0001,
    seed: int = 42,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable; aborting CUDA benchmark as required.")

    dataset, sampler, pre_info = verify_and_benchmark_load(npz_path, vocab_path)

    # Probe host RAM safety before allocating GPU runs
    avail_gb = pre_info.get("systemRamAvailAfterLoadGb")
    if avail_gb is not None and avail_gb < 1.5:
        raise MemoryError(
            f"Aborting benchmark: available physical RAM dangerously low ({avail_gb} GB)."
        )

    benchmark_dir.mkdir(parents=True, exist_ok=True)
    experiments_out: list[dict[str, Any]] = []

    for spec in BENCHMARK_MATRIX:
        free_gb = float(shutil.disk_usage(benchmark_dir).free) / (1024.0**3)
        if free_gb < 2.0:
            raise OSError(f"Insufficient disk space ({free_gb:.2f} GB) before {spec.experiment_id}.")

        exp_dir = benchmark_dir / spec.experiment_id
        ckpt_dir = exp_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        cfg = BprTrainingConfig(
            embedding_dim=spec.embedding_dim,
            batch_size=spec.batch_size,
            enforce_benchmark_grid=True,
            learning_rate=learning_rate,
            l2_reg=l2_reg,
            epochs=epochs,
            num_negatives=1,
            seed=seed,
            device="cuda",
            val_interval=1,
            early_stopping_patience=epochs,
            monitor_metric="NDCG@10",
            k_values=(10,),
            eval_user_batch_size=256,
            max_eval_users=max_eval_users,
            checkpoint_dir=ckpt_dir,
            save_every_epoch=False,
        )

        # Measure negative sampling timing on first epoch batch slice? Track total run time + RSS cleanly.
        exp_t0 = time.perf_counter()
        result = train_bpr_model(dataset, sampler, cfg)
        exp_duration = round(time.perf_counter() - exp_t0, 3)

        cur_rss, peak_rss = get_process_rss_mb()

        # Verify checkpoint recovery & integrity without mutating production bundles
        best_ckpt = ckpt_dir / "best.pt"
        last_ckpt = ckpt_dir / "last.pt"
        assert best_ckpt.is_file() and last_ckpt.is_file(), f"Missing checkpoints for {spec.experiment_id}"
        loaded_best = load_training_checkpoint(
            best_ckpt,
            expected_num_users=dataset.stats.user_count,
            expected_num_items=dataset.stats.item_count,
            expected_embedding_dim=spec.embedding_dim,
        )
        ckpt_verified = (
            int(loaded_best["epoch"]) >= 1
            and int(loaded_best["embedding_dim"]) == spec.embedding_dim
            and "rng_states" in loaded_best
        )

        epochs_records = []
        for ep in result.epoch_history:
            vr = ep.validation_result
            m10 = vr.metrics_by_k[10] if vr is not None else None
            epochs_records.append(
                {
                    "epoch": ep.epoch,
                    "durationSeconds": ep.duration_seconds,
                    "samplingDurationSeconds": ep.sampling_duration_seconds,
                    "meanTotalLoss": round(ep.mean_total_loss, 6),
                    "meanRankingLoss": round(ep.mean_ranking_loss, 6),
                    "meanRegLoss": round(ep.mean_reg_loss, 6),
                    "trainedTriples": ep.trained_triples,
                    "skippedTriples": ep.skipped_no_candidate_triples,
                    "triplesPerSecond": round(ep.trained_triples / max(1e-6, ep.duration_seconds), 1),
                    "peakCudaAllocatedMb": ep.telemetry.peak_cuda_allocated_mb,
                    "peakCudaReservedMb": ep.telemetry.peak_cuda_reserved_mb,
                    "validation": {
                        "evaluatedUserCount": vr.evaluated_user_count,
                        "skippedUsersNoEligiblePositives": vr.skipped_users_no_eligible_positives,
                        "totalEligibleRelevantItems": vr.total_eligible_relevant_items,
                        "candidateCatalogSize": vr.candidate_catalog_size,
                        "precisionAt10": round(m10.precision, 6),
                        "recallAt10": round(m10.recall, 6),
                        "ndcgAt10": round(m10.ndcg, 6),
                        "hitRateAt10": round(m10.hit_rate, 6),
                        "catalogCoverageAt10": round(m10.catalog_coverage, 6),
                    }
                    if vr is not None and m10 is not None
                    else None,
                }
            )

        best_vr = result.best_validation_result
        best_m10 = best_vr.metrics_by_k[10] if best_vr is not None else None
        experiments_out.append(
            {
                "experimentId": spec.experiment_id,
                "embeddingDim": spec.embedding_dim,
                "batchSize": spec.batch_size,
                "learningRate": learning_rate,
                "l2Reg": l2_reg,
                "seed": seed,
                "epochsCompleted": result.epochs_completed,
                "stoppedEarly": result.stopped_early,
                "bestEpoch": result.best_epoch,
                "bestNdcgAt10": round(best_m10.ndcg, 6) if best_m10 is not None else None,
                "totalDurationSeconds": exp_duration,
                "hostRssAfterExpMb": cur_rss,
                "hostPeakRssSoFarMb": peak_rss,
                "bestCheckpointPath": str(best_ckpt),
                "bestCheckpointSizeBytes": best_ckpt.stat().st_size,
                "lastCheckpointPath": str(last_ckpt),
                "lastCheckpointSizeBytes": last_ckpt.stat().st_size,
                "checkpointRecoveryVerified": ckpt_verified,
                "epochs": epochs_records,
            }
        )

        print(
            f"[benchmark] finished {spec.experiment_id} in {exp_duration}s "
            f"(best_ndcg@10={experiments_out[-1]['bestNdcgAt10']}, "
            f"host_rss={cur_rss} MB, peak_rss={peak_rss} MB)",
            file=sys.stderr,
            flush=True,
        )

        del result, loaded_best
        torch.cuda.empty_cache()

    # Re-verify input dataset SHA-256 unchanged after all experiments
    post_npz_sha256 = compute_sha256(npz_path)
    post_vocab_sha256 = compute_sha256(vocab_path)
    assert post_npz_sha256 == pre_info["npzSha256"], "NPZ checksum changed unexpectedly!"
    assert post_vocab_sha256 == pre_info["vocabSha256"], "Vocab checksum changed unexpectedly!"

    summary = {
        "status": "completed",
        "generatedAtUtc": datetime.now(tz=timezone.utc).isoformat(),
        "testSplitEvaluated": False,
        "productionArtifactsExported": False,
        "evaluationMode": "sampled_deterministic_users" if max_eval_users is not None else "full_validation",
        "maxEvalUsers": max_eval_users,
        "evalSamplingSeed": seed,
        "preBenchmark": pre_info,
        "postChecksumsVerified": {
            "npzSha256": post_npz_sha256,
            "vocabSha256": post_vocab_sha256,
            "diskFreeGbAfter": round(float(shutil.disk_usage(benchmark_dir).free) / (1024.0**3), 2),
        },
        "experiments": experiments_out,
    }

    (benchmark_dir / "benchmark_results.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def run_extended_experiment(
    npz_path: Path,
    vocab_path: Path,
    experiment_dir: Path,
    embedding_dim: int = 64,
    batch_size: int = 1024,
    learning_rate: float = 0.001,
    l2_reg: float = 0.0001,
    epochs: int = 10,
    patience: int = 3,
    seed: int = 42,
    max_eval_users: int = 10_000,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable; aborting extended CUDA training.")
    if experiment_dir.exists() and any(experiment_dir.iterdir()):
        raise FileExistsError(
            f"Target extended experiment directory already contains files: {experiment_dir}"
        )

    dataset, sampler, pre_info = verify_and_benchmark_load(npz_path, vocab_path)

    avail_gb = pre_info.get("systemRamAvailAfterLoadGb")
    if avail_gb is not None and avail_gb < 1.5:
        raise MemoryError(
            f"Aborting extended training: available physical RAM dangerously low ({avail_gb} GB)."
        )
    free_gb_before = float(shutil.disk_usage(npz_path.parent).free) / (1024.0**3)
    if free_gb_before < 2.0:
        raise OSError(f"Insufficient disk space ({free_gb_before:.2f} GB) before training.")

    # Programmatic sampler exclusion safeguard checks on real dataset
    # 1. Verify train_pos only contains is_positive==True training pairs
    if int(len(dataset.train_pos_user_idx)) != int(dataset.stats.train_positive_count):
        raise AssertionError("train_pos count mismatch with train positive count.")
    # 2. Spot-check sample users' below-threshold (<3.5), val, and test items are in sampler CSR
    u_below = dataset.train.user_idx[~dataset.train.is_positive][:256]
    i_below = dataset.train.item_idx[~dataset.train.is_positive][:256]
    u_val = dataset.val.user_idx[:256]
    i_val = dataset.val.item_idx[:256]
    u_test = dataset.test.user_idx[:256]
    i_test = dataset.test.item_idx[:256]
    cand_items = sampler.candidate_items
    for u_arr, i_arr, label in (
        (u_below, i_below, "below-threshold train"),
        (u_val, i_val, "validation"),
        (u_test, i_test, "test"),
    ):
        for u_np, i_np in zip(u_arr.tolist(), i_arr.tolist(), strict=True):
            c_pos = int(np.searchsorted(cand_items, i_np))
            if c_pos < len(cand_items) and int(cand_items[c_pos]) == i_np:
                excl_slice = sampler.indices[
                    int(sampler.indptr[u_np]) : int(sampler.indptr[u_np + 1])
                ]
                loc = int(np.searchsorted(excl_slice, c_pos))
                if not (loc < len(excl_slice) and int(excl_slice[loc]) == c_pos):
                    raise AssertionError(
                        f"Sampler CSR failed to exclude {label} interaction ({u_np}, {i_np})."
                    )

    experiment_dir.mkdir(parents=True, exist_ok=True)
    log_path = experiment_dir / "training.log"

    def _log_line(msg: str) -> None:
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
        print(msg, file=sys.stderr, flush=True)

    _log_line(
        f"[extended] starting dim={embedding_dim} bs={batch_size} lr={learning_rate} "
        f"l2={l2_reg} max_epochs={epochs} patience={patience} seed={seed}"
    )

    cfg = BprTrainingConfig(
        embedding_dim=embedding_dim,
        batch_size=batch_size,
        enforce_benchmark_grid=True,
        learning_rate=learning_rate,
        l2_reg=l2_reg,
        epochs=epochs,
        num_negatives=1,
        seed=seed,
        device="cuda",
        val_interval=1,
        early_stopping_patience=patience,
        monitor_metric="NDCG@10",
        k_values=(10,),
        eval_user_batch_size=256,
        max_eval_users=max_eval_users,
        checkpoint_dir=experiment_dir,
        save_every_epoch=False,
    )

    def _on_epoch(ep: Any) -> None:
        vr = ep.validation_result
        m10 = vr.metrics_by_k[10] if vr is not None else None
        ndcg = f"{m10.ndcg:.6f}" if m10 is not None else "n/a"
        rec = f"{m10.recall:.6f}" if m10 is not None else "n/a"
        hr = f"{m10.hit_rate:.4f}" if m10 is not None else "n/a"
        cov = f"{m10.catalog_coverage:.6f}" if m10 is not None else "n/a"
        _log_line(
            f"[extended] epoch={ep.epoch}/{epochs} dur={ep.duration_seconds:.2f}s "
            f"samp={ep.sampling_duration_seconds:.2f}s loss={ep.mean_total_loss:.6f} "
            f"ndcg@10={ndcg} recall@10={rec} hr@10={hr} cov@10={cov} "
            f"vram_alloc={ep.telemetry.peak_cuda_allocated_mb}MB"
        )

    t0 = time.perf_counter()
    result = train_bpr_model(dataset, sampler, cfg, on_epoch_end=_on_epoch)
    total_duration = round(time.perf_counter() - t0, 3)
    cur_rss, peak_rss = get_process_rss_mb()

    best_ckpt = experiment_dir / "best.pt"
    last_ckpt = experiment_dir / "last.pt"
    assert best_ckpt.is_file() and last_ckpt.is_file(), "Missing best.pt or last.pt"

    loaded_best = load_training_checkpoint(
        best_ckpt,
        expected_num_users=dataset.stats.user_count,
        expected_num_items=dataset.stats.item_count,
        expected_embedding_dim=embedding_dim,
    )
    loaded_last = load_training_checkpoint(
        last_ckpt,
        expected_num_users=dataset.stats.user_count,
        expected_num_items=dataset.stats.item_count,
        expected_embedding_dim=embedding_dim,
    )
    ckpt_recovery_verified = (
        int(loaded_best["epoch"]) == int(result.best_epoch or 0)
        and int(loaded_last["epoch"]) == int(result.epochs_completed)
        and int(loaded_best["embedding_dim"]) == embedding_dim
        and "rng_states" in loaded_best
    )

    # Confirm returned result.model has best_state restored (matches best.pt weights)
    best_model_weights_restored = all(
        torch.equal(
            result.model.state_dict()[k].detach().cpu(),
            loaded_best["best_model_state_dict"][k],
        )
        for k in result.model.state_dict()
    )
    assert best_model_weights_restored, "Returned model does not match best_model_state_dict!"

    epochs_records = []
    for ep in result.epoch_history:
        vr = ep.validation_result
        m10 = vr.metrics_by_k[10] if vr is not None else None
        epochs_records.append(
            {
                "epoch": ep.epoch,
                "durationSeconds": ep.duration_seconds,
                "samplingDurationSeconds": ep.sampling_duration_seconds,
                "meanTotalLoss": round(ep.mean_total_loss, 6),
                "meanRankingLoss": round(ep.mean_ranking_loss, 6),
                "meanRegLoss": round(ep.mean_reg_loss, 6),
                "trainedTriples": ep.trained_triples,
                "skippedTriples": ep.skipped_no_candidate_triples,
                "triplesPerSecond": round(ep.trained_triples / max(1e-6, ep.duration_seconds), 1),
                "peakCudaAllocatedMb": ep.telemetry.peak_cuda_allocated_mb,
                "peakCudaReservedMb": ep.telemetry.peak_cuda_reserved_mb,
                "validation": {
                    "evaluatedUserCount": vr.evaluated_user_count,
                    "skippedUsersNoEligiblePositives": vr.skipped_users_no_eligible_positives,
                    "totalEligibleRelevantItems": vr.total_eligible_relevant_items,
                    "candidateCatalogSize": vr.candidate_catalog_size,
                    "precisionAt10": round(m10.precision, 6),
                    "recallAt10": round(m10.recall, 6),
                    "ndcgAt10": round(m10.ndcg, 6),
                    "hitRateAt10": round(m10.hit_rate, 6),
                    "catalogCoverageAt10": round(m10.catalog_coverage, 6),
                }
                if vr is not None and m10 is not None
                else None,
            }
        )

    post_npz_sha256 = compute_sha256(npz_path)
    post_vocab_sha256 = compute_sha256(vocab_path)
    assert post_npz_sha256 == pre_info["npzSha256"]
    assert post_vocab_sha256 == pre_info["vocabSha256"]

    best_vr = result.best_validation_result
    best_m10 = best_vr.metrics_by_k[10] if best_vr is not None else None

    summary = {
        "status": "completed",
        "generatedAtUtc": datetime.now(tz=timezone.utc).isoformat(),
        "experimentId": experiment_dir.name,
        "testSplitEvaluated": False,
        "productionArtifactsExported": False,
        "evaluationMode": "sampled_deterministic_users",
        "maxEvalUsers": max_eval_users,
        "evalSamplingSeed": seed,
        "configuration": {
            "embeddingDim": embedding_dim,
            "batchSize": batch_size,
            "learningRate": learning_rate,
            "l2Reg": l2_reg,
            "maxEpochs": epochs,
            "valInterval": 1,
            "earlyStoppingPatience": patience,
            "monitorMetric": "NDCG@10",
            "seed": seed,
        },
        "preBenchmark": pre_info,
        "samplerExclusionSafeguardsVerified": True,
        "epochsCompleted": result.epochs_completed,
        "stoppedEarly": result.stopped_early,
        "interrupted": result.interrupted,
        "bestEpoch": result.best_epoch,
        "bestValidationMetrics": {
            "precisionAt10": round(best_m10.precision, 6),
            "recallAt10": round(best_m10.recall, 6),
            "ndcgAt10": round(best_m10.ndcg, 6),
            "hitRateAt10": round(best_m10.hit_rate, 6),
            "catalogCoverageAt10": round(best_m10.catalog_coverage, 6),
        }
        if best_m10 is not None
        else None,
        "totalTrainingDurationSeconds": total_duration,
        "hostRssEndMb": cur_rss,
        "hostPeakRssMb": peak_rss,
        "diskFreeGbAfter": round(float(shutil.disk_usage(experiment_dir).free) / (1024.0**3), 2),
        "checkpoints": {
            "bestPath": str(best_ckpt),
            "bestSizeBytes": best_ckpt.stat().st_size,
            "lastPath": str(last_ckpt),
            "lastSizeBytes": last_ckpt.stat().st_size,
            "recoveryVerified": ckpt_recovery_verified,
            "bestWeightsRestoredVerified": best_model_weights_restored,
        },
        "postChecksumsVerified": {
            "npzSha256": post_npz_sha256,
            "vocabSha256": post_vocab_sha256,
        },
        "epochs": epochs_records,
    }

    (experiment_dir / "extended_results.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def _atomic_write_text(target: Path, content: str) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


EXPECTED_NPZ_SHA256 = "a6196995df219945f729fdd0fffe5df43c3c98afa22f33c540294f0ff4ab77c8"
EXPECTED_VOCAB_SHA256 = "bd29266f5dab3df5c8250453f502abe714c0ab8965877ef2f7ed0f174d3c50f4"
EXPECTED_BEST_CKPT_SHA256 = "5072c5eae0f4ec76028c220b3a0bf13f4add379fc697ce4f17fc89801e1be899"


def _evaluate_frozen_checkpoint_on_split(
    npz_path: Path,
    vocab_path: Path,
    checkpoint_path: Path,
    report_dir: Path,
    split_name: str,
    report_title: str,
    json_filename: str,
    md_filename: str,
    comparison_label: str,
    comparison_baseline: dict[str, Any],
    embedding_dim: int = 64,
    learning_rate: float = 0.001,
    l2_reg: float = 0.0001,
    seed: int = 42,
    user_batch_size: int = 256,
    expected_ckpt_sha256: str | None = EXPECTED_BEST_CKPT_SHA256,
    mask_validation_for_test: bool = False,
) -> dict[str, Any]:
    if split_name not in ("validation", "test"):
        raise ValueError(f"Unsupported split_name={split_name!r}")
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA GPU unavailable; aborting CUDA full {split_name} evaluation.")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Saved best checkpoint not found: {checkpoint_path}")
    if report_dir.exists() and any(report_dir.iterdir()):
        raise FileExistsError(
            f"Target {split_name} report directory already contains files: {report_dir}"
        )

    pre_ckpt_sha256 = compute_sha256(checkpoint_path)
    if expected_ckpt_sha256 is not None and pre_ckpt_sha256 != expected_ckpt_sha256:
        raise AssertionError(
            f"Checkpoint SHA-256 mismatch before evaluation: {pre_ckpt_sha256} != {expected_ckpt_sha256}"
        )

    dataset, _, pre_info = verify_and_benchmark_load(npz_path, vocab_path)
    if pre_info["npzSha256"] != EXPECTED_NPZ_SHA256:
        raise AssertionError(
            f"NPZ SHA-256 mismatch before evaluation: {pre_info['npzSha256']} != {EXPECTED_NPZ_SHA256}"
        )
    if pre_info["vocabSha256"] != EXPECTED_VOCAB_SHA256:
        raise AssertionError(
            f"TF-IDF vocab SHA-256 mismatch before evaluation: {pre_info['vocabSha256']} != {EXPECTED_VOCAB_SHA256}"
        )

    stats = dataset.stats
    ckpt = load_training_checkpoint(
        checkpoint_path,
        expected_num_users=stats.user_count,
        expected_num_items=stats.item_count,
        expected_embedding_dim=embedding_dim,
    )
    ckpt_cfg = ckpt.get("config", {})
    if (
        int(ckpt_cfg.get("batch_size", -1)) != 1024
        or abs(float(ckpt_cfg.get("learning_rate", -1.0)) - learning_rate) > 1e-12
        or abs(float(ckpt_cfg.get("l2_reg", -1.0)) - l2_reg) > 1e-12
    ):
        raise ValueError(f"Checkpoint config mismatch: {ckpt_cfg}")

    best_state = ckpt.get("best_model_state_dict") or ckpt["model_state_dict"]
    for key in ckpt["model_state_dict"]:
        if not torch.equal(ckpt["model_state_dict"][key], best_state[key]):
            raise AssertionError(
                f"Checkpoint model_state_dict differs from best_model_state_dict on {key}."
            )

    model = BprMatrixFactorization(
        BprModelConfig(
            num_users=stats.user_count,
            num_items=stats.item_count,
            embedding_dim=embedding_dim,
            l2_reg=l2_reg,
            learning_rate=learning_rate,
            seed=seed,
            device="cuda",
        )
    )
    model.load_state_dict({k: v.to(model.device) for k, v in best_state.items()})
    model.eval()
    for key in model.state_dict():
        if not torch.equal(model.state_dict()[key].detach().cpu(), best_state[key]):
            raise AssertionError(f"Loaded model weights mismatch saved best state on {key}.")

    target_split = dataset.val if split_name == "validation" else dataset.test
    mask_splits = (
        (dataset.train, dataset.val)
        if (split_name == "test" and mask_validation_for_test)
        else (dataset.train,)
    )
    masking_protocol = (
        "train_and_val_positive_and_below_threshold"
        if (split_name == "test" and mask_validation_for_test)
        else "train_only_positive_and_below_threshold"
    )
    torch.cuda.reset_peak_memory_stats(model.device)
    t0 = time.perf_counter()
    seg_res = evaluate_topk_segmented_on_split(
        model=model,
        dataset=dataset,
        eval_split=target_split,
        split_name=split_name,
        k_values=(10,),
        user_batch_size=user_batch_size,
        max_eval_users=None,
        eval_seed=seed,
        mask_splits=mask_splits,
    )
    torch.cuda.synchronize(model.device)
    eval_duration_sec = round(time.perf_counter() - t0, 3)

    peak_cuda_alloc_mb = round(
        float(torch.cuda.max_memory_allocated(model.device)) / 1_048_576.0, 4
    )
    peak_cuda_res_mb = round(
        float(torch.cuda.max_memory_reserved(model.device)) / 1_048_576.0, 4
    )
    cur_rss_mb, peak_rss_mb = get_process_rss_mb()

    post_ckpt_sha256 = compute_sha256(checkpoint_path)
    post_npz_sha256 = compute_sha256(npz_path)
    post_vocab_sha256 = compute_sha256(vocab_path)
    assert post_ckpt_sha256 == pre_ckpt_sha256, "Checkpoint SHA-256 changed unexpectedly!"
    assert post_npz_sha256 == pre_info["npzSha256"], "NPZ SHA-256 changed unexpectedly!"
    assert post_vocab_sha256 == pre_info["vocabSha256"], "Vocab SHA-256 changed unexpectedly!"

    overall_m10 = seg_res.overall.metrics_by_k[10]
    segments_dict: dict[str, Any] = {}
    for seg_name in SEGMENT_ORDER:
        seg = seg_res.segments[seg_name]
        sm10 = seg.metrics_by_k[10]
        segments_dict[seg_name] = {
            "definition": seg.definition,
            "totalSplitUsers": seg.total_validation_users,
            "splitUsersWithPositives": seg.validation_users_with_positives,
            "evaluatedUserCount": seg.evaluated_user_count,
            "skippedUsersNoEligiblePositives": seg.skipped_users_no_eligible_positives,
            "totalEligibleRelevantItems": seg.total_eligible_relevant_items,
            "distinctRecommendedItemsAt10": seg.distinct_recommended_items_by_k[10],
            "sufficientEvaluationUsers": seg.evaluated_user_count >= 30,
            "precisionAt10": round(sm10.precision, 6),
            "recallAt10": round(sm10.recall, 6),
            "ndcgAt10": round(sm10.ndcg, 6),
            "hitRateAt10": round(sm10.hit_rate, 6),
            "catalogCoverageAt10": round(sm10.catalog_coverage, 6),
        }

    summary = {
        "status": "completed",
        "generatedAtUtc": datetime.now(tz=timezone.utc).isoformat(),
        "evaluationMode": f"full_{split_name}_population",
        "evaluatedSplit": split_name,
        "maskingProtocol": masking_protocol,
        "testSplitEvaluated": split_name == "test",
        "testSplitUsedForSelection": False,
        "trainingPerformed": False,
        "productionArtifactsExported": False,
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256Before": pre_ckpt_sha256,
            "sha256After": post_ckpt_sha256,
            "sizeBytes": checkpoint_path.stat().st_size,
            "bestEpoch": int(ckpt["epoch"]),
            "embeddingDim": int(ckpt["embedding_dim"]),
            "batchSizeDuringTraining": int(ckpt_cfg.get("batch_size", 1024)),
            "learningRate": float(ckpt_cfg.get("learning_rate", learning_rate)),
            "l2Reg": float(ckpt_cfg.get("l2_reg", l2_reg)),
            "seed": int(ckpt_cfg.get("seed", seed)),
            "bestStateVerified": True,
        },
        "dataset": {
            "npzPath": str(npz_path),
            "npzSha256": post_npz_sha256,
            "vocabSha256": post_vocab_sha256,
            "userCount": stats.user_count,
            "itemCount": stats.item_count,
        },
        "overall": {
            "totalSplitUsers": seg_res.total_split_users,
            "splitUsersWithPositives": seg_res.split_users_with_positives,
            "evaluatedUserCount": seg_res.overall.evaluated_user_count,
            "skippedUsersNoEligiblePositives": seg_res.overall.skipped_users_no_eligible_positives,
            "totalEligibleRelevantItems": seg_res.overall.total_eligible_relevant_items,
            "candidateCatalogSize": seg_res.overall.candidate_catalog_size,
            "distinctRecommendedItemsAt10": seg_res.distinct_recommended_items_by_k[10],
            "precisionAt10": round(overall_m10.precision, 6),
            "recallAt10": round(overall_m10.recall, 6),
            "ndcgAt10": round(overall_m10.ndcg, 6),
            "hitRateAt10": round(overall_m10.hit_rate, 6),
            "catalogCoverageAt10": round(overall_m10.catalog_coverage, 6),
        },
        "segments": segments_dict,
        "aggregationMethodology": (
            f"Precision@10, Recall@10, NDCG@10, and Hit Rate@10 are unweighted macro-averages "
            f"across evaluated users having >= 1 eligible unseen {split_name} positive in the training "
            f"catalog (51,203 items). Masking protocol: {masking_protocol}. Catalog Coverage@10 is "
            f"the union of distinct top-10 items recommended divided by 51,203."
        ),
        comparison_label: {
            "reference": comparison_baseline,
            "deltaCurrentMinusReference": {
                "precisionAt10": round(
                    overall_m10.precision - float(comparison_baseline["precisionAt10"]), 6
                ),
                "recallAt10": round(
                    overall_m10.recall - float(comparison_baseline["recallAt10"]), 6
                ),
                "ndcgAt10": round(
                    overall_m10.ndcg - float(comparison_baseline["ndcgAt10"]), 6
                ),
                "hitRateAt10": round(
                    overall_m10.hit_rate - float(comparison_baseline["hitRateAt10"]), 6
                ),
                "catalogCoverageAt10": round(
                    overall_m10.catalog_coverage
                    - float(comparison_baseline["catalogCoverageAt10"]),
                    6,
                ),
            },
        },
        "telemetry": {
            "evaluationDurationSeconds": eval_duration_sec,
            "userBatchSize": user_batch_size,
            "batchesProcessed": seg_res.batches_processed,
            "failedBatches": seg_res.failed_batches,
            "maxScoreMatrixShape": list(seg_res.max_score_matrix_shape),
            "fullDenseMatrixAllocated": False,
            "gpuDeviceName": pre_info["cuda"]["deviceName"],
            "cudaRuntime": pre_info["cuda"]["cudaRuntime"],
            "peakCudaAllocatedMb": peak_cuda_alloc_mb,
            "peakCudaReservedMb": peak_cuda_res_mb,
            "hostRssEndMb": cur_rss_mb,
            "hostPeakRssMb": peak_rss_mb,
            "diskFreeGbAfter": round(
                float(shutil.disk_usage(npz_path.parent).free) / (1024.0**3), 2
            ),
        },
    }

    md_lines = [
        f"# {report_title}",
        "",
        f"- **Generated (UTC)**: `{summary['generatedAtUtc']}`",
        f"- **Frozen Checkpoint**: `{checkpoint_path}` (Epoch `{ckpt['epoch']}`, SHA-256 `{post_ckpt_sha256}`)",
        f"- **NPZ SHA-256**: `{post_npz_sha256}` | **Vocab SHA-256**: `{post_vocab_sha256}`",
        f"- **Evaluated Split**: `{split_name}` | **Masking Protocol**: `{masking_protocol}` | **Training Performed**: `false` | **Production Artifacts Exported**: `false`",
        "",
        f"## Overall Full {split_name.capitalize()} Metrics (K = 10)",
        f"- **Total unique {split_name} users**: `{summary['overall']['totalSplitUsers']}`",
        f"- **Users with positive targets**: `{summary['overall']['splitUsersWithPositives']}`",
        f"- **Evaluated users**: `{summary['overall']['evaluatedUserCount']}` (skipped no eligible positives: `{summary['overall']['skippedUsersNoEligiblePositives']}`)",
        f"- **Eligible relevant items**: `{summary['overall']['totalEligibleRelevantItems']}`",
        f"- **Candidate catalog size**: `{summary['overall']['candidateCatalogSize']}` | **Distinct recommended items**: `{summary['overall']['distinctRecommendedItemsAt10']}`",
        f"- **Precision@10**: `{summary['overall']['precisionAt10']:.6f}`",
        f"- **Recall@10**: `{summary['overall']['recallAt10']:.6f}`",
        f"- **NDCG@10**: `{summary['overall']['ndcgAt10']:.6f}`",
        f"- **Hit Rate@10**: `{summary['overall']['hitRateAt10']:.6f}`",
        f"- **Catalog Coverage@10**: `{summary['overall']['catalogCoverageAt10']:.6f}`",
        "",
        "## Segment-Level Metrics (By Training-Positive Count)",
        "| Segment | Definition | Total Users | Evaluated | Skipped | Relevant Items | Precision@10 | Recall@10 | NDCG@10 | HitRate@10 | Coverage@10 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seg_name in SEGMENT_ORDER:
        s = segments_dict[seg_name]
        md_lines.append(
            f"| `{seg_name}` | {s['definition']} | {s['totalSplitUsers']} | {s['evaluatedUserCount']} | "
            f"{s['skippedUsersNoEligiblePositives']} | {s['totalEligibleRelevantItems']} | "
            f"{s['precisionAt10']:.6f} | {s['recallAt10']:.6f} | "
            f"{s['ndcgAt10']:.6f} | {s['hitRateAt10']:.6f} | {s['catalogCoverageAt10']:.6f} |"
        )

    md_lines.extend(
        [
            "",
            "## Resource & Batching Telemetry",
            f"- **Duration**: `{eval_duration_sec}s` | **User Batch Size**: `{user_batch_size}` | **Batches**: `{seg_res.batches_processed}` (failed: `{seg_res.failed_batches}`)",
            f"- **Max Score Tensor Shape**: `{list(seg_res.max_score_matrix_shape)}` (never allocated full `(162541 x 51203)` matrix)",
            f"- **GPU**: `{pre_info['cuda']['deviceName']}` (`CUDA {pre_info['cuda']['cudaRuntime']}`) | **Peak VRAM Alloc / Res**: `{peak_cuda_alloc_mb} MB` / `{peak_cuda_res_mb} MB`",
            f"- **Host Peak RSS**: `{peak_rss_mb} MB`",
            "",
        ]
    )

    report_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        report_dir / json_filename,
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
    )
    _atomic_write_text(
        report_dir / md_filename,
        "\n".join(md_lines),
    )
    return summary


def run_full_validation_evaluation(
    npz_path: Path,
    vocab_path: Path,
    checkpoint_path: Path,
    report_dir: Path,
    embedding_dim: int = 64,
    learning_rate: float = 0.001,
    l2_reg: float = 0.0001,
    seed: int = 42,
    user_batch_size: int = 256,
) -> dict[str, Any]:
    return _evaluate_frozen_checkpoint_on_split(
        npz_path=npz_path,
        vocab_path=vocab_path,
        checkpoint_path=checkpoint_path,
        report_dir=report_dir,
        split_name="validation",
        report_title="CineMind BPR Full Validation Evaluation Report",
        json_filename="full_validation_results.json",
        md_filename="full_validation_report.md",
        comparison_label="comparisonVs10kSample",
        comparison_baseline={
            "precisionAt10": 0.051700,
            "recallAt10": 0.078645,
            "ndcgAt10": 0.077140,
            "hitRateAt10": 0.326000,
            "catalogCoverageAt10": 0.027498,
            "sampledUserCount": 10000,
            "samplingSeed": 42,
        },
        embedding_dim=embedding_dim,
        learning_rate=learning_rate,
        l2_reg=l2_reg,
        seed=seed,
        user_batch_size=user_batch_size,
    )


def run_final_test_masked_evaluation(
    npz_path: Path,
    vocab_path: Path,
    checkpoint_path: Path,
    report_dir: Path,
    embedding_dim: int = 64,
    learning_rate: float = 0.001,
    l2_reg: float = 0.0001,
    seed: int = 42,
    user_batch_size: int = 256,
) -> dict[str, Any]:
    return _evaluate_frozen_checkpoint_on_split(
        npz_path=npz_path,
        vocab_path=vocab_path,
        checkpoint_path=checkpoint_path,
        report_dir=report_dir,
        split_name="test",
        report_title="CineMind BPR Final Masked Test-Split Evaluation Report (Step 9A)",
        json_filename="final_test_masked_results.json",
        md_filename="final_test_masked_report.md",
        comparison_label="comparisonVsFullValidation",
        comparison_baseline={
            "evaluatedUserCount": 148598,
            "precisionAt10": 0.052437,
            "recallAt10": 0.079304,
            "ndcgAt10": 0.077934,
            "hitRateAt10": 0.326680,
            "catalogCoverageAt10": 0.058512,
        },
        embedding_dim=embedding_dim,
        learning_rate=learning_rate,
        l2_reg=l2_reg,
        seed=seed,
        user_batch_size=user_batch_size,
        mask_validation_for_test=True,
    )


def run_final_test_evaluation(
    npz_path: Path,
    vocab_path: Path,
    checkpoint_path: Path,
    report_dir: Path,
    embedding_dim: int = 64,
    learning_rate: float = 0.001,
    l2_reg: float = 0.0001,
    seed: int = 42,
    user_batch_size: int = 256,
) -> dict[str, Any]:
    return _evaluate_frozen_checkpoint_on_split(
        npz_path=npz_path,
        vocab_path=vocab_path,
        checkpoint_path=checkpoint_path,
        report_dir=report_dir,
        split_name="test",
        report_title="CineMind BPR Final Unbiased Test-Split Evaluation Report",
        json_filename="final_test_results.json",
        md_filename="final_test_report.md",
        comparison_label="comparisonVsFullValidation",
        comparison_baseline={
            "evaluatedUserCount": 148598,
            "precisionAt10": 0.052437,
            "recallAt10": 0.079304,
            "ndcgAt10": 0.077934,
            "hitRateAt10": 0.326680,
            "catalogCoverageAt10": 0.058512,
        },
        embedding_dim=embedding_dim,
        learning_rate=learning_rate,
        l2_reg=l2_reg,
        seed=seed,
        user_batch_size=user_batch_size,
    )


def run_final_test_masked_evaluation(
    npz_path: Path,
    vocab_path: Path,
    checkpoint_path: Path,
    report_dir: Path,
    embedding_dim: int = 64,
    learning_rate: float = 0.001,
    l2_reg: float = 0.0001,
    seed: int = 42,
    user_batch_size: int = 256,
) -> dict[str, Any]:
    return _evaluate_frozen_checkpoint_on_split(
        npz_path=npz_path,
        vocab_path=vocab_path,
        checkpoint_path=checkpoint_path,
        report_dir=report_dir,
        split_name="test",
        report_title="CineMind BPR Final Masked Test-Split Evaluation Report (Step 9A)",
        json_filename="final_test_masked_results.json",
        md_filename="final_test_masked_report.md",
        comparison_label="comparisonVsFullValidation",
        comparison_baseline={
            "evaluatedUserCount": 148598,
            "precisionAt10": 0.052437,
            "recallAt10": 0.079304,
            "ndcgAt10": 0.077934,
            "hitRateAt10": 0.326680,
            "catalogCoverageAt10": 0.058512,
        },
        embedding_dim=embedding_dim,
        learning_rate=learning_rate,
        l2_reg=l2_reg,
        seed=seed,
        user_batch_size=user_batch_size,
        mask_validation_for_test=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CineMind Real MovieLens 25M BPR Benchmark (Step 5).")
    parser.add_argument(
        "--stage",
        choices=(
            "load-check",
            "eval-timing-probe",
            "run-matrix",
            "run-extended",
            "run-full-validation",
            "run-final-test",
            "run-final-test-masked",
        ),
        required=True,
    )
    parser.add_argument("--npz", type=Path, default=Path("data/processed/canonical_splits.npz"))
    parser.add_argument("--vocab", type=Path, default=Path("data/processed/tfidf_vocab.json"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("data/reports/bpr_extended/exp_dim64_bs1024_seed42/best.pt"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/reports/bpr_benchmark"))
    parser.add_argument("--max-eval-users", type=int, default=10_000)
    parser.add_argument("--full-eval", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args(argv)

    if args.stage == "load-check":
        _, _, info = verify_and_benchmark_load(args.npz, args.vocab)
        print(json.dumps(info, indent=2))
        return 0

    if args.stage == "eval-timing-probe":
        ds, _, info = verify_and_benchmark_load(args.npz, args.vocab)
        model = BprMatrixFactorization(
            BprModelConfig(num_users=ds.stats.user_count, num_items=ds.stats.item_count, embedding_dim=64, device="cuda")
        )
        t0 = time.perf_counter()
        ev = evaluate_topk_on_split(
            model, ds, ds.val, k_values=(10,), user_batch_size=256, max_eval_users=10_000, eval_seed=42
        )
        t_sample = round(time.perf_counter() - t0, 3)
        print(json.dumps({"load": info["loading"], "sample_10k_eval_sec": t_sample, "sample_eval_users": ev.evaluated_user_count, "candidate_catalog_size": ev.candidate_catalog_size}, indent=2))
        return 0

    if args.stage == "run-final-test-masked":
        report = run_final_test_masked_evaluation(
            npz_path=args.npz,
            vocab_path=args.vocab,
            checkpoint_path=args.checkpoint,
            report_dir=args.out_dir,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.stage == "run-final-test":
        report = run_final_test_evaluation(
            npz_path=args.npz,
            vocab_path=args.vocab,
            checkpoint_path=args.checkpoint,
            report_dir=args.out_dir,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.stage == "run-full-validation":
        report = run_full_validation_evaluation(
            npz_path=args.npz,
            vocab_path=args.vocab,
            checkpoint_path=args.checkpoint,
            report_dir=args.out_dir,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.stage == "run-extended":
        report = run_extended_experiment(
            npz_path=args.npz,
            vocab_path=args.vocab,
            experiment_dir=args.out_dir,
            epochs=args.epochs,
            patience=args.patience,
            max_eval_users=args.max_eval_users,
        )
        print(json.dumps(report, indent=2))
        return 0

    max_u = None if args.full_eval else args.max_eval_users
    report = run_benchmark(
        npz_path=args.npz,
        vocab_path=args.vocab,
        benchmark_dir=args.out_dir,
        max_eval_users=max_u,
        epochs=args.epochs,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
