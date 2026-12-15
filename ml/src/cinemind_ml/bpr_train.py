from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from cinemind_ml.bpr_data import CompactBprDataset
from cinemind_ml.bpr_eval import EvaluationResult, evaluate_topk_on_split
from cinemind_ml.bpr_model import (
    DEFAULT_BATCH_SIZE_CANDIDATES,
    SUPPORTED_EMBEDDING_DIMS,
    BprMatrixFactorization,
    BprModelConfig,
)
from cinemind_ml.bpr_sampler import BprNegativeSampler

CHECKPOINT_FORMAT_VERSION = "cinemind_bpr_ckpt_v1"


@dataclass(frozen=True)
class BprTrainingConfig:
    embedding_dim: int = 64
    batch_size: int = 1024
    enforce_benchmark_grid: bool = True
    learning_rate: float = 1e-3
    l2_reg: float = 1e-5
    epochs: int = 10
    num_negatives: int = 1
    seed: int = 42
    device: str = "auto"
    val_interval: int = 1
    early_stopping_patience: int = 3
    monitor_metric: str = "NDCG@10"
    k_values: tuple[int, ...] = (10, 20)
    eval_user_batch_size: int = 256
    max_eval_users: int | None = None
    checkpoint_dir: Path | None = None
    save_every_epoch: bool = False

    def __post_init__(self) -> None:
        if self.embedding_dim not in SUPPORTED_EMBEDDING_DIMS:
            raise ValueError(
                f"embedding_dim must be one of {SUPPORTED_EMBEDDING_DIMS}, got {self.embedding_dim}."
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        if self.enforce_benchmark_grid and self.batch_size not in DEFAULT_BATCH_SIZE_CANDIDATES:
            raise ValueError(
                f"batch_size must be one of {DEFAULT_BATCH_SIZE_CANDIDATES} when "
                f"enforce_benchmark_grid=True, got {self.batch_size}."
            )
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be finite and > 0, got {self.learning_rate}.")
        if not math.isfinite(self.l2_reg) or self.l2_reg < 0.0:
            raise ValueError(f"l2_reg must be finite and >= 0, got {self.l2_reg}.")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}.")
        if self.num_negatives < 1:
            raise ValueError(f"num_negatives must be >= 1, got {self.num_negatives}.")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {self.device!r}.")
        if self.val_interval < 1:
            raise ValueError(f"val_interval must be >= 1, got {self.val_interval}.")
        if self.early_stopping_patience < 1:
            raise ValueError(
                f"early_stopping_patience must be >= 1, got {self.early_stopping_patience}."
            )
        if self.eval_user_batch_size < 1:
            raise ValueError(
                f"eval_user_batch_size must be >= 1, got {self.eval_user_batch_size}."
            )
        if self.max_eval_users is not None and self.max_eval_users < 1:
            raise ValueError(f"max_eval_users must be >= 1 when provided, got {self.max_eval_users}.")
        if not self.k_values or any(int(k) < 1 for k in self.k_values):
            raise ValueError(f"k_values must be non-empty positive integers, got {self.k_values}.")

        if "@" not in self.monitor_metric:
            raise ValueError(
                f"monitor_metric must follow '<Metric>@<K>' format, got {self.monitor_metric!r}."
            )
        prefix, raw_k = self.monitor_metric.split("@", 1)
        if not raw_k.isdigit() or int(raw_k) not in {int(k) for k in self.k_values}:
            raise ValueError(
                f"monitor_metric {self.monitor_metric!r} K value must exist in k_values={self.k_values}."
            )
        if prefix.strip().lower() not in {"precision", "recall", "ndcg", "hit_rate", "hitrate"}:
            raise ValueError(f"Unsupported monitor_metric prefix {prefix!r}.")


@dataclass(frozen=True)
class ResourceTelemetry:
    device: str
    batch_size: int
    embedding_dim: int
    host_interaction_arrays_mb: float
    host_sampler_csr_mb: float
    peak_cuda_allocated_mb: float | None
    peak_cuda_reserved_mb: float | None


@dataclass(frozen=True)
class TrainingEpochMetrics:
    epoch: int
    duration_seconds: float
    sampling_duration_seconds: float
    mean_total_loss: float
    mean_ranking_loss: float
    mean_reg_loss: float
    trained_triples: int
    skipped_no_candidate_triples: int
    validation_result: EvaluationResult | None
    monitored_score: float | None
    telemetry: ResourceTelemetry


@dataclass(frozen=True)
class TrainingRunResult:
    model: BprMatrixFactorization
    config: BprTrainingConfig
    epochs_completed: int
    stopped_early: bool
    interrupted: bool
    best_epoch: int | None
    best_monitored_score: float | None
    best_validation_result: EvaluationResult | None
    epoch_history: tuple[TrainingEpochMetrics, ...]
    checkpoint_paths: tuple[Path, ...]


def _capture_rng_states(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_states(rng_states: dict[str, Any], device: torch.device) -> None:
    cpu_state = rng_states.get("torch_cpu")
    if isinstance(cpu_state, torch.Tensor):
        torch.set_rng_state(cpu_state)
    if device.type == "cuda" and torch.cuda.is_available():
        cuda_states = rng_states.get("torch_cuda_all")
        if isinstance(cuda_states, list) and len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def save_training_checkpoint(
    checkpoint_path: Path,
    model: BprMatrixFactorization,
    optimizer: torch.optim.Optimizer,
    config: BprTrainingConfig,
    epoch: int,
    best_epoch: int | None,
    best_monitored_score: float | None,
    best_model_state_dict: dict[str, torch.Tensor] | None,
    best_validation_result: EvaluationResult | None,
    epochs_without_improvement: int,
    epoch_history: list[TrainingEpochMetrics],
) -> Path:
    """
    Atomically writes a resumable training checkpoint via temporary file + `os.replace`.
    """
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_name(f"{checkpoint_path.name}.tmp.{os.getpid()}")

    cpu_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    cfg_dict = asdict(config)
    if cfg_dict["checkpoint_dir"] is not None:
        cfg_dict["checkpoint_dir"] = str(cfg_dict["checkpoint_dir"])

    payload = {
        "checkpoint_format": CHECKPOINT_FORMAT_VERSION,
        "epoch": int(epoch),
        "num_users": int(model.config.num_users),
        "num_items": int(model.config.num_items),
        "embedding_dim": int(model.config.embedding_dim),
        "config": cfg_dict,
        "model_state_dict": cpu_model_state,
        "optimizer_state_dict": optimizer.state_dict(),
        "best_epoch": best_epoch,
        "best_monitored_score": best_monitored_score,
        "best_model_state_dict": best_model_state_dict,
        "best_validation_result": best_validation_result,
        "epochs_without_improvement": int(epochs_without_improvement),
        "epoch_history": list(epoch_history),
        "rng_states": _capture_rng_states(model.device),
    }

    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, checkpoint_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return checkpoint_path


def load_training_checkpoint(
    checkpoint_path: Path,
    expected_num_users: int,
    expected_num_items: int,
    expected_embedding_dim: int,
) -> dict[str, Any]:
    """
    Loads and strictly validates a saved training checkpoint before restoration,
    rejecting incompatible model shapes or corrupted/unknown checkpoint formats.
    """
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("Invalid checkpoint payload: expected dict.")
    if payload.get("checkpoint_format") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format {payload.get('checkpoint_format')!r}; "
            f"expected {CHECKPOINT_FORMAT_VERSION!r}."
        )

    required_keys = (
        "epoch",
        "num_users",
        "num_items",
        "embedding_dim",
        "model_state_dict",
        "optimizer_state_dict",
        "epochs_without_improvement",
        "rng_states",
    )
    missing = [k for k in required_keys if k not in payload]
    if missing:
        raise ValueError(f"Checkpoint missing required keys: {missing}")

    if int(payload["embedding_dim"]) != int(expected_embedding_dim):
        raise ValueError(
            f"Incompatible checkpoint embedding_dim={payload['embedding_dim']} "
            f"(expected {expected_embedding_dim})."
        )
    if (
        int(payload["num_users"]) != int(expected_num_users)
        or int(payload["num_items"]) != int(expected_num_items)
    ):
        raise ValueError(
            f"Incompatible checkpoint shape ({payload['num_users']}, {payload['num_items']}); "
            f"expected ({expected_num_users}, {expected_num_items})."
        )

    return payload


def train_bpr_model(
    dataset: CompactBprDataset,
    sampler: BprNegativeSampler,
    config: BprTrainingConfig,
    resume_from_checkpoint: Path | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_epoch_end: Callable[[TrainingEpochMetrics], None] | None = None,
) -> TrainingRunResult:
    """
    Executes reproducible BPR Matrix Factorization training over training positives,
    evaluating periodically on held-out validation positives (never test), with
    early stopping, best-state restoration, and atomic checkpoint recovery.
    """
    stats = dataset.stats
    model_cfg = BprModelConfig(
        num_users=stats.user_count,
        num_items=stats.item_count,
        embedding_dim=config.embedding_dim,
        l2_reg=config.l2_reg,
        learning_rate=config.learning_rate,
        seed=config.seed,
        device=config.device,
    )
    model = BprMatrixFactorization(model_cfg)
    optimizer = model.create_adam_optimizer(learning_rate=config.learning_rate)
    device = model.device

    start_epoch = 1
    best_epoch: int | None = None
    best_score: float | None = None
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_val_result: EvaluationResult | None = None
    epochs_no_improve = 0
    history: list[TrainingEpochMetrics] = []
    written_checkpoints: list[Path] = []

    if resume_from_checkpoint is not None:
        ckpt = load_training_checkpoint(
            resume_from_checkpoint,
            expected_num_users=stats.user_count,
            expected_num_items=stats.item_count,
            expected_embedding_dim=config.embedding_dim,
        )
        model.load_state_dict(
            {k: v.to(device) for k, v in ckpt["model_state_dict"].items()}
        )
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        _restore_rng_states(ckpt["rng_states"], device)
        start_epoch = int(ckpt["epoch"]) + 1
        best_epoch = ckpt.get("best_epoch")
        best_score = ckpt.get("best_monitored_score")
        best_state_dict = ckpt.get("best_model_state_dict")
        best_val_result = ckpt.get("best_validation_result")
        epochs_no_improve = int(ckpt.get("epochs_without_improvement", 0))
        history = list(ckpt.get("epoch_history", []))

    host_data_mb = stats.estimated_memory_mb
    host_sampler_mb = round(sampler.memory_bytes / (1024.0 * 1024.0), 3)

    stopped_early = False
    interrupted = False

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(start_epoch, config.epochs + 1):
        if should_stop is not None and should_stop():
            interrupted = True
            break

        epoch_start = time.perf_counter()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        model.train()
        total_loss_sum = 0.0
        rank_loss_sum = 0.0
        reg_loss_sum = 0.0
        trained_triples = 0
        skipped_triples = 0
        sampling_seconds = 0.0

        neg_rng = np.random.default_rng(int(config.seed) * 100_003 + epoch)

        try:
            for step_idx, (batch_u_pos, batch_i_pos) in enumerate(
                dataset.iter_positive_batches(
                    batch_size=config.batch_size,
                    seed=config.seed,
                    epoch=epoch - 1,
                    shuffle=True,
                )
            ):
                if should_stop is not None and should_stop():
                    interrupted = True
                    break

                for _neg_round in range(config.num_negatives):
                    t_samp0 = time.perf_counter()
                    sample = sampler.sample_batch(
                        batch_u_pos,
                        batch_i_pos,
                        rng=neg_rng,
                        step_offset=step_idx,
                    )
                    sampling_seconds += time.perf_counter() - t_samp0
                    skipped_triples += sample.skipped_no_candidate_count
                    n_valid = len(sample.user_idx)
                    if n_valid == 0:
                        continue

                    u_t = torch.as_tensor(sample.user_idx, dtype=torch.long, device=device)
                    p_t = torch.as_tensor(sample.pos_item_idx, dtype=torch.long, device=device)
                    n_t = torch.as_tensor(sample.neg_item_idx, dtype=torch.long, device=device)

                    optimizer.zero_grad(set_to_none=True)
                    total_loss, rank_loss, reg_loss = model.compute_bpr_loss(u_t, p_t, n_t)
                    if not torch.isfinite(total_loss):
                        raise FloatingPointError(f"Non-finite BPR loss encountered at epoch {epoch}.")
                    total_loss.backward()
                    optimizer.step()

                    total_loss_sum += float(total_loss.item()) * n_valid
                    rank_loss_sum += float(rank_loss.item()) * n_valid
                    reg_loss_sum += float(reg_loss.item()) * n_valid
                    trained_triples += n_valid

                if interrupted:
                    break
        except KeyboardInterrupt:
            interrupted = True

        if interrupted:
            if config.checkpoint_dir is not None:
                ckpt_last = save_training_checkpoint(
                    checkpoint_path=config.checkpoint_dir / "last.pt",
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    epoch=max(0, epoch - 1),
                    best_epoch=best_epoch,
                    best_monitored_score=best_score,
                    best_model_state_dict=best_state_dict,
                    best_validation_result=best_val_result,
                    epochs_without_improvement=epochs_no_improve,
                    epoch_history=history,
                )
                if ckpt_last not in written_checkpoints:
                    written_checkpoints.append(ckpt_last)
            break

        val_result: EvaluationResult | None = None
        monitored_score: float | None = None
        if epoch % config.val_interval == 0:
            val_result = evaluate_topk_on_split(
                model=model,
                dataset=dataset,
                eval_split=dataset.val,
                split_name="validation",
                k_values=config.k_values,
                user_batch_size=config.eval_user_batch_size,
                max_eval_users=config.max_eval_users,
                eval_seed=config.seed,
            )
            if val_result.evaluated_user_count > 0:
                monitored_score = val_result.get_metric(config.monitor_metric)
                if best_score is None or monitored_score > best_score + 1e-12:
                    best_score = monitored_score
                    best_epoch = epoch
                    best_val_result = val_result
                    best_state_dict = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
            peak_alloc_mb: float | None = round(
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 4
            )
            peak_res_mb: float | None = round(
                float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0), 4
            )
        else:
            peak_alloc_mb = None
            peak_res_mb = None

        duration = time.perf_counter() - epoch_start
        denom = float(max(1, trained_triples))
        epoch_rec = TrainingEpochMetrics(
            epoch=epoch,
            duration_seconds=round(duration, 4),
            sampling_duration_seconds=round(sampling_seconds, 4),
            mean_total_loss=total_loss_sum / denom if trained_triples > 0 else 0.0,
            mean_ranking_loss=rank_loss_sum / denom if trained_triples > 0 else 0.0,
            mean_reg_loss=reg_loss_sum / denom if trained_triples > 0 else 0.0,
            trained_triples=trained_triples,
            skipped_no_candidate_triples=skipped_triples,
            validation_result=val_result,
            monitored_score=monitored_score,
            telemetry=ResourceTelemetry(
                device=device.type,
                batch_size=config.batch_size,
                embedding_dim=config.embedding_dim,
                host_interaction_arrays_mb=host_data_mb,
                host_sampler_csr_mb=host_sampler_mb,
                peak_cuda_allocated_mb=peak_alloc_mb,
                peak_cuda_reserved_mb=peak_res_mb,
            ),
        )
        history.append(epoch_rec)
        if on_epoch_end is not None:
            on_epoch_end(epoch_rec)

        if config.checkpoint_dir is not None:
            ckpt_last = save_training_checkpoint(
                checkpoint_path=config.checkpoint_dir / "last.pt",
                model=model,
                optimizer=optimizer,
                config=config,
                epoch=epoch,
                best_epoch=best_epoch,
                best_monitored_score=best_score,
                best_model_state_dict=best_state_dict,
                best_validation_result=best_val_result,
                epochs_without_improvement=epochs_no_improve,
                epoch_history=history,
            )
            if ckpt_last not in written_checkpoints:
                written_checkpoints.append(ckpt_last)

            if best_epoch == epoch:
                ckpt_best = save_training_checkpoint(
                    checkpoint_path=config.checkpoint_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    epoch=epoch,
                    best_epoch=best_epoch,
                    best_monitored_score=best_score,
                    best_model_state_dict=best_state_dict,
                    best_validation_result=best_val_result,
                    epochs_without_improvement=epochs_no_improve,
                    epoch_history=history,
                )
                if ckpt_best not in written_checkpoints:
                    written_checkpoints.append(ckpt_best)

            if config.save_every_epoch:
                ckpt_ep = save_training_checkpoint(
                    checkpoint_path=config.checkpoint_dir / f"epoch_{epoch}.pt",
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    epoch=epoch,
                    best_epoch=best_epoch,
                    best_monitored_score=best_score,
                    best_model_state_dict=best_state_dict,
                    best_validation_result=best_val_result,
                    epochs_without_improvement=epochs_no_improve,
                    epoch_history=history,
                )
                if ckpt_ep not in written_checkpoints:
                    written_checkpoints.append(ckpt_ep)

        if (
            val_result is not None
            and val_result.evaluated_user_count > 0
            and epochs_no_improve >= config.early_stopping_patience
        ):
            stopped_early = True
            break

    # Always restore best model weights before returning
    if best_state_dict is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})

    return TrainingRunResult(
        model=model,
        config=config,
        epochs_completed=len(history),
        stopped_early=stopped_early,
        interrupted=interrupted,
        best_epoch=best_epoch,
        best_monitored_score=best_score,
        best_validation_result=best_val_result,
        epoch_history=tuple(history),
        checkpoint_paths=tuple(written_checkpoints),
    )
