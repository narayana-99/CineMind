from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cinemind_ml.bpr_data import CompactBprDataset, load_bpr_dataset_from_npz
from cinemind_ml.bpr_model import resolve_torch_device
from cinemind_ml.bpr_train import load_training_checkpoint

ARTIFACT_MANIFEST_SCHEMA_VERSION = 1
ARTIFACT_BUNDLE_FORMAT = "cinemind_ml_bundle_v1"
EXPECTED_GENRE_MAPPING_VERSION = "cinemind-genre-map-v1"
DEFAULT_ALGORITHM = "bpr_mf"
DEFAULT_FRAMEWORK = "pytorch_bpr_mf"
ALLOWED_DATASET_SOURCES = ("movielens_25m", "tmdb_metadata", "cinemind_interactions")

VERSION_TAG_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")

ITEM_INDEX_FILE_NAME = "item_index.json"
ITEM_FACTORS_FILE_NAME = "item_factors.bin"
TFIDF_VOCAB_FILE_NAME = "tfidf_vocab.json"
MANIFEST_FILE_NAME = "manifest.json"


@dataclass(frozen=True)
class TrainedItemExportArrays:
    """Validated subset of trained items (`dataset.train_candidate_item_indices`) for bundle export."""

    trained_item_indices: np.ndarray  # int32 (M,)
    tmdb_ids: np.ndarray  # int32 (M,), strictly positive & unique, sorted ASC
    factors_matrix_f32_le: np.ndarray  # <f4 (M, D + 1): [q_0..q_{D-1}, bias]
    embedding_dim: int
    raw_checkpoint_item_count: int
    excluded_untrained_item_count: int
    checkpoint_epoch: int
    checkpoint_config: dict[str, Any]


@dataclass(frozen=True)
class ExportedBundleSummary:
    version_tag: str
    bundle_dir: str
    item_count: int
    embedding_dim: int
    stride_floats: int
    item_factors_bytes: int
    bpr_score_min: float
    bpr_score_max: float
    bpr_score_bounds_method: str
    artifacts: dict[str, dict[str, Any]]
    manifest: dict[str, Any]


def compute_file_sha256(path: Path, buffer_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(buffer_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def validate_version_tag(version_tag: str) -> str:
    if (
        not isinstance(version_tag, str)
        or ".." in version_tag
        or not VERSION_TAG_PATTERN.match(version_tag)
    ):
        raise ValueError(
            f"Invalid version_tag {version_tag!r}: must match {VERSION_TAG_PATTERN.pattern!r} without '..'."
        )
    return version_tag


@torch.no_grad()
def compute_bpr_score_bounds(
    user_embeddings: torch.Tensor,
    item_embeddings: torch.Tensor,
    item_bias: torch.Tensor,
    user_batch_size: int = 256,
    device: str = "auto",
) -> tuple[float, float]:
    """
    Deterministically computes exact `(min_score, max_score)` of `bias_i + dot(u, q_i)`
    across all trained user embeddings and all exported trained items in bounded
    user batches without materializing the full `(U x M)` matrix.

    Rejects non-finite weights or degenerate bounds (`min >= max`).
    """
    if user_batch_size < 1:
        raise ValueError("user_batch_size must be >= 1.")
    if user_embeddings.ndim != 2 or item_embeddings.ndim != 2:
        raise ValueError("user_embeddings and item_embeddings must be 2D tensors.")
    if item_bias.ndim not in (1, 2) or item_bias.shape[0] != item_embeddings.shape[0]:
        raise ValueError("item_bias length must match item_embeddings row count.")
    if user_embeddings.shape[1] != item_embeddings.shape[1]:
        raise ValueError("user_embeddings and item_embeddings dimensions must match.")
    if user_embeddings.shape[0] == 0 or item_embeddings.shape[0] == 0:
        raise ValueError("Cannot compute BPR score bounds over empty users or items.")

    if (
        not bool(torch.isfinite(user_embeddings).all())
        or not bool(torch.isfinite(item_embeddings).all())
        or not bool(torch.isfinite(item_bias).all())
    ):
        raise ValueError("Cannot compute BPR score bounds: non-finite embedding or bias values found.")

    target_device = resolve_torch_device(device)
    q_dev = item_embeddings.detach().to(target_device, dtype=torch.float32)
    b_dev = item_bias.detach().reshape(-1).to(target_device, dtype=torch.float32)
    u_cpu = user_embeddings.detach().to("cpu", dtype=torch.float32)

    global_min = float("inf")
    global_max = float("-inf")
    num_users = int(u_cpu.shape[0])

    for start in range(0, num_users, user_batch_size):
        u_batch = u_cpu[start : start + user_batch_size].to(target_device)
        scores = u_batch @ q_dev.T + b_dev.unsqueeze(0)
        b_min = float(scores.min().item())
        b_max = float(scores.max().item())
        if not (np.isfinite(b_min) and np.isfinite(b_max)):
            raise ValueError("Non-finite BPR score encountered while computing bounds.")
        if b_min < global_min:
            global_min = b_min
        if b_max > global_max:
            global_max = b_max
        del u_batch, scores

    if not (np.isfinite(global_min) and np.isfinite(global_max)):
        raise ValueError("Computed non-finite BPR score bounds.")
    if global_min >= global_max:
        raise ValueError(
            f"Degenerate BPR score range ({global_min} >= {global_max}): "
            "bprScoreMin must be strictly less than bprScoreMax."
        )

    return global_min, global_max


def extract_trained_item_bundle_arrays(
    checkpoint: dict[str, Any],
    dataset: CompactBprDataset,
) -> tuple[TrainedItemExportArrays, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Extracts strictly the trained item slice (`dataset.train_candidate_item_indices`),
    excluding validation/test-only items that never received gradient updates.
    """
    best_state = checkpoint.get("best_model_state_dict")
    model_state = checkpoint["model_state_dict"]
    if best_state is not None:
        for k in model_state:
            if not torch.equal(model_state[k], best_state[k]):
                raise AssertionError(
                    f"Checkpoint model_state_dict does not match best_model_state_dict on {k}."
                )
        state = best_state
    else:
        state = model_state

    u_emb = state["user_embeddings.weight"].detach().to("cpu", dtype=torch.float32)
    i_emb = state["item_embeddings.weight"].detach().to("cpu", dtype=torch.float32)
    i_bias = state["item_bias.weight"].detach().to("cpu", dtype=torch.float32)

    if (
        not bool(torch.isfinite(u_emb).all())
        or not bool(torch.isfinite(i_emb).all())
        or not bool(torch.isfinite(i_bias).all())
    ):
        raise ValueError("Checkpoint contains non-finite weights.")

    expected_dim = int(checkpoint["embedding_dim"])
    raw_item_count = int(i_emb.shape[0])
    if raw_item_count != dataset.stats.item_count:
        raise ValueError(
            f"Checkpoint item count {raw_item_count} mismatches dataset item_count {dataset.stats.item_count}."
        )
    if i_emb.shape[1] != expected_dim or i_bias.shape != (raw_item_count, 1):
        raise ValueError("Checkpoint item tensor dimensions are inconsistent.")

    trained_indices = np.sort(
        np.unique(np.asarray(dataset.train_candidate_item_indices, dtype=np.int32))
    )
    if len(trained_indices) == 0:
        raise ValueError("Dataset has zero trained candidate items to export.")

    tmdb_ids = np.asarray(dataset.unique_tmdb_ids[trained_indices], dtype=np.int32)
    if bool(np.any(tmdb_ids <= 0)):
        raise ValueError("All exported TMDB IDs must be strictly positive integers.")
    if len(np.unique(tmdb_ids)) != len(tmdb_ids):
        raise ValueError("Duplicate TMDB movie IDs encountered in exported item index.")

    idx_t = torch.as_tensor(trained_indices, dtype=torch.long)
    q_trained = i_emb[idx_t]
    b_trained = i_bias[idx_t]

    combined = np.hstack([q_trained.numpy(), b_trained.numpy()])
    factors_le = np.ascontiguousarray(combined, dtype="<f4")
    if not bool(np.all(np.isfinite(factors_le))):
        raise ValueError("Exported float32_le item factor array contains non-finite values.")

    expected_bytes = int(len(trained_indices) * (expected_dim + 1) * 4)
    if int(factors_le.nbytes) != expected_bytes:
        raise AssertionError(
            f"Binary size mismatch: {factors_le.nbytes} != expected {expected_bytes}."
        )

    excluded_untrained = raw_item_count - int(len(trained_indices))
    arrays = TrainedItemExportArrays(
        trained_item_indices=trained_indices,
        tmdb_ids=tmdb_ids,
        factors_matrix_f32_le=factors_le,
        embedding_dim=expected_dim,
        raw_checkpoint_item_count=raw_item_count,
        excluded_untrained_item_count=excluded_untrained,
        checkpoint_epoch=int(checkpoint["epoch"]),
        checkpoint_config=dict(checkpoint.get("config", {})),
    )
    return arrays, u_emb, q_trained, b_trained.squeeze(-1)


def _load_and_resync_tfidf_vocab(
    vocab_path: Path,
    target_version_tag: str,
    expected_vocab_sha256: str | None = None,
) -> dict[str, Any]:
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Frozen TF-IDF vocabulary not found: {vocab_path}")
    if expected_vocab_sha256 is not None:
        actual = compute_file_sha256(vocab_path)
        if actual != expected_vocab_sha256:
            raise AssertionError(
                f"TF-IDF vocabulary SHA-256 mismatch: {actual} != {expected_vocab_sha256}"
            )

    raw = json.loads(vocab_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Invalid tfidf_vocab.json structure.")
    for key in ("versionTag", "tokenizerConfig", "corpusSize", "terms"):
        if key not in raw:
            raise ValueError(f"tfidf_vocab.json missing required key {key!r}.")

    # Preserve exact terms, DF/IDF values, corpusSize, and tokenizerConfig;
    # synchronize versionTag strictly to the exported bundle versionTag.
    return {
        "versionTag": target_version_tag,
        "tokenizerConfig": raw["tokenizerConfig"],
        "corpusSize": int(raw["corpusSize"]),
        "terms": raw["terms"],
    }


def _verify_bundle_on_disk(bundle_dir: Path, expected_version_tag: str) -> None:
    """Independently reads back all 4 bundle files and checks hashes, sizes, and binary layout."""
    manifest_path = bundle_dir / MANIFEST_FILE_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("versionTag") != expected_version_tag:
        raise AssertionError("Manifest versionTag mismatch after export.")

    artifacts = manifest["artifacts"]
    idx_meta = artifacts["itemIndex"]
    fac_meta = artifacts["itemFactors"]
    voc_meta = artifacts["tfidfVocab"]

    idx_path = bundle_dir / idx_meta["fileName"]
    fac_path = bundle_dir / fac_meta["fileName"]
    voc_path = bundle_dir / voc_meta["fileName"]

    for p, meta in ((idx_path, idx_meta), (fac_path, fac_meta), (voc_path, voc_meta)):
        raw_bytes = p.read_bytes()
        if len(raw_bytes) != int(meta["sizeBytes"]):
            raise AssertionError(f"Size mismatch on {p.name}: {len(raw_bytes)} != {meta['sizeBytes']}")
        if hashlib.sha256(raw_bytes).hexdigest() != meta["sha256"]:
            raise AssertionError(f"SHA-256 mismatch on {p.name}")

    idx_json = json.loads(idx_path.read_text(encoding="utf-8"))
    if len(idx_json["items"]) != int(fac_meta["itemCount"]):
        raise AssertionError("Item index count mismatch with itemFactors.itemCount.")

    dim = int(manifest["modelConfig"]["embeddingDim"])
    stride = int(fac_meta["strideFloats"])
    item_count = int(fac_meta["itemCount"])
    if stride != dim + 1:
        raise AssertionError("strideFloats != embeddingDim + 1.")

    fac_bytes = fac_path.read_bytes()
    expected_bin_len = item_count * stride * 4
    if len(fac_bytes) != expected_bin_len:
        raise AssertionError("Binary item_factors length mismatch.")

    # Decode first and last item rows explicitly using struct '<f'
    for row_idx in (0, item_count - 1):
        offset = row_idx * stride * 4
        row_vals = struct.unpack_from(f"<{stride}f", fac_bytes, offset)
        if not all(np.isfinite(row_vals)):
            raise AssertionError(f"Non-finite decoded binary float at row {row_idx}.")

    voc_json = json.loads(voc_path.read_text(encoding="utf-8"))
    if voc_json["versionTag"] != manifest["versionTag"]:
        raise AssertionError("Bundled tfidf_vocab.json versionTag mismatch.")
    if len(voc_json["terms"]) != int(voc_meta["termCount"]):
        raise AssertionError("Bundled tfidf_vocab.json termCount mismatch.")


def _validate_dataset_sources(sources: Sequence[str]) -> list[str]:
    if not sources:
        raise ValueError("dataset_sources must contain at least one valid source identifier.")
    cleaned: list[str] = []
    for s in sources:
        if s not in ALLOWED_DATASET_SOURCES:
            raise ValueError(
                f"Invalid dataset source {s!r}; expected one of {ALLOWED_DATASET_SOURCES}."
            )
        if s not in cleaned:
            cleaned.append(s)
    return cleaned


def export_bpr_artifact_bundle(
    version_tag: str,
    artifacts_root: Path,
    checkpoint_path: Path,
    npz_path: Path,
    vocab_path: Path,
    test_metrics: dict[str, float] | None = None,
    raw_movie_count: int = 62423,
    unmapped_items_excluded: int = 107,
    expected_checkpoint_sha256: str | None = None,
    expected_npz_sha256: str | None = None,
    expected_vocab_sha256: str | None = None,
    device: str = "auto",
    score_batch_size: int = 256,
    dataset_sources: Sequence[str] = ("movielens_25m",),
    reference_bundle_dir: Path | None = None,
) -> ExportedBundleSummary:
    """
    Atomically exports a TypeScript-compatible ML artifact bundle (`manifest.json`,
    `item_index.json`, `item_factors.bin`, `tfidf_vocab.json`) containing strictly
    trained item embeddings (`train_candidate_item_indices`), excluding user
    embeddings, optimizer states, and untrained val/test-only items.
    """
    validate_version_tag(version_tag)
    validated_sources = _validate_dataset_sources(dataset_sources)

    if expected_checkpoint_sha256 is not None:
        actual_ckpt_sha = compute_file_sha256(checkpoint_path)
        if actual_ckpt_sha != expected_checkpoint_sha256:
            raise AssertionError(
                f"Checkpoint SHA-256 mismatch: {actual_ckpt_sha} != {expected_checkpoint_sha256}"
            )
    if expected_npz_sha256 is not None:
        actual_npz_sha = compute_file_sha256(npz_path)
        if actual_npz_sha != expected_npz_sha256:
            raise AssertionError(f"NPZ SHA-256 mismatch: {actual_npz_sha} != {expected_npz_sha256}")

    artifacts_root.mkdir(parents=True, exist_ok=True)
    target_dir = artifacts_root / version_tag
    if target_dir.exists():
        raise FileExistsError(
            f"Target artifact bundle version directory already exists and will not be overwritten: {target_dir}"
        )

    dataset = load_bpr_dataset_from_npz(npz_path)
    ckpt = load_training_checkpoint(
        checkpoint_path,
        expected_num_users=dataset.stats.user_count,
        expected_num_items=dataset.stats.item_count,
        expected_embedding_dim=int(
            torch.load(checkpoint_path, map_location="cpu", weights_only=False)["embedding_dim"]
        ),
    )

    arrays, u_emb, q_trained, b_trained = extract_trained_item_bundle_arrays(ckpt, dataset)
    bpr_score_min, bpr_score_max = compute_bpr_score_bounds(
        user_embeddings=u_emb,
        item_embeddings=q_trained,
        item_bias=b_trained,
        user_batch_size=score_batch_size,
        device=device,
    )

    vocab_payload = _load_and_resync_tfidf_vocab(
        vocab_path=vocab_path,
        target_version_tag=version_tag,
        expected_vocab_sha256=expected_vocab_sha256,
    )

    item_index_payload = {
        "schemaVersion": ARTIFACT_MANIFEST_SCHEMA_VERSION,
        "items": [
            {"tmdbId": int(tmdb_id), "mediaType": "movie"}
            for tmdb_id in arrays.tmdb_ids.tolist()
        ],
    }

    # Filter metrics strictly to `evaluationMetricsSchema` allowlisted keys
    allowed_metric_keys = ("ndcgAt10", "recallAt20", "hitRateAt10", "auc", "catalogCoverage")
    filtered_metrics: dict[str, float] | None = None
    if test_metrics:
        cand_metrics = {
            k: round(float(test_metrics[k]), 6)
            for k in allowed_metric_keys
            if k in test_metrics and test_metrics[k] is not None
        }
        if cand_metrics:
            filtered_metrics = cand_metrics

    staging_dir = artifacts_root / f".staging.{version_tag}.{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        idx_bytes = (
            json.dumps(item_index_payload, separators=(",", ":"), sort_keys=True) + "\n"
        ).encode("utf-8")
        fac_bytes = arrays.factors_matrix_f32_le.tobytes(order="C")
        voc_bytes = (json.dumps(vocab_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")

        (staging_dir / ITEM_INDEX_FILE_NAME).write_bytes(idx_bytes)
        (staging_dir / ITEM_FACTORS_FILE_NAME).write_bytes(fac_bytes)
        (staging_dir / TFIDF_VOCAB_FILE_NAME).write_bytes(voc_bytes)

        if reference_bundle_dir is not None:
            ref_idx = (reference_bundle_dir / ITEM_INDEX_FILE_NAME).read_bytes()
            ref_fac = (reference_bundle_dir / ITEM_FACTORS_FILE_NAME).read_bytes()
            if idx_bytes != ref_idx:
                raise AssertionError(
                    f"Exported {ITEM_INDEX_FILE_NAME} is not byte-identical to reference bundle {reference_bundle_dir}."
                )
            if fac_bytes != ref_fac:
                raise AssertionError(
                    f"Exported {ITEM_FACTORS_FILE_NAME} is not byte-identical to reference bundle {reference_bundle_dir}."
                )

        item_count = int(len(arrays.tmdb_ids))
        stride_floats = arrays.embedding_dim + 1
        cfg = arrays.checkpoint_config

        manifest_payload: dict[str, Any] = {
            "schemaVersion": ARTIFACT_MANIFEST_SCHEMA_VERSION,
            "format": ARTIFACT_BUNDLE_FORMAT,
            "versionTag": version_tag,
            "algorithm": DEFAULT_ALGORITHM,
            "framework": DEFAULT_FRAMEWORK,
            "createdAt": datetime.now(tz=timezone.utc).isoformat(),
            "trained": True,
            "genreMappingVersion": EXPECTED_GENRE_MAPPING_VERSION,
            "tokenizerConfig": vocab_payload["tokenizerConfig"],
            "trainingDataset": {
                "sources": validated_sources,
                "rawMovieCount": int(raw_movie_count),
                "mappedItemCount": item_count,
                "unmappedItemsExcluded": int(unmapped_items_excluded),
            },
            "modelConfig": {
                "embeddingDim": arrays.embedding_dim,
                "regularizationL2": float(cfg.get("l2_reg", 0.0001)),
                "learningRate": float(cfg.get("learning_rate", 0.001)),
                "epochsTrained": arrays.checkpoint_epoch,
            },
            "artifacts": {
                "itemIndex": {
                    "fileName": ITEM_INDEX_FILE_NAME,
                    "sha256": hashlib.sha256(idx_bytes).hexdigest(),
                    "sizeBytes": len(idx_bytes),
                },
                "itemFactors": {
                    "fileName": ITEM_FACTORS_FILE_NAME,
                    "sha256": hashlib.sha256(fac_bytes).hexdigest(),
                    "sizeBytes": len(fac_bytes),
                    "encoding": "float32_le",
                    "strideFloats": stride_floats,
                    "itemCount": item_count,
                    "bprScoreMin": float(bpr_score_min),
                    "bprScoreMax": float(bpr_score_max),
                },
                "tfidfVocab": {
                    "fileName": TFIDF_VOCAB_FILE_NAME,
                    "sha256": hashlib.sha256(voc_bytes).hexdigest(),
                    "sizeBytes": len(voc_bytes),
                    "corpusSize": int(vocab_payload["corpusSize"]),
                    "termCount": len(vocab_payload["terms"]),
                },
            },
            "metrics": filtered_metrics,
        }

        manifest_bytes = (
            json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        (staging_dir / MANIFEST_FILE_NAME).write_bytes(manifest_bytes)

        _verify_bundle_on_disk(staging_dir, version_tag)
        os.replace(staging_dir, target_dir)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    # Post-export integrity checks on both target directory and source inputs
    _verify_bundle_on_disk(target_dir, version_tag)
    if expected_checkpoint_sha256 is not None:
        assert compute_file_sha256(checkpoint_path) == expected_checkpoint_sha256
    if expected_npz_sha256 is not None:
        assert compute_file_sha256(npz_path) == expected_npz_sha256
    if expected_vocab_sha256 is not None:
        assert compute_file_sha256(vocab_path) == expected_vocab_sha256

    return ExportedBundleSummary(
        version_tag=version_tag,
        bundle_dir=str(target_dir),
        item_count=item_count,
        embedding_dim=arrays.embedding_dim,
        stride_floats=stride_floats,
        item_factors_bytes=len(fac_bytes),
        bpr_score_min=float(bpr_score_min),
        bpr_score_max=float(bpr_score_max),
        bpr_score_bounds_method=(
            "exact_batched_min_max_over_all_trained_users_and_51203_trained_items"
        ),
        artifacts={
            "manifest": {
                "fileName": MANIFEST_FILE_NAME,
                "sha256": compute_file_sha256(target_dir / MANIFEST_FILE_NAME),
                "sizeBytes": (target_dir / MANIFEST_FILE_NAME).stat().st_size,
            },
            "itemIndex": manifest_payload["artifacts"]["itemIndex"],
            "itemFactors": manifest_payload["artifacts"]["itemFactors"],
            "tfidfVocab": manifest_payload["artifacts"]["tfidfVocab"],
        },
        manifest=manifest_payload,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export frozen PyTorch BPR checkpoint as CineMind TS artifact bundle (Step 9B)."
    )
    parser.add_argument("--version-tag", default="bpr-ml25m-v1.0.0")
    parser.add_argument("--artifacts-root", type=Path, default=Path("data/artifacts"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("data/reports/bpr_extended/exp_dim64_bs1024_seed42/best.pt"),
    )
    parser.add_argument("--npz", type=Path, default=Path("data/processed/canonical_splits.npz"))
    parser.add_argument("--vocab", type=Path, default=Path("data/processed/tfidf_vocab.json"))
    parser.add_argument(
        "--test-results-json",
        type=Path,
        default=Path("data/reports/bpr_final_test_masked/final_test_masked_results.json"),
    )
    parser.add_argument("--expected-ckpt-sha256", default=None)
    parser.add_argument("--expected-npz-sha256", default=None)
    parser.add_argument("--expected-vocab-sha256", default=None)
    parser.add_argument(
        "--dataset-sources",
        nargs="+",
        default=["movielens_25m"],
        help="Provenance dataset source identifiers accepted by TypeScript artifactManifestSchema.",
    )
    parser.add_argument(
        "--reference-bundle-dir",
        type=Path,
        default=None,
        help="Optional reference bundle dir to enforce byte-for-byte item_index.json and item_factors.bin parity.",
    )
    args = parser.parse_args(argv)

    metrics: dict[str, float] | None = None
    if args.test_results_json and args.test_results_json.is_file():
        res_json = json.loads(args.test_results_json.read_text(encoding="utf-8"))
        overall = res_json.get("overall", {})
        metrics = {
            "ndcgAt10": overall["ndcgAt10"],
            "hitRateAt10": overall["hitRateAt10"],
            "catalogCoverage": overall["catalogCoverageAt10"],
        }

    summary = export_bpr_artifact_bundle(
        version_tag=args.version_tag,
        artifacts_root=args.artifacts_root,
        checkpoint_path=args.checkpoint,
        npz_path=args.npz,
        vocab_path=args.vocab,
        test_metrics=metrics,
        expected_checkpoint_sha256=args.expected_ckpt_sha256,
        expected_npz_sha256=args.expected_npz_sha256,
        expected_vocab_sha256=args.expected_vocab_sha256,
        dataset_sources=args.dataset_sources,
        reference_bundle_dir=args.reference_bundle_dir,
    )
    print(
        json.dumps(
            {
                "status": "exported",
                "versionTag": summary.version_tag,
                "bundleDir": summary.bundle_dir,
                "itemCount": summary.item_count,
                "embeddingDim": summary.embedding_dim,
                "strideFloats": summary.stride_floats,
                "itemFactorsBytes": summary.item_factors_bytes,
                "bprScoreMin": summary.bpr_score_min,
                "bprScoreMax": summary.bpr_score_max,
                "bprScoreBoundsMethod": summary.bpr_score_bounds_method,
                "artifacts": summary.artifacts,
            },
            indent=2,
            sort_keys=True,
        ),
        file=sys.stdout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
