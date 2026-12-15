from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cinemind_ml.bpr_data import load_bpr_dataset_from_npz
from cinemind_ml.bpr_model import BprMatrixFactorization, BprModelConfig
from cinemind_ml.bpr_train import BprTrainingConfig, save_training_checkpoint
from cinemind_ml.config import TfIdfConfig, TokenizerConfig
from cinemind_ml.export_bundle import (
    _verify_bundle_on_disk,
    compute_bpr_score_bounds,
    export_bpr_artifact_bundle,
    extract_trained_item_bundle_arrays,
)
from cinemind_ml.tfidf import build_frozen_tfidf_vocabulary


def _create_synthetic_bundle_inputs(tmp_path: Path) -> tuple[Path, Path, Path, np.ndarray]:
    """
    Creates synthetic prepared dataset with 3 users and 5 canonical items:
      - Items [101, 102, 103] appear in `train` (trained items -> exported)
      - Item 104 appears ONLY in `val`, Item 105 appears ONLY in `test` (excluded!)
    """
    npz_path = tmp_path / "canonical_splits.npz"
    np.savez(
        npz_path,
        train_user_id=np.array([1, 1, 2, 3], dtype=np.int32),
        train_tmdb_id=np.array([101, 102, 103, 101], dtype=np.int32),
        train_is_positive=np.array([True, False, True, True], dtype=np.bool_),
        val_user_id=np.array([2], dtype=np.int32),
        val_tmdb_id=np.array([104], dtype=np.int32),
        val_is_positive=np.array([True], dtype=np.bool_),
        test_user_id=np.array([3], dtype=np.int32),
        test_tmdb_id=np.array([105], dtype=np.int32),
        test_is_positive=np.array([True], dtype=np.bool_),
    )
    ds = load_bpr_dataset_from_npz(npz_path)

    model = BprMatrixFactorization(
        BprModelConfig(num_users=ds.stats.user_count, num_items=ds.stats.item_count, embedding_dim=32, seed=42, device="cpu")
    )
    with torch.no_grad():
        for u in range(ds.stats.user_count):
            model.user_embeddings.weight[u, :] = float(u + 1) * 0.25
        for i in range(ds.stats.item_count):
            model.item_embeddings.weight[i, :] = float(i + 1) * 0.1 - 0.15
            model.item_bias.weight[i, 0] = float(i) * 0.05 - 0.1

    ckpt_path = tmp_path / "best.pt"
    cfg = BprTrainingConfig(embedding_dim=32, batch_size=1024, device="cpu", seed=42)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    save_training_checkpoint(
        checkpoint_path=ckpt_path,
        model=model,
        optimizer=model.create_adam_optimizer(),
        config=cfg,
        epoch=5,
        best_epoch=5,
        best_monitored_score=0.5,
        best_model_state_dict=best_state,
        best_validation_result=None,
        epochs_without_improvement=0,
        epoch_history=[],
    )

    vocab = build_frozen_tfidf_vocabulary(
        [("Neon Matrix", "Cybernetic detective mystery"), ("Orbit Dawn", "Astronaut orbital station")],
        TfIdfConfig(version_tag="original-prep-tag-v1", min_df=1, max_df_ratio=1.0, max_vocab_size=32),
        TokenizerConfig(),
    )
    vocab_dir = tmp_path / "processed"
    vocab_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = vocab_dir / "tfidf_vocab.json"
    vocab_path.write_text(json.dumps(vocab.to_ts_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    expected_trained_tmdbs = np.array([101, 102, 103], dtype=np.int32)
    return ckpt_path, npz_path, vocab_path, expected_trained_tmdbs


def test_export_bundle_filters_trained_items_and_matches_ts_contract(tmp_path: Path) -> None:
    ckpt_path, npz_path, vocab_path, expected_tmdbs = _create_synthetic_bundle_inputs(tmp_path)
    artifacts_root = tmp_path / "artifacts"
    version_tag = "bpr-synth-v1.0.0"

    summary = export_bpr_artifact_bundle(
        version_tag=version_tag,
        artifacts_root=artifacts_root,
        checkpoint_path=ckpt_path,
        npz_path=npz_path,
        vocab_path=vocab_path,
        test_metrics={
            "ndcgAt10": 0.45,
            "hitRateAt10": 0.80,
            "catalogCoverage": 0.66,
            "precisionAt10": 0.30,  # Unsupported in strict TS manifest -> must be stripped!
            "recallAt10": 0.50,     # Unsupported in strict TS manifest -> must be stripped!
        },
        raw_movie_count=10,
        unmapped_items_excluded=1,
        device="cpu",
    )

    bundle_dir = Path(summary.bundle_dir)
    assert set(p.name for p in bundle_dir.iterdir()) == {
        "manifest.json",
        "item_index.json",
        "item_factors.bin",
        "tfidf_vocab.json",
    }

    # Trained-item filtering: ONLY [101, 102, 103] (excludes val-only 104 & test-only 105)
    idx_json = json.loads((bundle_dir / "item_index.json").read_text(encoding="utf-8"))
    assert idx_json["schemaVersion"] == 1
    assert idx_json["items"] == [
        {"tmdbId": int(x), "mediaType": "movie"} for x in expected_tmdbs.tolist()
    ]
    assert len({(i["mediaType"], i["tmdbId"]) for i in idx_json["items"]}) == 3

    # Exact float32_le binary layout & length (3 * 33 * 4 = 396 bytes)
    fac_bytes = (bundle_dir / "item_factors.bin").read_bytes()
    assert len(fac_bytes) == 3 * (32 + 1) * 4
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for row_idx in range(3):
        unpacked = struct.unpack_from("<33f", fac_bytes, row_idx * 33 * 4)
        expected_q = ckpt["best_model_state_dict"]["item_embeddings.weight"][row_idx].numpy()
        expected_b = float(ckpt["best_model_state_dict"]["item_bias.weight"][row_idx, 0].item())
        assert np.allclose(unpacked[:32], expected_q, atol=1e-7)
        assert unpacked[32] == pytest.approx(expected_b, abs=1e-7)

    # Vocabulary versionTag synchronized to manifest, without mutating original vocab file
    orig_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    bundle_vocab = json.loads((bundle_dir / "tfidf_vocab.json").read_text(encoding="utf-8"))
    assert orig_vocab["versionTag"] == "original-prep-tag-v1"
    assert bundle_vocab["versionTag"] == version_tag
    assert bundle_vocab["terms"] == orig_vocab["terms"]

    # Manifest strict compliance & exact checksums
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schemaVersion"] == 1
    assert manifest["format"] == "cinemind_ml_bundle_v1"
    assert manifest["trained"] is True
    assert manifest["trainingDataset"]["sources"] == ["movielens_25m"]
    assert set(manifest["metrics"].keys()) == {"ndcgAt10", "hitRateAt10", "catalogCoverage"}
    assert manifest["artifacts"]["itemFactors"]["bprScoreMin"] < manifest["artifacts"]["itemFactors"]["bprScoreMax"]
    for fname, art_key in (
        ("item_index.json", "itemIndex"),
        ("item_factors.bin", "itemFactors"),
        ("tfidf_vocab.json", "tfidfVocab"),
    ):
        raw = (bundle_dir / fname).read_bytes()
        assert manifest["artifacts"][art_key]["sizeBytes"] == len(raw)
        assert manifest["artifacts"][art_key]["sha256"] == hashlib.sha256(raw).hexdigest()


def test_export_bundle_refuses_overwrite_and_rejects_corrupt_or_degenerate_inputs(tmp_path: Path) -> None:
    ckpt_path, npz_path, vocab_path, _ = _create_synthetic_bundle_inputs(tmp_path)
    artifacts_root = tmp_path / "artifacts"

    export_bpr_artifact_bundle(
        version_tag="v1.0.0",
        artifacts_root=artifacts_root,
        checkpoint_path=ckpt_path,
        npz_path=npz_path,
        vocab_path=vocab_path,
        device="cpu",
    )

    # Refuses existing version directory
    with pytest.raises(FileExistsError):
        export_bpr_artifact_bundle(
            version_tag="v1.0.0",
            artifacts_root=artifacts_root,
            checkpoint_path=ckpt_path,
            npz_path=npz_path,
            vocab_path=vocab_path,
            device="cpu",
        )

    # Invalid version_tag rejected
    with pytest.raises(ValueError, match="Invalid version_tag"):
        export_bpr_artifact_bundle(
            version_tag="../escape",
            artifacts_root=artifacts_root,
            checkpoint_path=ckpt_path,
            npz_path=npz_path,
            vocab_path=vocab_path,
            device="cpu",
        )

    # Degenerate zero-range BPR scores rejected explicitly
    with pytest.raises(ValueError, match="Degenerate BPR score range"):
        compute_bpr_score_bounds(
            torch.zeros(4, 32),
            torch.zeros(3, 32),
            torch.zeros(3),
            device="cpu",
        )

    # Non-finite embeddings rejected explicitly
    bad_u = torch.zeros(2, 32)
    bad_u[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        compute_bpr_score_bounds(bad_u, torch.ones(2, 32), torch.zeros(2), device="cpu")

    # Corrupt bundle verification detects tampered file
    bundle_dir = artifacts_root / "v1.0.0"
    (bundle_dir / "item_factors.bin").write_bytes(b"\x00\x01\x02")
    with pytest.raises(AssertionError, match="Size mismatch"):
        _verify_bundle_on_disk(bundle_dir, "v1.0.0")


def test_extract_rejects_mismatched_dataset_or_non_finite_checkpoint(tmp_path: Path) -> None:
    ckpt_path, npz_path, _, _ = _create_synthetic_bundle_inputs(tmp_path)
    ds = load_bpr_dataset_from_npz(npz_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt["best_model_state_dict"]["item_embeddings.weight"][0, 0] = float("inf")
    with pytest.raises(AssertionError, match="does not match"):
        extract_trained_item_bundle_arrays(ckpt, ds)


def test_export_bundle_with_tmdb_provenance_and_reference_parity(tmp_path: Path) -> None:
    ckpt_path, npz_path, vocab_path_v1, _ = _create_synthetic_bundle_inputs(tmp_path)
    artifacts_root = tmp_path / "artifacts"

    export_bpr_artifact_bundle(
        version_tag="v1.0.0",
        artifacts_root=artifacts_root,
        checkpoint_path=ckpt_path,
        npz_path=npz_path,
        vocab_path=vocab_path_v1,
        device="cpu",
    )
    v1_dir = artifacts_root / "v1.0.0"

    # Build an enriched vocabulary with distinct terms while keeping identical BPR checkpoint/npz
    enriched_vocab_path = tmp_path / "tfidf_vocab_enriched.json"
    enriched_vocab = build_frozen_tfidf_vocabulary(
        [
            ("Toy Story", "cowboy spaceman room toys"),
            ("Ocean Mystery", "deep ocean submarine expedition"),
            ("Space Station", "rescue astronaut orbit"),
        ],
        TfIdfConfig(
            version_tag="enriched-staging",
            min_df=1,
            max_df_ratio=1.0,
            max_vocab_size=32,
        ),
        TokenizerConfig(),
    )
    enriched_vocab_path.write_text(
        json.dumps(enriched_vocab.to_ts_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    summary_v11 = export_bpr_artifact_bundle(
        version_tag="v1.1.0",
        artifacts_root=artifacts_root,
        checkpoint_path=ckpt_path,
        npz_path=npz_path,
        vocab_path=enriched_vocab_path,
        device="cpu",
        dataset_sources=("movielens_25m", "tmdb_metadata", "movielens_25m"),
        reference_bundle_dir=v1_dir,
    )

    v11_dir = artifacts_root / "v1.1.0"
    assert (v11_dir / "item_index.json").read_bytes() == (v1_dir / "item_index.json").read_bytes()
    assert (v11_dir / "item_factors.bin").read_bytes() == (v1_dir / "item_factors.bin").read_bytes()
    assert (v11_dir / "tfidf_vocab.json").read_bytes() != (v1_dir / "tfidf_vocab.json").read_bytes()

    assert summary_v11.manifest["versionTag"] == "v1.1.0"
    assert summary_v11.manifest["trainingDataset"]["sources"] == ["movielens_25m", "tmdb_metadata"]

    bundled_vocab = json.loads((v11_dir / "tfidf_vocab.json").read_text(encoding="utf-8"))
    assert bundled_vocab["versionTag"] == "v1.1.0"
    assert "spaceman" in bundled_vocab["terms"]

    # Invalid or empty dataset_sources rejected cleanly
    with pytest.raises(ValueError, match="at least one valid source"):
        export_bpr_artifact_bundle(
            version_tag="v1.1.1",
            artifacts_root=artifacts_root,
            checkpoint_path=ckpt_path,
            npz_path=npz_path,
            vocab_path=enriched_vocab_path,
            device="cpu",
            dataset_sources=(),
        )
    with pytest.raises(ValueError, match="Invalid dataset source"):
        export_bpr_artifact_bundle(
            version_tag="v1.1.1",
            artifacts_root=artifacts_root,
            checkpoint_path=ckpt_path,
            npz_path=npz_path,
            vocab_path=enriched_vocab_path,
            device="cpu",
            dataset_sources=("movielens_25m", "unknown_source"),
        )

    # Mismatched reference_bundle_dir is rejected and leaves no staging/target leftover
    bad_ref_dir = tmp_path / "bad_ref"
    bad_ref_dir.mkdir()
    (bad_ref_dir / "item_index.json").write_bytes((v1_dir / "item_index.json").read_bytes())
    (bad_ref_dir / "item_factors.bin").write_bytes(b"corrupt")
    with pytest.raises(AssertionError, match="not byte-identical to reference bundle"):
        export_bpr_artifact_bundle(
            version_tag="v1.1.2",
            artifacts_root=artifacts_root,
            checkpoint_path=ckpt_path,
            npz_path=npz_path,
            vocab_path=enriched_vocab_path,
            device="cpu",
            dataset_sources=("movielens_25m", "tmdb_metadata"),
            reference_bundle_dir=bad_ref_dir,
        )
    assert not (artifacts_root / "v1.1.2").exists()
    assert not any(p.name.startswith(".staging.") for p in artifacts_root.iterdir())


def test_workspace_v110_bundle_reconciles_with_v100_when_present() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    v100_dir = ml_root / "data" / "artifacts" / "bpr-ml25m-v1.0.0"
    v110_dir = ml_root / "data" / "artifacts" / "bpr-ml25m-v1.1.0"
    if not (v100_dir.is_dir() and v110_dir.is_dir()):
        pytest.skip("Local bpr-ml25m-v1.0.0 / v1.1.0 bundles not present.")

    _verify_bundle_on_disk(v110_dir, "bpr-ml25m-v1.1.0")
    assert (v110_dir / "item_index.json").read_bytes() == (v100_dir / "item_index.json").read_bytes()
    assert (v110_dir / "item_factors.bin").read_bytes() == (v100_dir / "item_factors.bin").read_bytes()

    m110 = json.loads((v110_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m110["trainingDataset"]["sources"] == ["movielens_25m", "tmdb_metadata"]
    assert m110["artifacts"]["itemFactors"]["itemCount"] == 51203
    assert m110["artifacts"]["tfidfVocab"]["termCount"] == 25000
    assert m110["artifacts"]["tfidfVocab"]["corpusSize"] == 51203

