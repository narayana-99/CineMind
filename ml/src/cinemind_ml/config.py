from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

TOKENIZER_VERSION = "cinemind-tok-v1"
STOP_WORDS_VERSION = "en-v1"


@dataclass(frozen=True)
class DatasetPathsConfig:
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    reports_dir: Path
    tmdb_metadata_path: Path | None = None


@dataclass(frozen=True)
class IngestionConfig:
    chunk_size: int = 250_000
    profile_python_memory: bool = False

    def __post_init__(self) -> None:
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1.")


@dataclass(frozen=True)
class CollisionConfig:
    positive_rating_threshold: float = 3.5
    exclude_threshold_straddling_conflicts: bool = True

    def __post_init__(self) -> None:
        if not (0.5 <= self.positive_rating_threshold <= 5.0):
            raise ValueError("positive_rating_threshold must be in [0.5, 5.0].")


@dataclass(frozen=True)
class SplitConfig:
    train_ratio: float = 0.80
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    min_user_positives: int = 5
    seed: int = 42

    def __post_init__(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")
        if self.train_ratio <= 0 or self.val_ratio < 0 or self.test_ratio < 0:
            raise ValueError("Split ratios must be valid non-negative proportions.")
        if self.min_user_positives < 1:
            raise ValueError("min_user_positives must be >= 1.")


@dataclass(frozen=True)
class TokenizerConfig:
    version: str = TOKENIZER_VERSION
    lowercase: bool = True
    min_token_length: int = 2
    max_token_length: int = 48
    remove_stop_words: bool = True
    stop_words_version: str = STOP_WORDS_VERSION
    extra_stop_words: tuple[str, ...] = field(default_factory=tuple)
    ngram_range: tuple[int, int] = (1, 1)
    strip_apostrophes: bool = True

    def __post_init__(self) -> None:
        if self.min_token_length < 1 or self.max_token_length < self.min_token_length:
            raise ValueError("Invalid token length bounds.")
        if self.ngram_range not in ((1, 1), (1, 2)):
            raise ValueError("ngram_range must be (1, 1) or (1, 2).")

    def to_ts_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "version": self.version,
            "lowercase": self.lowercase,
            "minTokenLength": self.min_token_length,
            "maxTokenLength": self.max_token_length,
            "removeStopWords": self.remove_stop_words,
            "stopWordsVersion": self.stop_words_version,
            "ngramRange": [self.ngram_range[0], self.ngram_range[1]],
            "stripApostrophes": self.strip_apostrophes,
        }
        if self.extra_stop_words:
            payload["extraStopWords"] = list(self.extra_stop_words)
        return payload


@dataclass(frozen=True)
class TfIdfConfig:
    version_tag: str = "tfidf-prep-v1.0.0"
    min_df: int = 3
    max_df_ratio: float = 0.60
    max_vocab_size: int = 25_000

    def __post_init__(self) -> None:
        if self.min_df < 1:
            raise ValueError("min_df must be >= 1.")
        if not (0.0 < self.max_df_ratio <= 1.0):
            raise ValueError("max_df_ratio must be in (0, 1].")
        if self.max_vocab_size < 1:
            raise ValueError("max_vocab_size must be >= 1.")


@dataclass(frozen=True)
class PrepConfig:
    paths: DatasetPathsConfig
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    collisions: CollisionConfig = field(default_factory=CollisionConfig)
    splitting: SplitConfig = field(default_factory=SplitConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    tfidf: TfIdfConfig = field(default_factory=TfIdfConfig)


def _resolve_optional_path(raw: str | None, base_dir: Path) -> Path | None:
    if raw is None or not str(raw).strip():
        return None
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (base_dir / candidate).resolve()


def _resolve_path(raw: str, base_dir: Path) -> Path:
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (base_dir / candidate).resolve()


def load_prep_config(config_path: Path, workspace_root: Path | None = None) -> PrepConfig:
    raw_text = config_path.read_text(encoding="utf-8")
    data: dict[str, Any] = yaml.safe_load(raw_text) or {}
    base_dir = workspace_root or config_path.resolve().parent.parent

    paths_raw = data.get("paths", {})
    paths = DatasetPathsConfig(
        raw_dir=_resolve_path(paths_raw["raw_dir"], base_dir),
        interim_dir=_resolve_path(paths_raw["interim_dir"], base_dir),
        processed_dir=_resolve_path(paths_raw["processed_dir"], base_dir),
        reports_dir=_resolve_path(paths_raw["reports_dir"], base_dir),
        tmdb_metadata_path=_resolve_optional_path(
            paths_raw.get("tmdb_metadata_path"), base_dir
        ),
    )

    ing_raw = data.get("ingestion", {})
    col_raw = data.get("collisions", {})
    split_raw = data.get("splitting", {})
    tok_raw = data.get("tokenizer", {})
    tfidf_raw = data.get("tfidf", {})

    ngram_raw = tok_raw.get("ngram_range", [1, 1])
    ngram_tuple = (int(ngram_raw[0]), int(ngram_raw[1]))

    return PrepConfig(
        paths=paths,
        ingestion=IngestionConfig(
            chunk_size=int(ing_raw.get("chunk_size", 250_000)),
            profile_python_memory=bool(ing_raw.get("profile_python_memory", False)),
        ),
        collisions=CollisionConfig(
            positive_rating_threshold=float(col_raw.get("positive_rating_threshold", 3.5)),
            exclude_threshold_straddling_conflicts=bool(
                col_raw.get("exclude_threshold_straddling_conflicts", True)
            ),
        ),
        splitting=SplitConfig(
            train_ratio=float(split_raw.get("train_ratio", 0.80)),
            val_ratio=float(split_raw.get("val_ratio", 0.10)),
            test_ratio=float(split_raw.get("test_ratio", 0.10)),
            min_user_positives=int(split_raw.get("min_user_positives", 5)),
            seed=int(split_raw.get("seed", 42)),
        ),
        tokenizer=TokenizerConfig(
            version=str(tok_raw.get("version", TOKENIZER_VERSION)),
            lowercase=bool(tok_raw.get("lowercase", True)),
            min_token_length=int(tok_raw.get("min_token_length", 2)),
            max_token_length=int(tok_raw.get("max_token_length", 48)),
            remove_stop_words=bool(tok_raw.get("remove_stop_words", True)),
            stop_words_version=str(tok_raw.get("stop_words_version", STOP_WORDS_VERSION)),
            extra_stop_words=tuple(str(w) for w in tok_raw.get("extra_stop_words", [])),
            ngram_range=ngram_tuple,
            strip_apostrophes=bool(tok_raw.get("strip_apostrophes", True)),
        ),
        tfidf=TfIdfConfig(
            version_tag=str(tfidf_raw.get("version_tag", "tfidf-prep-v1.0.0")),
            min_df=int(tfidf_raw.get("min_df", 3)),
            max_df_ratio=float(tfidf_raw.get("max_df_ratio", 0.60)),
            max_vocab_size=int(tfidf_raw.get("max_vocab_size", 25_000)),
        ),
    )
