from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SUPPORTED_EMBEDDING_DIMS: tuple[int, ...] = (32, 64)
DEFAULT_BATCH_SIZE_CANDIDATES: tuple[int, ...] = (1024, 2048)


@dataclass(frozen=True)
class BprModelConfig:
    num_users: int
    num_items: int
    embedding_dim: int = 64
    l2_reg: float = 1e-5
    learning_rate: float = 1e-3
    init_std: float = 0.01
    seed: int = 42
    device: str = "auto"
    allow_arbitrary_dim: bool = False

    def __post_init__(self) -> None:
        if self.num_users < 1 or self.num_items < 1:
            raise ValueError("num_users and num_items must both be >= 1.")
        if self.embedding_dim < 1:
            raise ValueError("embedding_dim must be >= 1.")
        if not self.allow_arbitrary_dim and self.embedding_dim not in SUPPORTED_EMBEDDING_DIMS:
            raise ValueError(
                f"embedding_dim must be one of {SUPPORTED_EMBEDDING_DIMS}, got {self.embedding_dim}."
            )
        if self.l2_reg < 0.0:
            raise ValueError("l2_reg must be >= 0.0.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0.0.")
        if self.init_std <= 0.0:
            raise ValueError("init_std must be > 0.0.")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be 'auto', 'cpu', or 'cuda'.")


def resolve_torch_device(requested: str = "auto") -> torch.device:
    """Resolves explicit CPU/CUDA execution device cleanly without silent fallback on explicit CUDA."""
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device explicitly requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unsupported device option: {requested!r}")


class BprMatrixFactorization(nn.Module):
    """
    PyTorch BPR Matrix Factorization model with user embeddings, item embeddings,
    and scalar item biases matching CineMind's TypeScript artifact binary layout
    (`[item_factor_0, ..., item_factor_{D-1}, item_bias]` in float32_le).
    """

    def __init__(self, config: BprModelConfig) -> None:
        super().__init__()
        self.config = config
        self.user_embeddings = nn.Embedding(config.num_users, config.embedding_dim)
        self.item_embeddings = nn.Embedding(config.num_items, config.embedding_dim)
        self.item_bias = nn.Embedding(config.num_items, 1)

        self.reset_parameters_deterministic(seed=config.seed, init_std=config.init_std)
        target_device = resolve_torch_device(config.device)
        self.to(target_device)

    @torch.no_grad()
    def reset_parameters_deterministic(self, seed: int, init_std: float = 0.01) -> None:
        """Initializes weights deterministically on CPU generator so CPU/CUDA share exact initial values."""
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        nn.init.normal_(self.user_embeddings.weight, mean=0.0, std=init_std, generator=gen)
        nn.init.normal_(self.item_embeddings.weight, mean=0.0, std=init_std, generator=gen)
        nn.init.zeros_(self.item_bias.weight)

    @property
    def device(self) -> torch.device:
        return self.user_embeddings.weight.device

    def score(self, user_indices: torch.Tensor, item_indices: torch.Tensor) -> torch.Tensor:
        """Computes predicted preference score `dot(p_u, q_i) + b_i` without materializing U x I."""
        u_emb = self.user_embeddings(user_indices)
        i_emb = self.item_embeddings(item_indices)
        b_i = self.item_bias(item_indices).squeeze(-1)
        return (u_emb * i_emb).sum(dim=-1) + b_i

    def forward(
        self,
        user_indices: torch.Tensor,
        pos_item_indices: torch.Tensor,
        neg_item_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos_scores = self.score(user_indices, pos_item_indices)
        neg_scores = self.score(user_indices, neg_item_indices)
        return pos_scores, neg_scores

    def compute_bpr_loss(
        self,
        user_indices: torch.Tensor,
        pos_item_indices: torch.Tensor,
        neg_item_indices: torch.Tensor,
        l2_reg: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes numerically stable BPR pairwise loss:
            `-logsigmoid(score(u, i+) - score(u, i-)) + reg`
        where L2 regularization operates strictly on batch-indexed embeddings.
        """
        u_emb = self.user_embeddings(user_indices)
        pos_emb = self.item_embeddings(pos_item_indices)
        neg_emb = self.item_embeddings(neg_item_indices)
        pos_b = self.item_bias(pos_item_indices).squeeze(-1)
        neg_b = self.item_bias(neg_item_indices).squeeze(-1)

        pos_scores = (u_emb * pos_emb).sum(dim=-1) + pos_b
        neg_scores = (u_emb * neg_emb).sum(dim=-1) + neg_b

        ranking_loss = -F.logsigmoid(pos_scores - neg_scores).mean()

        reg_weight = self.config.l2_reg if l2_reg is None else float(l2_reg)
        if reg_weight > 0.0:
            l2_term = (
                u_emb.pow(2).sum(dim=-1)
                + pos_emb.pow(2).sum(dim=-1)
                + neg_emb.pow(2).sum(dim=-1)
                + pos_b.pow(2)
                + neg_b.pow(2)
            ).mean() * (0.5 * reg_weight)
        else:
            l2_term = torch.zeros((), dtype=ranking_loss.dtype, device=ranking_loss.device)

        total_loss = ranking_loss + l2_term
        return total_loss, ranking_loss, l2_term

    def create_adam_optimizer(self, learning_rate: float | None = None) -> torch.optim.Adam:
        """Creates Adam optimizer with weight_decay=0 so batch BPR L2 is not double-applied."""
        lr = self.config.learning_rate if learning_rate is None else float(learning_rate)
        return torch.optim.Adam(self.parameters(), lr=lr, weight_decay=0.0)

    @torch.no_grad()
    def export_item_factors_float32_le(self) -> np.ndarray:
        """
        Exports row-major `[q_0..q_{D-1}, b_i]` matrix in little-endian float32
        compatible with `lib/ml/artifacts.ts` and `lib/ml/collaborative.ts`.
        """
        factors = self.item_embeddings.weight.detach().to("cpu", dtype=torch.float32).numpy()
        biases = self.item_bias.weight.detach().to("cpu", dtype=torch.float32).numpy()
        combined = np.hstack([factors, biases]).astype("<f4", copy=False)
        return np.ascontiguousarray(combined, dtype="<f4")
