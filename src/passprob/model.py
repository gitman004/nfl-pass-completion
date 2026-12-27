"""Permutation-invariant neural model over the set of players on the field.

Each player is embedded independently, a Transformer encoder lets players attend
to each other (receiver vs. nearby defenders, passer vs. rushers), and the
receiver's contextualised embedding is combined with a masked mean of all players
to produce the completion logit. The prediction does not depend on player order.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

RECEIVER_FLAG = 5  # index of "is_receiver" in data.PLAYER_FEATURES


class PlayerSetTransformer(nn.Module):
    def __init__(self, n_features: int, n_global: int = 0, dim: int = 32, heads: int = 4, layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(n_features, dim), nn.ReLU(), nn.Linear(dim, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=2 * dim, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(2 * dim + n_global, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, 1))

    def forward(self, players: torch.Tensor, mask: torch.Tensor, global_features: torch.Tensor | None = None) -> torch.Tensor:
        h = self.encoder(self.embed(players), src_key_padding_mask=~mask)
        weights = mask.unsqueeze(-1).float()
        pooled = (h * weights).sum(1) / weights.sum(1).clamp(min=1.0)
        receiver_weights = players[..., RECEIVER_FLAG].unsqueeze(-1)
        receiver = (h * receiver_weights).sum(1)
        parts = [receiver, pooled] + ([global_features] if global_features is not None else [])
        return self.head(torch.cat(parts, dim=-1)).squeeze(-1)


def mirror_y(players: torch.Tensor) -> torch.Tensor:
    """Reflects the play across the field's long axis: a valid augmentation by symmetry."""
    flipped = players.clone()
    flipped[..., 1] = -flipped[..., 1]
    flipped[..., 3] = -flipped[..., 3]
    return flipped


def train_model(
    players: np.ndarray,
    mask: np.ndarray,
    labels: np.ndarray,
    val: tuple[np.ndarray, np.ndarray, np.ndarray],
    global_features: np.ndarray | None = None,
    val_global: np.ndarray | None = None,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 12,
    seed: int = 0,
) -> PlayerSetTransformer:
    """Trains with y-mirroring augmentation and early stopping on validation log-loss.

    Global features must be invariant to the mirror transform (distances, absolute
    lateral offsets), which holds for the handcrafted features of this project.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_global = 0 if global_features is None else global_features.shape[1]
    model = PlayerSetTransformer(players.shape[-1], n_global=n_global)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    x, m, y = torch.tensor(players), torch.tensor(mask), torch.tensor(labels, dtype=torch.float32)
    g = None if global_features is None else torch.tensor(global_features, dtype=torch.float32)
    vx, vm, vy = torch.tensor(val[0]), torch.tensor(val[1]), torch.tensor(val[2], dtype=torch.float32)
    vg = None if val_global is None else torch.tensor(val_global, dtype=torch.float32)

    best_loss, best_state, stale = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(y))
        for start in range(0, len(order), batch_size):
            idx = torch.tensor(order[start : start + batch_size])
            batch = x[idx]
            flip = torch.rand(len(idx)) < 0.5
            batch[flip] = mirror_y(batch[flip])
            optimizer.zero_grad()
            loss = loss_fn(model(batch, m[idx], None if g is None else g[idx]), y[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(vx, vm, vg), vy).item()
        if val_loss < best_loss - 1e-4:
            best_loss, best_state, stale = val_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict(
    model: PlayerSetTransformer, players: np.ndarray, mask: np.ndarray, global_features: np.ndarray | None = None
) -> np.ndarray:
    """Averages predictions over the play and its mirror image (test-time augmentation)."""
    model.eval()
    x, m = torch.tensor(players), torch.tensor(mask)
    g = None if global_features is None else torch.tensor(global_features, dtype=torch.float32)
    with torch.no_grad():
        p = torch.sigmoid(model(x, m, g)) + torch.sigmoid(model(mirror_y(x), m, g))
    return (p / 2).numpy()
