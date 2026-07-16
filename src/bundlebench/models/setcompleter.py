"""Non-sequential one-shot set-completer baseline (BundleNAT/CLHE-style).

DDBC's non-sequential family predicts the entire complement set at once. This baseline encodes the
seed
by mean-pooling its (projected) item embeddings -- a permutation-INVARIANT set encoder, the defining
non-sequential property -- and scores every catalog item in one shot by a learned compatibility
head.
On the breadth catalogs (no content features) it is run **ID-only**: the item embeddings are
random-init
and learned from scratch (``finetune_feats=True``). It emits a full-catalog score vector, the same
contract as every other method. Pure PyTorch.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class SetCompleter(nn.Module):
    """Set encoder over item features + compatibility head -> one-shot full-catalog scores."""

    def __init__(
        self, item_feats: np.ndarray | torch.Tensor, *, hidden: int = 128, dropout: float = 0.0,
        finetune_feats: bool = False,
    ) -> None:
        super().__init__()
        feats = torch.as_tensor(np.asarray(item_feats), dtype=torch.float32)
        self.n_items, d = int(feats.shape[0]), int(feats.shape[1])
        if finetune_feats:
            self.feats = nn.Parameter(feats)
        else:
            self.register_buffer("feats", feats)
        self.item_proj = nn.Linear(d, hidden)
        self.drop = nn.Dropout(dropout)
        self.encoder = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden),
        )

    def item_keys(self) -> torch.Tensor:
        """(n_items, H) projected item representations (compute once, reuse across seeds)."""
        return self.item_proj(self.feats)

    def bundle_repr(self, seed_idx: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """(B, L) seed item ids + (B, L) bool mask -> (B, H) permutation-invariant bundle vector."""
        proj = self.item_proj(self.feats[seed_idx])  # (B, L, H)
        m = (proj * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.encoder(self.drop(m))

    def score_all(self, seed_ids: list[int], item_keys: torch.Tensor | None = None) -> torch.Tensor:
        """One-shot full-catalog scores (n_items,) for a single seed set."""
        dev = self.feats.device
        idx = torch.tensor([list(seed_ids)], dtype=torch.long, device=dev)  # (1, L)
        mask = torch.ones_like(idx, dtype=torch.bool)
        z = self.bundle_repr(idx, mask)  # (1, H)
        keys = self.item_keys() if item_keys is None else item_keys
        return (z @ keys.t()).squeeze(0)  # (n_items,)


def setcompleter_full_scores(
    model: SetCompleter, seed_items: list[int], n_items: int, *, mask_observed: bool = True,
    item_keys: torch.Tensor | None = None,
) -> np.ndarray:
    """Full-catalog score vector (n_items,) for one seed; observed items masked to -inf."""
    model.eval()
    with torch.no_grad():
        s = model.score_all(seed_items, item_keys=item_keys).float().cpu().numpy()
    if mask_observed:
        obs = np.asarray(seed_items, dtype=np.int64)
        s[obs[obs < n_items]] = -np.inf
    return s


def train_set_completer(
    bundles: list[list[int]], item_feats: np.ndarray | torch.Tensor, *, hidden: int = 128,
    epochs: int = 20, lr: float = 1e-3, n_negatives: int = 10, batch_size: int = 128,
    seed_frac: float = 0.5, min_seed: int = 1, min_target: int = 1, dropout: float = 0.2,
    weight_decay: float = 0.0, finetune_feats: bool = False, seed: int = 0,
    device: str | torch.device | None = None, verbose: bool = False,
) -> SetCompleter:
    """Train one-shot complement prediction: split each bundle into seed/target, encode the seed,
    multi-label BCE over target positives vs sampled negatives."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device) if device is not None else torch.device("cpu")
    n_items = int(np.asarray(item_feats).shape[0])
    model = SetCompleter(item_feats, hidden=hidden, dropout=dropout,
                         finetune_feats=finetune_feats).to(dev)
    pool = [list(dict.fromkeys(int(i) for i in b)) for b in bundles]
    pool = [b for b in pool if len(b) >= min_seed + min_target]
    if not pool:
        raise ValueError("no training bundles large enough to split seed/target")
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss()
    model.train()
    last_loss = float("nan")
    for ep in range(epochs):
        order = rng.permutation(len(pool))
        for start in range(0, len(pool), batch_size):
            batch = [pool[i] for i in order[start: start + batch_size]]
            seeds, targets = [], []
            for b in batch:
                perm = [b[j] for j in rng.permutation(len(b))]
                k = round(len(b) * seed_frac)
                k = max(min_seed, min(k, len(b) - min_target))
                seeds.append(perm[:k])
                targets.append(perm[k:])
            length = max(len(s) for s in seeds)
            seed_idx = torch.zeros((len(batch), length), dtype=torch.long, device=dev)
            mask = torch.zeros((len(batch), length), dtype=torch.bool, device=dev)
            for bi, s in enumerate(seeds):
                seed_idx[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                mask[bi, : len(s)] = True
            z = model.bundle_repr(seed_idx, mask)  # (B, H)
            pairs = [(bi, t) for bi, ts in enumerate(targets) for t in ts]
            bi_idx = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=dev)
            pos_ids = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=dev)
            zb = z[bi_idx]  # (P, H)
            negs = torch.tensor(rng.integers(0, n_items, size=(zb.shape[0], n_negatives)),
                                dtype=torch.long, device=dev)
            pos_logit = (zb * model.item_proj(model.feats[pos_ids])).sum(-1)
            neg_logit = (zb.unsqueeze(1) * model.item_proj(model.feats[negs])).sum(-1)
            loss = bce(pos_logit, torch.ones_like(pos_logit)) + \
                bce(neg_logit, torch.zeros_like(neg_logit))
            opt.zero_grad()
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
        if verbose:
            print(f"[setcompleter] epoch {ep + 1}/{epochs} loss {last_loss:.4f}", flush=True)
    model.eval()
    return model
