"""SASRec (Kang & McAuley, 2018) as a BundleBench sequential-construction baseline.

A Transformer with causal self-attention over the observed seed items. Its next-item scores over the
WHOLE catalog ARE the full-catalog score vector the harness consumes -- the same contract as every
other method. Bundles are sets, not ordered sequences; following the standard SASRec-as-bundle-
baseline
adaptation (and DDBC's own use of SASRec) we feed items in their stored order and train next-item
prediction with sampled-softmax BCE (one or more random negatives per position). Pure PyTorch.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class SASRec(nn.Module):
    """Causal Transformer over item-id sequences; scores every catalog item from the last step."""

    def __init__(
        self, n_items: int, *, hidden: int = 64, n_blocks: int = 2, n_heads: int = 2,
        max_len: int = 50, dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_items = int(n_items)
        self.pad_id = int(n_items)  # one extra embedding row, never a real item
        self.max_len = int(max_len)
        self.item_emb = nn.Embedding(n_items + 1, hidden, padding_idx=self.pad_id)
        self.pos_emb = nn.Embedding(max_len, hidden)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=n_heads, dim_feedforward=hidden * 4, dropout=dropout,
            batch_first=True, activation="gelu", norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_blocks, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(hidden)

    def seq_repr(self, seq: torch.Tensor) -> torch.Tensor:
        """(B, L) long item ids (right-padded with ``pad_id``) -> (B, L, H) causal hidden states."""
        _, length = seq.shape
        pos = torch.arange(length, device=seq.device).clamp_max(self.max_len - 1)
        x = self.drop(self.item_emb(seq) + self.pos_emb(pos)[None, :, :])
        ones = torch.ones(length, length, device=seq.device, dtype=torch.bool)
        causal = torch.triu(ones, diagonal=1)
        key_pad = seq.eq(self.pad_id)
        h = self.encoder(x, mask=causal, src_key_padding_mask=key_pad)
        return self.ln(h)

    def _last_idx(self, seq: torch.Tensor) -> torch.Tensor:
        """Index of the last non-pad token per row (right-padding convention)."""
        lengths = seq.ne(self.pad_id).sum(dim=1)
        return (lengths - 1).clamp_min(0)

    def score_all(self, seq: torch.Tensor) -> torch.Tensor:
        """(B, L) -> (B, n_items): dot of each row's last-step state with every item embedding."""
        h = self.seq_repr(seq)
        last = self._last_idx(seq)
        hb = h[torch.arange(seq.shape[0], device=seq.device), last]  # (B, H)
        return hb @ self.item_emb.weight[: self.n_items].t()  # (B, n_items)


def _device(model: SASRec, device: str | torch.device | None) -> torch.device:
    return torch.device(device) if device is not None else next(model.parameters()).device


def sasrec_full_scores(
    model: SASRec, seed_items: list[int], n_items: int, *, mask_observed: bool = True,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Full-catalog score vector (n_items,) for one seed; observed items masked to -inf."""
    model.eval()
    dev = _device(model, device)
    seq = [int(i) for i in seed_items][-model.max_len:]
    x = torch.tensor([seq], dtype=torch.long, device=dev)
    with torch.no_grad():
        s = model.score_all(x)[0].float().cpu().numpy()
    if mask_observed:
        obs = np.asarray(seed_items, dtype=np.int64)
        s[obs[obs < n_items]] = -np.inf
    return s


def sasrec_construct(
    model: SASRec,
    seed_items: list[int],
    gt_len: int,
    *,
    device: str | torch.device | None = None,
) -> list[int]:
    """Sequential greedy construction: pick argmax pi(i | s_j), append, repeat *gt_len* times.

    This implements the DDBC sequential-construction protocol for multi-item ground truth.
    Starting from the observed seed the model autoregressively picks the highest-scoring
    unseen item, conditions on it, then picks the next one.  The result is deterministic
    and contains exactly *gt_len* items, none of which appear in *seed_items*.

    Args:
        model: A trained :class:`SASRec` instance in eval mode (or will be set to eval).
        seed_items: Observed item ids that form the conditioning prefix.
        gt_len: Number of items to pick (matches the ground-truth set size at inference).
        device: Torch device; defaults to the model's current device.

    Returns:
        List of *gt_len* distinct item ids not present in *seed_items*, in selection order.
    """
    model.eval()
    dev = _device(model, device)
    seq: list[int] = [int(i) for i in seed_items][-model.max_len:]
    chosen: set[int] = {int(i) for i in seed_items}
    picks: list[int] = []
    for _ in range(gt_len):
        x = torch.tensor([seq[-model.max_len:]], dtype=torch.long, device=dev)
        with torch.no_grad():
            s = model.score_all(x)[0].float().cpu().numpy()
        if chosen:
            s[np.fromiter(chosen, dtype=np.int64)] = -np.inf
        nxt = int(np.argmax(s))
        picks.append(nxt)
        chosen.add(nxt)
        seq.append(nxt)
    return picks


def train_sasrec(
    train_bundles: list[list[int]], n_items: int, *, hidden: int = 64, n_blocks: int = 2,
    n_heads: int = 2, max_len: int = 50, epochs: int = 20, lr: float = 1e-3, n_negatives: int = 1,
    batch_size: int = 128, weight_decay: float = 0.0, dropout: float = 0.2, seed: int = 0,
    device: str | torch.device | None = None, verbose: bool = False,
) -> SASRec:
    """Train next-item prediction (sampled-softmax BCE) over bundles treated as item sequences."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device) if device is not None else torch.device("cpu")
    model = SASRec(n_items, hidden=hidden, n_blocks=n_blocks, n_heads=n_heads, max_len=max_len,
                   dropout=dropout).to(dev)
    seqs = [[int(i) for i in b][-max_len:] for b in train_bundles if len(b) >= 2]
    if not seqs:
        raise ValueError("no training bundles with >=2 items")
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss()
    model.train()
    last_loss = float("nan")
    for ep in range(epochs):
        order = rng.permutation(len(seqs))
        for start in range(0, len(seqs), batch_size):
            batch = [seqs[i] for i in order[start: start + batch_size]]
            length = max(len(s) for s in batch)
            seq_t = torch.full((len(batch), length), model.pad_id, dtype=torch.long, device=dev)
            for bi, s in enumerate(batch):
                seq_t[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            h = model.seq_repr(seq_t)[:, :-1, :]  # state at t predicts token t+1
            target = seq_t[:, 1:]
            valid = target.ne(model.pad_id)
            if not bool(valid.any()):
                continue
            hv = h[valid]
            pos_ids = target[valid]
            p = hv.shape[0]
            negs = torch.tensor(rng.integers(0, n_items, size=(p, n_negatives)),
                                dtype=torch.long, device=dev)
            pos_logit = (hv * model.item_emb(pos_ids)).sum(-1)
            neg_logit = (hv.unsqueeze(1) * model.item_emb(negs)).sum(-1)
            loss = bce(pos_logit, torch.ones_like(pos_logit)) + \
                bce(neg_logit, torch.zeros_like(neg_logit))
            opt.zero_grad()
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
        if verbose:
            print(f"[sasrec] epoch {ep + 1}/{epochs} loss {last_loss:.4f}", flush=True)
    model.eval()
    return model
