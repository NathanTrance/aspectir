"""Grouped contrastive loss — NumPy reference implementation (torch optional).

L = -log exp(s_pos/tau) / [exp(s_pos/tau) + sum_j w_j * exp(s_neg_j/tau)]

Stable via logsumexp with log(w_j). Gradient accumulation does NOT enlarge the
negative pool; groups are explicit. Weights w default to 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GroupScores:
    pos: float
    negs: list[float]
    weights: list[float] | None = None


def grouped_contrastive_loss(groups: list[GroupScores], tau: float = 0.05,
                             *, eps: float = 1e-12) -> float:
    if not groups:
        return 0.0
    losses = [_single(g, tau, eps) for g in groups]
    return float(np.mean(losses))


def _single(g: GroupScores, tau: float, eps: float) -> float:
    negs = np.asarray(g.negs, dtype=np.float64)
    if negs.size == 0:
        return 0.0  # groups without negatives contribute zero
    w = np.asarray(g.weights if g.weights is not None else [1.0] * len(g.negs), dtype=np.float64)
    if len(g.negs) != len(w):
        raise ValueError("weights must match negatives count")
    if w.min() <= 0:
        raise ValueError("negative weights must be positive")
    pos = np.asarray([g.pos], dtype=np.float64)
    # log-space softmax: log exp(x/tau) = x/tau
    log_pos = pos / tau
    log_negs = negs / tau + np.log(w)
    m = max(log_pos[0], log_negs.max())
    num = log_pos[0] - m
    den = np.log(np.exp(num) + np.exp(log_negs - m).sum() + eps)
    return float(-(num - den))


def _try_torch():
    try:
        import torch

        return torch
    except ImportError:
        return None


def torch_grouped_contrastive_loss(groups: list[GroupScores], tau: float = 0.05):
    """Same numerics on torch (bf16-safe: computed in fp32)."""
    torch = _try_torch()
    if torch is None:
        raise ImportError("torch not installed; use numpy implementation or install [gpu] extra")
    losses = []
    for g in groups:
        if not g.negs:
            losses.append(torch.tensor(0.0, dtype=torch.float32))
            continue
        w = torch.tensor(g.weights if g.weights is not None else [1.0] * len(g.negs),
                         dtype=torch.float32)
        pos = torch.tensor([g.pos], dtype=torch.float32)
        negs = torch.tensor(g.negs, dtype=torch.float32)
        logits = torch.cat([pos / tau, negs / tau + w.log()])
        losses.append(-logits[0] + torch.logsumexp(logits, dim=0))
    return torch.stack(losses).mean()


def loss_decreases_sanity(seed: int = 0) -> bool:
    """Tiny controlled check: loss drops when the positive separates."""
    rng = np.random.default_rng(seed)
    groups = [GroupScores(pos=float(rng.normal(2.0, 0.1)),
                          negs=[float(rng.normal(0.0, 0.1)) for _ in range(4)])
              for _ in range(8)]
    l1 = grouped_contrastive_loss(groups)
    worse = [GroupScores(pos=g.pos * 0.2, negs=g.negs) for g in groups]
    l2 = grouped_contrastive_loss(worse)
    return l1 < l2
