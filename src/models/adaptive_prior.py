"""Small inference-time gate for centered chord-DP min-marginal costs."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

FEATURE_NAMES = ("chord_size", "legal_strings", "neural_entropy", "top2_margin",
                 "dp_cost_gap", "neural_dp_disagreement", "log_onset_gap")
STRUCTURE_COLUMNS = (0, 1, 6)


def gate_features(events: list[dict], neural_logp: np.ndarray,
                  costs: np.ndarray, legal: np.ndarray) -> np.ndarray:
    if neural_logp.shape != costs.shape or legal.shape != costs.shape:
        raise ValueError("Neural, DP costs and legal mask shapes differ")
    features = np.zeros((len(events), len(FEATURE_NAMES)), dtype=np.float32)
    previous_onset = None
    for i, event in enumerate(events):
        mask = legal[i]
        if not mask.any():
            raise ValueError("No DP legal string: explicit fallback required upstream")
        p = np.exp(neural_logp[i] - np.max(neural_logp[i]))
        p /= p.sum()
        allowed_p = p[mask]
        allowed_p /= allowed_p.sum()
        top = np.sort(allowed_p)
        centered = costs[i, mask] - np.min(costs[i, mask])
        onset = float(event["onset"])
        gap = 0.0 if previous_onset is None else max(0.0, onset - previous_onset)
        previous_onset = onset
        features[i] = (float(event["chord_size"]), float(mask.sum()),
                       float(-(p * np.log(np.maximum(p, 1e-12))).sum()),
                       float(top[-1] - top[-2]) if len(top) > 1 else 1.0,
                       float(np.partition(centered, 1)[1]) if len(centered) > 1 else 0.0,
                       float(int(np.argmax(np.where(mask, neural_logp[i], -np.inf)) !=
                                 np.argmin(np.where(mask, costs[i], np.inf)))),
                       float(np.log1p(gap)))
    return features


def centered_costs(costs: np.ndarray, legal: np.ndarray) -> np.ndarray:
    out = np.zeros_like(costs, dtype=np.float32)
    for i in range(len(costs)):
        if not legal[i].any():
            raise ValueError("No legal state: explicit fallback required")
        out[i, legal[i]] = costs[i, legal[i]] - costs[i, legal[i]].min()
    return out


class AdaptivePrior(nn.Module):
    def __init__(self, in_features: int = len(FEATURE_NAMES), hidden: int = 32,
                 dropout: float = .1, lambda_max: float = 1.0):
        super().__init__()
        self.lambda_max = float(lambda_max)
        self.net = nn.Sequential(nn.Linear(in_features, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.lambda_max * torch.sigmoid(self.net(features)).squeeze(-1)


def fused_scores(neural_logp: torch.Tensor, centered: torch.Tensor,
                 legal: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
    """Mask after finite arithmetic; never evaluate zero multiplied by infinity."""
    if strength.ndim == 0:
        strength = strength.expand(neural_logp.shape[0])
    raw = neural_logp - strength[:, None] * centered
    return raw.masked_fill(~legal, -1e9)
