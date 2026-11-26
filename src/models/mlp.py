"""S4.2: MLP baseline 与合法弦 mask（STAGE4_PLAN 4.2 节）。

结构（总计划 4.4, 不改）:

    36 维特征 -> Linear(128) + ReLU + Dropout(0.2)
             -> Linear(128) + ReLU + Dropout(0.2)
             -> Linear(6)
             -> 非法弦 logit 置 -inf

合法弦 mask: 对 pitch p, 仅 0 <= p - OPEN_PITCH[s] <= 24 的弦 s 可弹。
在 softmax 前把非法弦 logit 置 -inf, 保证非法弦概率恒为 0
（invalid rate = 0, 与两条规则基线同口径公平比较）。

mask 与 baselines.legal_strings 使用同一 OPEN_PITCH / MAX_FRET 单一来源。
"""
from __future__ import annotations

import torch
from torch import nn

from baselines.legal_strings import MAX_FRET, N_STRINGS, OPEN_PITCH
from features.event_features import (
    PITCH_EMBED_DIM, PITCH_MAX, PITCH_MIN, TOTAL_DIM,
    CONTINUOUS_DIM, EventFeatureEncoder,
)

ILLEGAL_LOGIT = float("-inf")


def compute_legal_mask(pitch_index: torch.Tensor) -> torch.Tensor:
    """词表下标 (B,) -> bool 合法弦 mask (B, N_STRINGS)。

    输入为 features.event_features 的词表下标（原始 pitch = 下标 + PITCH_MIN）,
    输出 mask[b, s]=True 表示事件 b 可在弦 s 上弹出其音高,
    与 baselines.legal_strings.legal_mask 逐位一致。
    """
    if pitch_index.dim() != 1:
        raise ValueError(f"pitch_index 应为 1 维 (B,), 实际 shape {tuple(pitch_index.shape)}")
    raw_pitch = pitch_index.long() + PITCH_MIN
    open_buf = torch.tensor(OPEN_PITCH, dtype=torch.long, device=pitch_index.device)
    frets = raw_pitch.unsqueeze(1) - open_buf.unsqueeze(0)  # (B, 6)
    mask = (frets >= 0) & (frets <= MAX_FRET)
    if not mask.any(dim=1).all():
        bad = pitch_index[~mask.any(dim=1)].tolist()
        raise ValueError(f"词表下标 {bad} 对应音高无可演奏弦 (合法范围 {PITCH_MIN}-{PITCH_MAX})")
    return mask


class MLPClassifier(nn.Module):
    """只观察当前音符的弦位分类器（E1 中"无上下文、有训练"代表行）。"""

    def __init__(
        self,
        input_dim: int = TOTAL_DIM,
        hidden_dim: int = 128,
        n_strings: int = N_STRINGS,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_strings = n_strings
        self.dropout = dropout
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_strings),
        )

    def forward(self, features: torch.Tensor, pitch_index: torch.Tensor) -> torch.Tensor:
        """(B, input_dim) + (B,) -> masked logits (B, n_strings)。

        非法弦 logit 恒为 -inf; softmax 后非法弦概率恒为 0。
        """
        logits = self.net(features)
        mask = compute_legal_mask(pitch_index)
        return logits.masked_fill(~mask, ILLEGAL_LOGIT)

    def config(self) -> dict:
        """checkpoint 元数据用的模型配置。"""
        return {
            "model": "mlp",
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "n_strings": self.n_strings,
            "dropout": self.dropout,
            "illegal_logit": ILLEGAL_LOGIT,
        }


class MLPModel(nn.Module):
    """完整 MLP baseline: EventFeatureEncoder + MLPClassifier。

    输入 (pitch_index, continuous) 来自 features.event_features.featurize_events,
    Stage 5 Transformer 复用同一 encoder 保证 E1 特征公平。
    """

    def __init__(
        self,
        pitch_embed_dim: int = PITCH_EMBED_DIM,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.encoder = EventFeatureEncoder(pitch_embed_dim)
        self.classifier = MLPClassifier(
            input_dim=self.encoder.output_dim, hidden_dim=hidden_dim, dropout=dropout,
        )

    def forward(self, pitch_index: torch.Tensor, continuous: torch.Tensor) -> torch.Tensor:
        features = self.encoder(pitch_index, continuous)
        return self.classifier(features, pitch_index)

    def config(self) -> dict:
        cfg = self.classifier.config()
        cfg["pitch_embed_dim"] = self.encoder.pitch_embed_dim
        cfg["total_dim"] = self.encoder.output_dim
        return cfg
