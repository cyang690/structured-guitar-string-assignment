"""S5.2: Transformer 弦位分类模型（E1 第 4 行 / Stage 5 纯 Transformer）。

STAGE5_PLAN §4.2–4.3:
  输入投影: Linear(37→128) 作用于 [36 维共享事件特征 ⊕ 1 维 gap]
  位置编码: SinusoidalPositionalEncoding(d_model=128, max_len=128)
  主体: 4-layer Transformer Encoder (d_model=128, nhead=4, ffn=512, dropout=0.1)
  分类头: Linear(128→6)
  合法弦 mask: 复用 Stage 4 compute_legal_mask（适配 (B,L) 批量）

共享约束:
  - EventFeatureEncoder v1.0 原样复用（36 维当前事件特征，冻结）
  - compute_legal_mask 单一来源（与 MLP / Stage 3 legal_strings 同口径）
  - config() + feature_spec() 落 checkpoint
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from features.event_features import (
    CONTINUOUS_DIM,
    PITCH_EMBED_DIM,
    PITCH_MIN,
    PITCH_VOCAB_SIZE,
    EventFeatureEncoder,
    feature_spec,
)
from features.sequence import MAX_WINDOW_EVENTS, SinusoidalPositionalEncoding
from models.mlp import (
    ILLEGAL_LOGIT,
    MAX_FRET,
    N_STRINGS,
    OPEN_PITCH,
    compute_legal_mask,
)

D_MODEL = 128
N_LAYERS = 4
N_HEADS = 4
DIM_FEEDFORWARD = 512
DROPOUT = 0.1
GAP_DIM = 1
INPUT_DIM = EventFeatureEncoder().output_dim + GAP_DIM  # 36 + 1 = 37


def compute_legal_mask_2d(pitch_index: torch.Tensor) -> torch.Tensor:
    """(B, L) 词表下标 -> bool 合法弦 mask (B, L, N_STRINGS)。

    复用 compute_legal_mask 的逻辑，适配 Transformer 的 (B, L) 输入。
    """
    if pitch_index.dim() != 2:
        raise ValueError(f"pitch_index 应为 2 维 (B,L), 实际 shape {tuple(pitch_index.shape)}")
    B, L = pitch_index.shape
    flat = pitch_index.reshape(B * L)
    mask = compute_legal_mask(flat)  # (B*L, 6)
    return mask.reshape(B, L, N_STRINGS)


class TransformerClassifier(nn.Module):
    """4 层 Transformer Encoder 弦位分类器。"""

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_layers: int = N_LAYERS,
        n_heads: int = N_HEADS,
        dim_feedforward: int = DIM_FEEDFORWARD,
        dropout: float = DROPOUT,
        n_strings: int = N_STRINGS,
        pitch_embed_dim: int = PITCH_EMBED_DIM,
        max_len: int = MAX_WINDOW_EVENTS,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.n_strings = n_strings
        self.pitch_embed_dim = pitch_embed_dim
        self.max_len = max_len

        # 共享事件特征编码器（v1.0，冻结接口）
        self.encoder = EventFeatureEncoder(pitch_embed_dim)
        # 输入投影: [36 维事件特征 ⊕ 1 维 gap] → d_model
        self.input_proj = nn.Linear(self.encoder.output_dim + GAP_DIM, d_model)
        # 位置编码（无参数）
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len)
        # Transformer Encoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False,
        )
        # 分类头
        self.classifier = nn.Linear(d_model, n_strings)

    def forward(
        self,
        pitch_index: torch.Tensor,
        continuous: torch.Tensor,
        gap: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            pitch_index: (B, L) long — 词表下标
            continuous: (B, L, 4) float — 连续特征
            gap: (B, L) float — log1p onset gap
            mask: (B, L) bool — True=有效, False=pad

        Returns:
            logits: (B, L, n_strings) — 非法弦 logit 置 -inf
        """
        B, L = pitch_index.shape
        # 事件特征: (B, L, 36)
        flat_pitch = pitch_index.reshape(B * L)
        flat_cont = continuous.reshape(B * L, CONTINUOUS_DIM)
        feats = self.encoder(flat_pitch, flat_cont)  # (B*L, 36)
        feats = feats.reshape(B, L, -1)
        # 拼接 gap
        gap_expanded = gap.unsqueeze(-1)  # (B, L, 1)
        x = torch.cat([feats, gap_expanded], dim=-1)  # (B, L, 37)
        # 投影 + 位置编码
        x = self.input_proj(x)  # (B, L, d_model)
        x = self.pos_enc(x)
        # src_key_padding_mask: True = 需要被忽略（与 PyTorch 约定一致）
        src_kpm = None
        if mask is not None:
            src_kpm = ~mask  # (B, L), True=pad
        x = self.transformer(x, src_key_padding_mask=src_kpm)  # (B, L, d_model)
        logits = self.classifier(x)  # (B, L, 6)
        # 合法弦 mask
        legal = compute_legal_mask_2d(pitch_index)  # (B, L, 6) bool
        logits = logits.masked_fill(~legal, ILLEGAL_LOGIT)
        return logits

    def config(self) -> dict:
        return {
            "model": "TransformerClassifier",
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "dim_feedforward": self.dim_feedforward,
            "dropout": self.dropout,
            "n_strings": self.n_strings,
            "pitch_embed_dim": self.pitch_embed_dim,
            "max_len": self.max_len,
            "input_dim": self.encoder.output_dim + GAP_DIM,
            "feature_spec": feature_spec(),
        }
