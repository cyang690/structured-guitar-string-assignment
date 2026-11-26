"""S4.1: 事件特征化模块（Stage 4 MLP 与 Stage 5 Transformer 共享）。

从 events_all.jsonl 的现有字段构造 36 维事件特征，供弦位分类模型使用。

特征布局（总计划 3.3 / STAGE4_PLAN 4.1）:

    [0:32)  pitch embedding      离散词表查表, nn.Embedding(49, 32)
    [32]    log(duration)        自然对数; 非法值回退 log(MIN_DURATION)
    [33]    sin(2*pi*phase)      beat_phase 先对 1.0 取模归入 [0,1)
    [34]    cos(2*pi*phase)
    [35]    chord_size / 6       归一化和弦规模

设计约束:

    - 字段白名单: 仅读取 pitch / duration / beat_phase / chord_size 四个字段,
      其余字段 (track_id / style / mode / string / fret 等) 一律不进入特征。
    - 特征版本号 FEATURE_VERSION 随 feature_spec() 写入 checkpoint,
      Stage 5 必须复用同一版本以保证 E1 公平比较。
    - 数值变换保持为纯 Python 函数（可独立测试、可离线缓存）,
      torch 模块只负责 embedding 查表与拼接。
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn

# 特征版本号：写入 checkpoint 元数据，Stage 5 复用同一版本
FEATURE_VERSION = "v1.0"

# --- pitch 词表（MIDI 40-88, 与 legal_strings 可演奏范围一致） ---
PITCH_MIN = 40   # MIDI 40 = 低音 E2 空弦
PITCH_MAX = 88   # MIDI 88 = 高音 E4 24 品
PITCH_VOCAB_SIZE = PITCH_MAX - PITCH_MIN + 1  # 49
PITCH_EMBED_DIM = 32

# --- 连续特征 ---
MIN_DURATION = 1e-3  # 秒; 非法 duration (缺失/NaN/inf/<=0) 的回退下限
CHORD_SIZE_MAX = 6
CONTINUOUS_FEATURES = ["log_duration", "beat_sin", "beat_cos", "chord_size_norm"]
CONTINUOUS_DIM = len(CONTINUOUS_FEATURES)  # 4
TOTAL_DIM = PITCH_EMBED_DIM + CONTINUOUS_DIM  # 36

# 特征使用的字段白名单（不含其他任何事件字段）
USED_FIELDS = ("pitch", "duration", "beat_phase", "chord_size")


def normalize_beat_phase(phase: Any) -> float:
    """beat_phase 归入 [0, 1)。

    - 1.000 这类浮点边界值（语义为整拍 0.0, 见 9/11 预检: 全量仅 1 例）
      经 % 1.0 归零, sin/cos 编码天然周期故无影响;
    - 负值按周期回卷（如 -0.25 -> 0.75）;
    - 缺失/非有限值回退 0.0（整拍位置）。
    """
    if phase is None:
        return 0.0
    try:
        phase_f = float(phase)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(phase_f):
        return 0.0
    return phase_f % 1.0


def safe_log_duration(duration: Any) -> float:
    """log(duration)；非法值（缺失/NaN/inf/<=0）回退 log(MIN_DURATION)。

    Stage 2 预检确认 62476 事件 duration 全部干净, 回退分支仅为
    Stage 6 端到端场景（GAPS 输出）的防御性处理。
    """
    fallback = math.log(MIN_DURATION)
    if duration is None:
        return fallback
    try:
        d = float(duration)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(d) or d <= 0.0:
        return fallback
    return math.log(d)


def normalize_chord_size(chord_size: Any) -> float:
    """chord_size 归一化到 [1/6, 1]；缺失/非法按单音 (1) 处理。"""
    if chord_size is None:
        size = 1
    else:
        try:
            size = int(round(float(chord_size)))
        except (TypeError, ValueError):
            size = 1
    size = max(1, min(CHORD_SIZE_MAX, size))
    return size / CHORD_SIZE_MAX


def pitch_to_index(pitch: Any) -> int:
    """MIDI pitch -> 词表下标；超出 [PITCH_MIN, PITCH_MAX] 截断到边界。

    截断仅发生在可演奏范围外的异常音高上（legal_mask 全 False,
    下游 illegal-string mask 会将其概率置零）, 不影响合法事件。
    """
    try:
        p = float(pitch)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(p):
        return 0
    return max(0, min(PITCH_VOCAB_SIZE - 1, int(round(p)) - PITCH_MIN))


def event_continuous_features(event: dict) -> list[float]:
    """单个事件的 4 维连续特征, 顺序同 CONTINUOUS_FEATURES。"""
    log_dur = safe_log_duration(event.get("duration"))
    phase = normalize_beat_phase(event.get("beat_phase"))
    angle = 2.0 * math.pi * phase
    chord_norm = normalize_chord_size(event.get("chord_size"))
    return [log_dur, math.sin(angle), math.cos(angle), chord_norm]


def featurize_events(events: Iterable[dict]) -> dict[str, np.ndarray]:
    """批量特征化。

    返回:
        pitch_index: int64 (N,)  — 词表下标, 供 embedding 查表
        continuous:  float32 (N, 4) — 连续特征, 顺序同 CONTINUOUS_FEATURES
    """
    pitch_indices: list[int] = []
    continuous: list[list[float]] = []
    for event in events:
        pitch_indices.append(pitch_to_index(event.get("pitch")))
        continuous.append(event_continuous_features(event))
    continuous_arr = np.asarray(continuous, dtype=np.float32)
    if continuous_arr.size == 0:
        continuous_arr = continuous_arr.reshape(0, CONTINUOUS_DIM)
    return {
        "pitch_index": np.asarray(pitch_indices, dtype=np.int64),
        "continuous": continuous_arr,
    }


def feature_spec() -> dict:
    """特征规格（随 checkpoint 落盘的元数据；接口冻结, Stage 5 复用）。"""
    return {
        "feature_version": FEATURE_VERSION,
        "used_fields": list(USED_FIELDS),
        "pitch_vocab": {"min": PITCH_MIN, "max": PITCH_MAX, "size": PITCH_VOCAB_SIZE},
        "pitch_embed_dim": PITCH_EMBED_DIM,
        "continuous_features": list(CONTINUOUS_FEATURES),
        "continuous_dim": CONTINUOUS_DIM,
        "total_dim": TOTAL_DIM,
        "min_duration_sec": MIN_DURATION,
    }


class EventFeatureEncoder(nn.Module):
    """事件 -> 特征向量: pitch embedding 拼接连续特征。

    输入:
        pitch_index: LongTensor (B,), 值域 [0, PITCH_VOCAB_SIZE)
        continuous:  FloatTensor (B, CONTINUOUS_DIM)
    输出:
        FloatTensor (B, output_dim)；默认配置下即 (B, 36)
    """

    def __init__(self, pitch_embed_dim: int = PITCH_EMBED_DIM) -> None:
        super().__init__()
        self.pitch_embed_dim = pitch_embed_dim
        self.pitch_embedding = nn.Embedding(PITCH_VOCAB_SIZE, pitch_embed_dim)
        self.output_dim = pitch_embed_dim + CONTINUOUS_DIM

    def forward(self, pitch_index: torch.Tensor, continuous: torch.Tensor) -> torch.Tensor:
        if continuous.shape[-1] != CONTINUOUS_DIM:
            raise ValueError(
                f"continuous 最后一维应为 {CONTINUOUS_DIM}, 实际 {continuous.shape[-1]}"
            )
        emb = self.pitch_embedding(pitch_index)
        return torch.cat([emb, continuous.to(emb.dtype)], dim=-1)
