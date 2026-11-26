"""S5.1: 序列窗口切分、合并与位置编码（Stage 5 Transformer 专用）。

STAGE5_PLAN §4.1–4.2:
  - 窗长 ≤128 事件，按 chord_group 对齐（同一组绝不切到两个窗）
  - 训练窗：不重叠（stride = 窗长），每事件每 epoch 恰好计一次损失
  - 评价窗：stride = 64（同样 group 对齐），重叠事件的 softmax 概率跨窗平均后 argmax
  - gap 特征：log1p(onset_i - onset_{i-1})，首事件 gap=0
  - 正弦位置编码：窗内序号，无参数

共享约束（不改动 Stage 4 冻结件）：
  - event_features v1.0 的 36 维当前事件特征原样复用
  - gap + 位置编码是 Transformer 专用增补（总计划 §3.3 许可）
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

MAX_WINDOW_EVENTS = 128
EVAL_STRIDE_EVENTS = 64


def split_windows(
    n_events: int,
    chord_groups: Sequence[int],
    max_events: int = MAX_WINDOW_EVENTS,
    stride: int | None = None,
) -> list[tuple[int, int]]:
    """将长度为 n_events 的序列切成 (start, end) 窗口索引区间。

    约束：
      - 每个窗口 ≤ max_events 个事件
      - chord_group 相同的连续事件必须落在同一窗口（group 绝不切断）
      - 若单个 group 超过 max_events（实际数据不发生），允许该窗超长

    Args:
        n_events: 序列总事件数
        chord_groups: 长度为 n_events 的整数序列，每个事件所属和弦组编号
            （必须与事件序列同序排好）
        max_events: 每窗最大事件数
        stride: 步长；None 表示非重叠（stride = 上一窗长度），用于训练；
            正整数表示评价用重叠窗
    """
    if n_events == 0:
        return []
    if len(chord_groups) != n_events:
        raise ValueError(f"chord_groups 长度 {len(chord_groups)} != n_events {n_events}")
    windows: list[tuple[int, int]] = []
    pos = 0
    while pos < n_events:
        # 从 pos 开始，取 ≤max_events 的最长完整 group 前缀
        end = pos + max_events
        if end >= n_events:
            end = n_events
        else:
            # 回退 end 到不切断 group 的位置
            # 如果 end 处的 group 与 end-1 不同，end 是安全边界
            # 如果相同，需要回退到该 group 的起始处
            g_at_end = chord_groups[end]
            g_before_end = chord_groups[end - 1]
            if g_at_end == g_before_end:
                # end 落在 group 中间，回退到该 group 的起点
                back = end - 1
                while back > pos and chord_groups[back - 1] == g_at_end:
                    back -= 1
                end = back
        if end <= pos:
            # 单个 group 超过 max_events，直接取整个（允许超长）
            end = pos + max_events
            if end > n_events:
                end = n_events
        windows.append((pos, end))
        if stride is None:
            advance = end - pos  # 非重叠
        else:
            advance = stride
        pos += advance
        # 防止 stride 导致回退死循环（stride <= max_events 已保证前进）
        if advance <= 0:
            # 安全兜底：至少前进 1
            pos = windows[-1][0] + 1
            # 重设上一个窗口的 end
            windows[-1] = (windows[-1][0], max(windows[-1][1], windows[-1][0] + 1))
    return windows


def merge_window_predictions(
    probs_list: list[np.ndarray],
    window_ranges: list[tuple[int, int]],
    n_events: int,
) -> np.ndarray:
    """跨重叠窗口合并 softmax 概率，取平均。

    对每个事件，收集它出现的所有窗口的概率，取均值。
    未被任何窗口覆盖的事件（不应发生）概率置 0。

    Args:
        probs_list: 每个窗口的 softmax 概率 (W_i, C) 或整个窗口的 (W_i, 6)
        window_ranges: split_windows 的返回值
        n_events: 序列总事件数

    Returns:
        (n_events, C) 的平均概率
    """
    if n_events == 0:
        return np.zeros((0, 0), dtype=np.float32)
    # 从第一个窗口推断类别数
    n_classes = probs_list[0].shape[-1] if probs_list else 6
    accum = np.zeros((n_events, n_classes), dtype=np.float64)
    counts = np.zeros(n_events, dtype=np.int32)
    for probs, (start, end) in zip(probs_list, window_ranges):
        w_len = end - start
        if len(probs) != w_len:
            raise ValueError(
                f"probs 长度 {len(probs)} != 窗口长度 {w_len} (start={start}, end={end})"
            )
        accum[start:end] += probs
        counts[start:end] += 1
    # 平均（每事件合并权重和 = 1）
    safe_counts = np.maximum(counts, 1).reshape(-1, 1)
    merged = (accum / safe_counts).astype(np.float32)
    return merged


def compute_gaps(events: Sequence[dict]) -> np.ndarray:
    """log1p(onset gap) 特征，首事件 gap=0。

    Args:
        events: 已按 onset 排序的事件列表

    Returns:
        (N,) float32 数组
    """
    n = len(events)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    onsets = np.array([e.get("onset", 0.0) for e in events], dtype=np.float64)
    if n == 1:
        return np.zeros(1, dtype=np.float32)
    diffs = np.diff(onsets)
    # 负 gap（排序错误）回退为 0
    diffs = np.maximum(diffs, 0.0)
    gaps = np.zeros(n, dtype=np.float32)
    gaps[1:] = np.log1p(diffs)
    return gaps


class SinusoidalPositionalEncoding(nn.Module):
    """标准正弦位置编码（无参数）。

    输入: (B, L, d_model)
    输出: (B, L, d_model)，加上位置编码
    支持 L > max_len 时自动扩展。
    """

    def __init__(self, d_model: int, max_len: int = MAX_WINDOW_EVENTS) -> None:
        super().__init__()
        self.d_model = d_model
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            # d_model 为奇数时，最后一维只取 sin
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d_model)
        L = x.size(1)
        if L > self.pe.size(1):
            # 动态扩展（超长 group 场景）
            pe = self._extend_pe(L)
        else:
            pe = self.pe[:, :L]
        return x + pe

    def _extend_pe(self, length: int) -> torch.Tensor:
        pe = torch.zeros(length, self.d_model, device=self.pe.device)
        position = torch.arange(0, length, dtype=torch.float32, device=self.pe.device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float32, device=self.pe.device)
            * (-math.log(10000.0) / self.d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if self.d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        return pe.unsqueeze(0)


def collate_windows(
    windows_data: list[dict[str, np.ndarray]],
    pad_value: float = 0.0,
) -> dict[str, torch.Tensor]:
    """将不等长的窗口列表批处理为 padded tensor。

    Args:
        windows_data: 每个元素含 keys:
            pitch_index (W_i,), continuous (W_i, 4), gap (W_i,), string (W_i,)

    Returns:
        pitch_index: (B, L_max) long
        continuous: (B, L_max, 4) float
        gap: (B, L_max) float
        string: (B, L_max) long
        mask: (B, L_max) bool — True=有效, False=pad
    """
    if not windows_data:
        return {
            "pitch_index": torch.zeros(0, 0, dtype=torch.long),
            "continuous": torch.zeros(0, 0, 4, dtype=torch.float32),
            "gap": torch.zeros(0, 0, dtype=torch.float32),
            "string": torch.zeros(0, 0, dtype=torch.long),
            "mask": torch.zeros(0, 0, dtype=torch.bool),
        }
    max_len = max(len(w["pitch_index"]) for w in windows_data)
    B = len(windows_data)
    pitch = torch.full((B, max_len), pad_value, dtype=torch.long)
    cont = torch.zeros(B, max_len, 4, dtype=torch.float32)
    gap = torch.zeros(B, max_len, dtype=torch.float32)
    string = torch.zeros(B, max_len, dtype=torch.long)
    mask = torch.zeros(B, max_len, dtype=torch.bool)
    for i, w in enumerate(windows_data):
        wl = len(w["pitch_index"])
        pitch[i, :wl] = torch.from_numpy(w["pitch_index"].astype(np.int64))
        cont[i, :wl] = torch.from_numpy(w["continuous"].astype(np.float32))
        gap[i, :wl] = torch.from_numpy(w["gap"].astype(np.float32))
        string[i, :wl] = torch.from_numpy(w["string"].astype(np.int64))
        mask[i, :wl] = True
    return {"pitch_index": pitch, "continuous": cont, "gap": gap,
            "string": string, "mask": mask}


def prepare_track_windows(
    events: list[dict],
    max_events: int = MAX_WINDOW_EVENTS,
    stride: int | None = None,
) -> list[dict[str, np.ndarray]]:
    """对一条 track 切窗并提取特征（含 gap）。

    返回 list of {pitch_index, continuous, gap, string}，每元素为一个窗口。
    """
    from features.event_features import featurize_events

    n = len(events)
    if n == 0:
        return []
    chord_groups = [e.get("chord_group", 0) for e in events]
    # 确保是整数序列
    chord_groups = [int(g) for g in chord_groups]
    windows = split_windows(n, chord_groups, max_events, stride)
    feats = featurize_events(events)
    gaps = compute_gaps(events)
    strings = np.array([e.get("string", 0) for e in events], dtype=np.int64)
    result = []
    for start, end in windows:
        result.append({
            "pitch_index": feats["pitch_index"][start:end],
            "continuous": feats["continuous"][start:end],
            "gap": gaps[start:end],
            "string": strings[start:end],
        })
    return result
