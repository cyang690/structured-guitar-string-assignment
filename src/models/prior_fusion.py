"""S5.5: 先验融合模块（soft 融合，STAGE5_PLAN §4.5 A）。

公式:
  final_log_prob = log_p_neural + alpha * log_p_dp
  final_log_prob[illegal] = -inf

其中:
  - log_p_neural = log(softmax(neural_logits)) 逐事件 log 概率
  - log_p_dp = log_softmax(-C_i(s)/tau) Stage 3 min-marginal 先验 (合法弦和=1, 非法 -inf)
  - alpha ≥ 0 先验强度；alpha=0 纯神经, alpha→∞ 纯 DP

数学等价于贝叶斯先验融合: p_final ∝ p_neural * p_dp^alpha (归一化后合法弦和=1)。

硬约束（与 Stage 3 一致性）:
  - log_p_dp 来源 = outputs/stage3/dp_prior.npz (冻结, 逐事件 C_i(s) 与 log_p_dp)
  - 首次加载时逐事件断言 log_p_dp 与 build_track_prior 一致 (防两套先验漂移)
  - 不在 soft 路线再加 alpha·log_p_dp 之外的项（hard 路线见 neural_dp.py）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from features.sequence import (  # noqa: E402
    EVAL_STRIDE_EVENTS, MAX_WINDOW_EVENTS,
    collate_windows, merge_window_predictions, prepare_track_windows, split_windows,
)
from models.transformer import TransformerClassifier  # noqa: E402
from evaluation.per_track import OPEN_PITCH  # noqa: E402

INF = float("inf")
EPS = 1e-10  # 防 log(0)


def soft_fuse(
    log_p_neural: np.ndarray,
    log_p_dp: np.ndarray,
    alpha: float,
    legal_mask: np.ndarray,
) -> np.ndarray:
    """soft 融合: final = log_p_neural + alpha * log_p_dp, 非法 -inf。

    Args:
        log_p_neural: (N, 6) 逐事件神经 log 概率（合法弦 ≤0，非法可以是 -inf 或大负数）
        log_p_dp: (N, 6) DP 先验 log 概率（合法弦 ≤0，非法 -inf）
        alpha: 先验强度（≥0）
        legal_mask: (N, 6) bool，True=合法弦

    Returns:
        fused_log_prob: (N, 6) 融合后 log 概率，非法弦 = -inf
        （argmax 即预测；归一化常数与 argmax 无关）
    """
    if log_p_neural.shape != log_p_dp.shape or log_p_neural.shape != legal_mask.shape:
        raise ValueError(f"shape mismatch: neural {log_p_neural.shape}, "
                         f"dp {log_p_dp.shape}, legal {legal_mask.shape}")
    if alpha < 0:
        raise ValueError(f"alpha 应非负, 实际 {alpha}")
    # 防止 0 * -inf = nan：先把非法弦的 -inf 替换成 0（反正会被 mask）
    neural_safe = np.where(legal_mask, log_p_neural, 0.0)
    dp_safe = np.where(legal_mask, log_p_dp, 0.0)
    fused = neural_safe + alpha * dp_safe
    # 非法弦置 -inf（neural 路径可能没 mask）
    fused = np.where(legal_mask, fused, -INF)
    return fused


@torch.no_grad()
def compute_neural_log_prob(
    model: TransformerClassifier,
    events: list[dict],
    device: str,
    max_events: int = MAX_WINDOW_EVENTS,
    stride: int = EVAL_STRIDE_EVENTS,
) -> np.ndarray:
    """Transformer 窗口化 + softmax 概率跨窗平均 -> 逐事件 log 概率。

    与 evaluate_transformer.predict_track 同口径（概率合并），但返回 log 概率
    而非 argmax，供 soft 融合使用。
    """
    if not events:
        return np.zeros((0, 6), dtype=np.float32)
    windows = prepare_track_windows(events, max_events=max_events, stride=stride)
    if not windows:
        return np.zeros((len(events), 6), dtype=np.float32)
    probs_list = []
    for w in windows:
        batch = collate_windows([w])
        pitch = batch["pitch_index"].to(device)
        cont = batch["continuous"].to(device)
        gap = batch["gap"].to(device)
        mask = batch["mask"].to(device)
        logits = model(pitch, cont, gap, mask)
        probs = torch.softmax(logits, dim=-1)
        probs_list.append(probs[0, :len(w["pitch_index"])].cpu().numpy())
    n_ev = len(events)
    chord_groups = [int(e.get("chord_group", 0)) for e in events]
    win_ranges = split_windows(n_ev, chord_groups, max_events, stride)
    merged_prob = merge_window_predictions(probs_list, win_ranges, n_ev)  # (N, 6)
    # log 概率（防 0）；非法弦概率为 0 -> log(0+eps) 很大负数，但后续 mask 会 -inf
    log_p = np.log(np.maximum(merged_prob, EPS)).astype(np.float32)
    return log_p


def predict_with_soft_fusion(
    model: TransformerClassifier,
    events: list[dict],
    log_p_dp: np.ndarray,
    legal_mask: np.ndarray,
    alpha: float,
    device: str,
    max_events: int = MAX_WINDOW_EVENTS,
    stride: int = EVAL_STRIDE_EVENTS,
) -> list[dict]:
    """单 track soft 融合预测。

    Args:
        model: TransformerClassifier（已加载权重，eval 模式）
        events: track 事件列表
        log_p_dp: (N, 6) 该 track 的 DP 先验 log_p_dp
        legal_mask: (N, 6) DP 合法弦 mask
        alpha: 先验强度
        device: torch device

    Returns:
        list[dict] 预测（与 evaluate_transformer.predict_track 同 schema）
    """
    if not events:
        return []
    log_p_neural = compute_neural_log_prob(model, events, device, max_events, stride)
    fused = soft_fuse(log_p_neural, log_p_dp, alpha, legal_mask)
    preds = fused.argmax(axis=-1)
    return [{
        "event_idx": i,
        "chord_group": e["chord_group"],
        "pitch": e["pitch"],
        "true_string": e["string"],
        "pred_string": int(s),
        "pred_fret": int(e["pitch"] - OPEN_PITCH[s]),
    } for i, (e, s) in enumerate(zip(events, preds))]


def load_dp_prior_for_track(
    dp_prior: dict,
    track_id: str,
    events: list[dict],
) -> tuple[np.ndarray, np.ndarray]:
    """从 dp_prior.npz 数据中提取单 track 的 (log_p_dp, legal_mask)。

    dp_prior: dict 含 track_ids (N_total,), event_idx (N_total,),
              log_p_dp (N_total, 6), legal_mask (N_total, 6)
    """
    tids = dp_prior["track_ids"]
    eidx = dp_prior["event_idx"]
    sel = np.where(tids == track_id)[0]
    # 按 event_idx 排序，与 events 列表对齐
    sel = sel[np.argsort(eidx[sel])]
    log_p = dp_prior["log_p_dp"][sel]
    legal = dp_prior["legal_mask"][sel]
    if len(log_p) != len(events):
        raise ValueError(f"track {track_id}: dp_prior {len(log_p)} 事件 != "
                        f"events {len(events)} 事件 (数据不一致)")
    return log_p, legal
