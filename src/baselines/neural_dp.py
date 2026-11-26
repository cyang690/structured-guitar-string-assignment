"""S5.5: neuralized chord-aware DP (hard 解码, STAGE5_PLAN §4.5 B)。

一元代价 = 组内各音符 −neural_logits(i, 分配的弦) 之和；
状态枚举与转移代价原样复用 src/baselines/chord_dp.py 的
enumerate_states + transition_cost_matrix + viterbi（Stage 3 冻结权重）。

单射状态结构性保证: conflict=0、span 违规仅在 Stage 3 已验证的极低率。

明确不在 hard 里再加 alpha·log_p_dp（min-marginal 已含转移代价，
叠加等于双重计数；该排除写入 run_log）。

退化一致性: 神经 logits 均匀时（所有合法弦 logit 相同），一元代价仅来自
弦合法性（合法=0，非法=+inf），hard 解码退化为原 DP（转移代价主导）。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.chord_dp import (  # noqa: E402
    DEFAULT_WEIGHTS, enumerate_states, transition_cost_matrix, unary_cost,
    viterbi, _match_pitches,
)
from evaluation.per_track import OPEN_PITCH  # noqa: E402
from features.sequence import (  # noqa: E402
    EVAL_STRIDE_EVENTS, MAX_WINDOW_EVENTS,
    collate_windows, merge_window_predictions, prepare_track_windows, split_windows,
)
from models.transformer import TransformerClassifier  # noqa: E402

INF = float("inf")


def neural_unary_cost(
    state: dict,
    neural_log_probs: np.ndarray,
    event_indices_in_group: list[int],
) -> float:
    """状态的一元代价 = -sum_r log p_neural(event_r, state.strings[r])。

    用 log 概率（softmax 后）作为神经对每弦的偏好；
    代价越低 = 神经越偏好该弦分配。

    Args:
        state: chord_dp.enumerate_states 的状态 dict (含 strings tuple)
        neural_log_probs: (n_events_in_track, 6) 逐事件神经 log 概率
        event_indices_in_group: 该 group 内事件在 events 列表中的下标

    Returns:
        一元代价（标量）；非法弦分配返回 +inf（理论不会发生，enumerate_states 已保证单射）
    """
    cost = 0.0
    for r, ev_idx in enumerate(event_indices_in_group):
        s = state["strings"][r]
        lp = neural_log_probs[ev_idx, s]
        if not np.isfinite(lp):
            return INF
        cost += -lp
    return cost


def neural_viterbi(
    events: list[dict],
    neural_log_probs: np.ndarray,
    w: dict = DEFAULT_WEIGHTS,
) -> list[dict]:
    """对一段 track 用神经 log 概率作一元代价跑 Viterbi。

    流程:
      1. 按 chord_group 分组（与 chord_dp.predict_track 同顺序）
      2. 每 group 用 enumerate_states 枚举单射状态
      3. 一元代价 = -sum_r neural_log_probs[event_idx, state.strings[r]]
      4. 转移代价原样复用 transition_cost_matrix（Stage 3 冻结权重）
      5. 跑 viterbi（Stage 3 实现，已验证确定性 + 0 冲突）

    Args:
        events: track 事件列表（onset 排序）
        neural_log_probs: (N, 6) 逐事件神经 log 概率（合法弦 ≤0，非法 -inf）
        w: DP 转移代价权重（Stage 3 冻结 best_weights）

    Returns:
        list[dict] 预测（与 chord_dp.predict_track / evaluate_transformer 同 schema）
    """
    groups: dict[int, list[int]] = {}
    group_order: list[int] = []
    for idx, ev in enumerate(events):
        cg = ev["chord_group"]
        if cg not in groups:
            groups[cg] = []
            group_order.append(cg)
        groups[cg].append(idx)

    group_pitches = [[events[i]["pitch"] for i in groups[cg]] for cg in group_order]
    groups_states = [enumerate_states(p) for p in group_pitches]
    T = len(group_order)
    if T == 0:
        return []

    # 一元代价: 神经 -log p
    unary = []
    for t, cg in enumerate(group_order):
        ev_indices = groups[cg]
        costs = np.array([
            neural_unary_cost(s, neural_log_probs, ev_indices) for s in groups_states[t]
        ])
        unary.append(costs)

    # 前向 + 回溯（与 chord_dp.viterbi 同结构，但一元用神经代价）
    F = unary[0].copy()
    backptr: list[np.ndarray] = []
    for t in range(1, T):
        pairs = _match_pitches(group_pitches[t - 1], group_pitches[t])
        trans = transition_cost_matrix(groups_states[t - 1], groups_states[t], pairs, w)
        total = F[:, None] + trans
        bp = np.argmin(total, axis=0)
        F = unary[t] + total[bp, np.arange(total.shape[1])]
        backptr.append(bp)

    best_last = int(np.argmin(F))
    path = [best_last]
    for bp in reversed(backptr):
        path.append(int(bp[path[-1]]))
    path.reverse()

    predictions = []
    for t, (cg, si) in enumerate(zip(group_order, path)):
        state = groups_states[t][si]
        for offset, idx in enumerate(groups[cg]):
            ev = events[idx]
            pred_string, pred_fret = state["assign"][offset]
            predictions.append({
                "event_idx": idx,
                "chord_group": ev["chord_group"],
                "pitch": ev["pitch"],
                "true_string": ev["string"],
                "pred_string": int(pred_string),
                "pred_fret": int(pred_fret),
            })
    predictions.sort(key=lambda p: p["event_idx"])
    return predictions


@torch.no_grad()
def compute_neural_log_prob_for_hard(
    model: TransformerClassifier,
    events: list[dict],
    device: str,
    max_events: int = MAX_WINDOW_EVENTS,
    stride: int = EVAL_STRIDE_EVENTS,
) -> np.ndarray:
    """Transformer 窗口化 + softmax 概率跨窗平均 -> 逐事件 log 概率（hard 路线用）。

    与 prior_fusion.compute_neural_log_prob 同实现；单独命名以明确 hard 路线
    神经部分与 soft 路线严格一致（同一 checkpoint、同一窗口合并口径）。
    """
    from models.prior_fusion import compute_neural_log_prob
    return compute_neural_log_prob(model, events, device, max_events, stride)


def predict_with_hard_fusion(
    model: TransformerClassifier,
    events: list[dict],
    w: dict,
    device: str,
    max_events: int = MAX_WINDOW_EVENTS,
    stride: int = EVAL_STRIDE_EVENTS,
) -> list[dict]:
    """单 track hard 解码预测。

    流程:
      1. Transformer 窗口化 + 概率合并 -> 逐事件 log 概率
      2. 用神经 log 概率作一元代价跑 Viterbi（转移代价用 Stage 3 冻结权重）
      3. 单射状态结构性保证 conflict=0

    明确不加 alpha·log_p_dp（min-marginal 已含转移代价，叠加=双重计数）。
    """
    if not events:
        return []
    log_p_neural = compute_neural_log_prob_for_hard(model, events, device, max_events, stride)
    return neural_viterbi(events, log_p_neural, w)
