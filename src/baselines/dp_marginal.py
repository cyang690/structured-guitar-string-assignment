"""S3.6: Forward-backward min-marginal (总计划 §4.3 的严格实现)。

定义 (逐条对照 PROJECT_PLAN_REVISED.md §4.3):
  前向  F[t][j] = unary(j)                          (t = 0)
        F[t][j] = unary(j) + min_i (F[t-1][i] + trans(i, j))
  后向  B[T-1][j] = 0
        B[t][j] = min_k (trans(j, k) + unary(k) + B[t+1][k])
  状态 min-marginal:
        C_state[t][j] = F[t][j] + B[t][j]
        = 约束路径经过状态 j 时的整条序列最小总代价
  事件级 (总计划原文: "和弦事件的单音 min-marginal, 从所有包含
  '该音使用该弦'的合法和弦状态中取最低路径代价"):
        C_i(s) = min{ C_state[t][j] : j 中第 r 个音的弦 = s }
        无合法状态 -> +inf (cost) / False (mask)
  代价 -> 概率 (总计划原文公式):
        log_p_dp(i, s) = log_softmax(-C_i(s) / tau)
        非法弦 = -inf

性质 (测试覆盖):
  - min_s C_i(s) = C_total 对每个事件恒成立 (任意最优路径必给每个音
    分配某根弦, 且所有状态被枚举到);
  - C_i(viterbi 弦) = C_total -> argmax log_p_dp 与 Viterbi 一致
    (数学上与 tau 无关, tau 只控制分布锐度);
  - 合法弦概率和 = 1, 非法弦 = -inf。
"""
from __future__ import annotations

import numpy as np

from .chord_dp import (
    _match_pitches, enumerate_states, transition_cost_matrix, unary_cost,
)

INF = float("inf")


def min_marginal_costs(
    events: list[dict],
    w: dict,
) -> tuple[np.ndarray, np.ndarray, float]:
    """对一段 track 计算每个事件的弦级 min-marginal 代价 C_i(s)。

    Args:
        events: 该 track 的事件列表 (onset 排序, 含 pitch/chord_group/chord_size)。
        w: DP 代价权重 (S3.5 调定值)。

    Returns:
        costs: (N, 6) float64, C_i(s); 非法弦 = +inf。
        legal: (N, 6) bool, 事件 i 的弦 s 是否有至少一个合法状态。
        c_total: 该 track 全局最优总代价 (= min_s C_i(s), 对每个 i 成立)。
    """
    # 按 chord_group 分组 (与 chord_dp.predict_track 相同的确定性顺序)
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

    unary = [np.array([unary_cost(s, w) for s in states]) for states in groups_states]

    # 前向 F
    F = [unary[0].copy()]
    trans: list[np.ndarray] = [None] * max(T - 1, 0)  # trans[t]: group t -> t+1
    for t in range(1, T):
        pairs = _match_pitches(group_pitches[t - 1], group_pitches[t])
        M = transition_cost_matrix(groups_states[t - 1], groups_states[t], pairs, w)
        trans[t - 1] = M
        F.append(unary[t] + (F[t - 1][:, None] + M).min(axis=0))

    # 后向 B
    B: list[np.ndarray | None] = [None] * T
    B[T - 1] = np.zeros(len(groups_states[T - 1]))
    for t in range(T - 2, -1, -1):
        # B[t][j] = min_k ( trans[j,k] + unary[k] + B[t+1][k] )
        B[t] = (trans[t] + (unary[t + 1] + B[t + 1])[None, :]).min(axis=1)

    # 状态级 min-marginal
    C_state = [F[t] + B[t] for t in range(T)]
    c_total = float(F[T - 1].min())

    # 事件级: 对每个 (group, 音 r) 聚合到 6 根弦
    N = len(events)
    costs = np.full((N, 6), INF)
    legal = np.zeros((N, 6), dtype=bool)
    for t, cg in enumerate(group_order):
        n_states = len(groups_states[t])
        str_arr = np.array([s["strings"] for s in groups_states[t]])  # (n_states, n_notes)
        for r, ev_idx in enumerate(groups[cg]):
            for s in range(6):
                mask = str_arr[:, r] == s
                if mask.any():
                    costs[ev_idx, s] = float(C_state[t][mask].min())
                    legal[ev_idx, s] = True
    return costs, legal, c_total


def costs_to_log_p_dp(costs: np.ndarray, tau: float) -> np.ndarray:
    """log_p_dp(i,s) = log_softmax(-C_i(s)/tau), 非法弦 (+inf) = -inf。

    仅对合法弦做 logsumexp, 保证合法弦概率和 = 1 (总计划 §4.3)。
    """
    assert tau > 0
    logits = -costs / tau          # C=+inf -> logit=-inf
    out = np.full_like(logits, -INF)
    finite = np.isfinite(logits)
    for i in range(logits.shape[0]):
        row = logits[i]
        m = finite[i]
        if not m.any():
            raise ValueError(f"event {i} has no legal string")
        lse = np.log(np.exp(row[m] - row[m].max()).sum()) + row[m].max()
        out[i, m] = row[m] - lse
    return out


def build_track_prior(
    events: list[dict],
    w: dict,
    tau: float,
) -> dict:
    """单 track: min-marginal + 内部一致性自检, 返回 npz 行数据。

    内部一致性: argmax_s log_p_dp 的弦, 其 C 必等于该行最小 C
    (即最优路径代价)。与 chord_dp.viterbi 回溯路径的外部一致性
    (允许并列) 在 scripts/run_dp_prior.py 中逐事件统计并报告。
    """
    costs, legal, c_total = min_marginal_costs(events, w)
    log_p = costs_to_log_p_dp(costs, tau)

    # 一致性: 每个事件 argmax_s log_p_dp 对应的弦, 其 C 必须等于行最小 C
    ok = np.all(np.abs(costs[np.arange(len(events)), np.argmax(log_p, axis=1)]
                       - costs.min(axis=1)) < 1e-6)
    if not ok:
        raise AssertionError("min-marginal argmax inconsistent with optimal cost")

    return {
        "costs": costs,
        "log_p_dp": log_p,
        "legal_mask": legal,
        "c_total": c_total,
    }
