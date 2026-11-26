"""Chord-aware DP（Baseline 2: minimum-motion）。

S3.3 步骤 A：chord group 候选状态枚举 + beam 剪枝。
  - 对一个 group 的 pitch 列表，笛卡尔积枚举每个音的合法 (string, fret)；
  - 过滤同弦冲突（单射约束：一根弦同一时刻最多一个音）；
  - 状态数超过 max_states 时按代理 unary 代价保留最优的前 max_states 个。

一个"状态" = 组内每个音符的一个 (string, fret) 指派方案。
后续 S3.4 在状态序列上跑 Viterbi，S3.6 在同一状态空间上做 forward-backward。
"""
from __future__ import annotations

import itertools
import statistics

from .legal_strings import legal_strings

# beam 截断用的代理 unary 代价（非 S3.4 的加权代价，仅用于剪枝排序）：
# 跨度为主惩罚 + 把位轻微惩罚，量纲无实际意义，只要求单调合理。
_PRUNE_SPAN_WEIGHT = 1.0
_PRUNE_POS_WEIGHT = 0.1


def _proxy_unary(assignments: tuple[tuple[int, int], ...]) -> float:
    """代理 unary：fret 跨度 + 0.1 * 平均品位。

    assignments: 按音符顺序的 (string, fret) 元组。
    """
    frets = [f for _, f in assignments]
    span = max(frets) - min(frets)
    return _PRUNE_SPAN_WEIGHT * span + _PRUNE_POS_WEIGHT * (sum(frets) / len(frets))


def enumerate_states(
    pitches: list[int],
    max_states: int = 2000,
    max_span: int | None = None,
) -> list[dict]:
    """枚举一个 chord group 的所有无同弦冲突状态。

    Args:
        pitches: 组内音符的整数 MIDI pitch（按 event 顺序）。
        max_states: beam 上限；超出时按代理 unary 保留最优前 max_states 个。
        max_span: 手掌跨度硬过滤（>max_span 的状态直接丢弃）；None=不过滤。
            默认关闭：真值中存在跨度较大的和弦，硬过滤可能使组无解，
            跨度代价在 S3.4 中以 soft penalty（w_span）处理。

    Returns:
        状态列表，每个状态为 dict (计划 §3.3 步骤 A 第 3 点):
        {
          "assign":      tuple[(string, fret), ...],  # 与 pitches 顺序对齐
          "strings":     tuple[int, ...],             # 每音的弦
          "frets":       tuple[int, ...],             # 每音的品
          "string_set":  frozenset[int],              # 弦集合
          "min_fret":    int,                         # 组内最低品
          "max_fret":    int,                         # 组内最高品
          "median_fret": float,                       # 中位品（S3.4 hand_pos）
          "mean_fret":   float,                       # 平均品（S3.4 w_high）
          "span":        int,                         # max_fret - min_fret
          "n_open":      int,                         # 空弦数（fret==0）
        }
        列表按 (代理 unary, assign) 升序排序，保证确定性。

    Raises:
        ValueError: 某个音高在 0-24 品内无任何合法弦（数据保证不发生，
                    显式报错以便及时发现坏输入）。
    """
    if not pitches:
        return []

    per_note = [legal_strings(p) for p in pitches]
    for p, cands in zip(pitches, per_note):
        if not cands:
            raise ValueError(f"pitch {p} has no legal string/fret (0-24)")

    raw = itertools.product(*per_note)  # 每元素: ((string, fret), ...) 按音排序
    states: list[tuple[float, dict]] = []
    for assign in raw:
        strings = [s for s, _ in assign]
        if len(set(strings)) != len(strings):  # 同弦冲突，丢弃
            continue
        frets = [f for _, f in assign]
        min_fret, max_fret = min(frets), max(frets)
        span = max_fret - min_fret
        if max_span is not None and span > max_span:
            continue
        states.append((
            _proxy_unary(assign),
            {
                "assign": assign,
                "strings": tuple(strings),
                "frets": tuple(frets),
                "string_set": frozenset(strings),
                "min_fret": min_fret,
                "max_fret": max_fret,
                "median_fret": float(statistics.median(frets)),
                "mean_fret": sum(frets) / len(frets),
                "span": span,
                "n_open": sum(1 for f in frets if f == 0),
            },
        ))

    if not states:
        return []

    # beam 剪枝: 按代理 unary 升序截断；并列时代码路径确定（Python sort 稳定，
    # 再以 assign 作次序键保证完全确定性）
    states.sort(key=lambda su: (su[0], su[1]["assign"]))
    if len(states) > max_states:
        states = states[:max_states]
    return [s for _, s in states]


# =================================================================
# S3.4: Chord-aware Viterbi DP（minimum-motion baseline）
# =================================================================

import numpy as np  # noqa: E402  (向量化的状态间转移代价矩阵)

# 初始代价权重（计划 §3.3 步骤 B/C；allowed_span 初值 4 来自 Stage 2 统计）。
# 仅 S3.5 会在 val（player 01）上网格搜索后更新，全程不看 test。
DEFAULT_WEIGHTS = {
    "w_span": 1.0,        # 跨度超限惩罚
    "allowed_span": 4,    # 舒适手掌跨度（品）
    "w_high": 0.1,        # 高把位惩罚（平均品位）
    "w_open": 0.0,        # 空弦奖励/惩罚（可负；初始中性，交网格搜索）
    "w_move": 1.0,        # 手部中心移动距离
    "w_jump": 2.0,        # 大换把额外惩罚（一次触发）
    "jump_thresh": 5.0,   # 大换把阈值（品）
    "w_string": 0.5,      # 同音高延续却换弦的惩罚（每音）
}


def unary_cost(state: dict, w: dict = DEFAULT_WEIGHTS) -> float:
    """状态自身代价（计划 §3.3 步骤 B）。

    unary = w_span * max(0, span - allowed_span)   # 手掌张开超限
          + w_high * mean_fret                     # 高把位
          + w_open * n_open                        # 空弦（可负=奖励）
    """
    return (w["w_span"] * max(0, state["span"] - w["allowed_span"])
            + w["w_high"] * state["mean_fret"]
            + w["w_open"] * state["n_open"])


def _match_pitches(pitches_prev: list[int], pitches_cur: list[int]) -> list[tuple[int, int]]:
    """相邻两组按 pitch 值匹配的音符索引对 [(i_prev, i_cur), ...]。

    同组内重复音高（同度音）按出现顺序一一配对，保证确定性。
    用于 w_string：延续到下一组的同音高音换弦才计惩罚。
    """
    from collections import defaultdict
    prev_idx = defaultdict(list)
    cur_idx = defaultdict(list)
    for i, p in enumerate(pitches_prev):
        prev_idx[p].append(i)
    for j, p in enumerate(pitches_cur):
        cur_idx[p].append(j)
    pairs = []
    for p in sorted(set(prev_idx) & set(cur_idx)):
        pairs.extend(zip(prev_idx[p], cur_idx[p]))
    return pairs


def transition_cost_matrix(
    states_prev: list[dict],
    states_cur: list[dict],
    pitch_pairs: list[tuple[int, int]],
    w: dict = DEFAULT_WEIGHTS,
) -> np.ndarray:
    """相邻两组所有状态对的转移代价矩阵，shape=(len(prev), len(cur))。

    trans(i, j) = w_move * |hand_pos(j) - hand_pos(i)|      # hand_pos=中位品
                + w_jump * 1[|hand_pos 差| > jump_thresh]    # 大换把
                + w_string * (同音延续中换弦的音符数)
    """
    hp_prev = np.array([s["median_fret"] for s in states_prev])
    hp_cur = np.array([s["median_fret"] for s in states_cur])
    move = np.abs(hp_cur[None, :] - hp_prev[:, None])
    cost = w["w_move"] * move
    if w["w_jump"]:
        cost += w["w_jump"] * (move > w["jump_thresh"])
    if w["w_string"] and pitch_pairs:
        a = np.array([i for i, _ in pitch_pairs])
        b = np.array([j for _, j in pitch_pairs])
        # 每状态取被匹配音符的弦: shape (n_prev, n_match) / (n_cur, n_match)
        s_prev = np.array([s["strings"] for s in states_prev])[:, a]
        s_cur = np.array([s["strings"] for s in states_cur])[:, b]
        changed = (s_prev[:, None, :] != s_cur[None, :, :]).sum(axis=2)
        cost = cost + w["w_string"] * changed
    return cost


def viterbi(
    group_pitches: list[list[int]],
    groups_states: list[list[dict]],
    w: dict = DEFAULT_WEIGHTS,
) -> tuple[list[int], float]:
    """在状态序列上跑 Viterbi，返回 (最优路径的状态下标列表, 总代价)。

    F[0][j] = unary(j)
    F[t][j] = unary(j) + min_i ( F[t-1][i] + trans(i, j) )
    backptr[t][j] = argmin_i (...)   # 并列取状态序号最小者（确定性）

    Args:
        group_pitches: 每个 group 的 pitch 列表（与状态枚举时一致，用于 w_string 匹配）。
        groups_states: 每个 group 的候选状态列表（enumerate_states 的输出）。
        w: 代价权重。
    """
    T = len(groups_states)
    if T == 0:
        return [], 0.0
    for t, states in enumerate(groups_states):
        if not states:
            raise ValueError(f"group {t} has no candidate state (empty state set)")
    if len(group_pitches) != T:
        raise ValueError("group_pitches and groups_states length mismatch")

    # 各组状态数不同（ragged），unary 按组存为一维数组列表
    unary = [np.array([unary_cost(s, w) for s in states]) for states in groups_states]

    # 前向
    F = unary[0].copy()
    backptr: list[np.ndarray] = []
    for t in range(1, T):
        pairs = _match_pitches(group_pitches[t - 1], group_pitches[t])
        trans = transition_cost_matrix(groups_states[t - 1], groups_states[t], pairs, w)
        total = F[:, None] + trans           # (n_prev, n_cur)
        bp = np.argmin(total, axis=0)        # 并列取最小下标（np.argmin 首个最小值）
        F = unary[t] + total[bp, np.arange(total.shape[1])]
        backptr.append(bp)

    # 回溯
    best_last = int(np.argmin(F))
    total_cost = float(F[best_last])
    path = [best_last]
    for bp in reversed(backptr):
        path.append(int(bp[path[-1]]))
    path.reverse()
    return path, total_cost


def predict_track(events: list[dict], w: dict = DEFAULT_WEIGHTS) -> list[dict]:
    """对一段 track 的事件列表做 chord-aware DP 预测（与 lowest_fret 输出同构）。

    events 需含 pitch / onset / string(真值) / fret(真值) /
    chord_group / chord_size，且按 onset 排序（data_io.load_tracks 保证）。
    """
    # 按 chord_group 分组，保持事件出现顺序（= onset 序）
    groups: dict[int, list[int]] = {}       # cg -> 事件下标（在 events 内）
    group_order: list[int] = []
    for idx, ev in enumerate(events):
        cg = ev["chord_group"]
        if cg not in groups:
            groups[cg] = []
            group_order.append(cg)
        groups[cg].append(idx)

    group_pitches = [[events[i]["pitch"] for i in groups[cg]] for cg in group_order]
    groups_states = [enumerate_states(p) for p in group_pitches]
    path, _ = viterbi(group_pitches, groups_states, w)

    predictions = []
    for t, (cg, si) in enumerate(zip(group_order, path)):
        state = groups_states[t][si]
        for offset, idx in enumerate(groups[cg]):
            ev = events[idx]
            pred_string, pred_fret = state["assign"][offset]
            predictions.append({
                "event_idx": idx,
                "pitch": ev["pitch"],
                "onset": ev["onset"],
                "chord_group": ev["chord_group"],
                "chord_size": ev["chord_size"],
                "pred_string": pred_string,
                "pred_fret": pred_fret,
                "true_string": ev["string"],
                "true_fret": ev["fret"],
                "legal": True,
            })
    predictions.sort(key=lambda p: p["event_idx"])
    return predictions
