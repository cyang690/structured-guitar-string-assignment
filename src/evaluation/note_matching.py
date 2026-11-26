"""Stage 6 端到端音符匹配器。

协议 (STAGE6_PLAN.md §4.3, §5.3, 冻结于 S6-C):

1. 主匹配规则:
   - prediction 与 truth 的 MIDI pitch 相同;
   - onset 绝对误差不超过 ``onset_tolerance`` (默认 0.05 s = 50 ms, 主协议);
   - 每个 prediction 与 truth 最多匹配一次 (一对一);
   - 在候选边中按 onset 绝对误差最小进行确定性一对一最小代价二分匹配;
   - 若并列, 以稳定 event ID 打破.

2. 实现要点:
   - 按 track、按 pitch 分组, 每组内用 ``scipy.optimize.linear_sum_assignment``
     求最小代价二分匹配 (非贪心), 避免贪心顺序产生次优匹配;
   - 超过 ``onset_tolerance`` 的候选边被排除 (代价设为极大值, 匹配后丢弃);
   - 并列打破: 以微小的排序距离代价优先对齐稳定 event ID,
     子表已按 (onset, event_id) 排序, 因此下标顺序即稳定 event ID 顺序;
   - offset/duration 不作匹配门槛, 只随匹配结果携带供误差描述.

3. 退化与边界:
   - 空 truth / 空 pred 显式返回, matched=[] 且 unmatched 为全部;
   - 某 pitch 只在一侧出现时, 该侧全部记为 unmatched;
   - 全部候选边越界时, 该 pitch 的两侧全部 unmatched.

20/30/100 ms 仅作事后敏感性分析, 不替换 50 ms 主协议; 调用方需显式传不同
``onset_tolerance`` 并在产物中记录其属于敏感性而非主结果.

不使用 test truth 调 threshold 或匹配规则; 不删除空预测 track.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

# 主协议冻结的 onset 容差 (秒).
DEFAULT_ONSET_TOLERANCE = 0.05
# 越界候选边的代价 (远大于任何合法 onset 误差, 但有限以避免数值问题).
_FORBIDDEN_COST = 1.0e6
# 并列时优先较小 event ID，并让相邻排序的事件配对。
_TIEBREAK_WEIGHT = 1.0e-12


def _onset(ev: dict) -> float:
    """统一读取 onset 字段: GAPS 用 ``onset_sec``, truth 用 ``onset``."""
    if "onset_sec" in ev:
        return float(ev["onset_sec"])
    if "onset" in ev:
        return float(ev["onset"])
    raise KeyError(f"event missing onset field: {ev}")


def _pitch(ev: dict) -> int:
    return int(ev["pitch"])


def _event_id(ev: dict, fallback_index: int, track_id: str, side: str) -> str:
    """稳定 event ID; 缺失时按 track+side+输入下标合成 (输入需按 onset 排序)."""
    if "event_id" in ev:
        return str(ev["event_id"])
    return f"{track_id}:{side}:{fallback_index:06d}"


@dataclass
class MatchedPair:
    """一条 truth-prediction 匹配对."""

    truth_index: int          # 在输入 truth_events 中的下标
    pred_index: int           # 在输入 pred_events 中的下标
    pitch: int
    truth_onset: float
    pred_onset: float
    onset_error: float        # |truth_onset - pred_onset| (秒)
    truth_event_id: str
    pred_event_id: str
    # 误差描述项 (不作匹配门槛), 缺失为 None.
    truth_offset: float | None = None
    pred_offset: float | None = None
    truth_duration: float | None = None
    pred_duration: float | None = None


@dataclass
class MatchResult:
    """单条 track 的匹配结果."""

    track_id: str
    onset_tolerance: float
    truth_count: int
    pred_count: int
    matched: list[MatchedPair] = field(default_factory=list)
    unmatched_truth: list[int] = field(default_factory=list)   # truth_events 下标
    unmatched_pred: list[int] = field(default_factory=list)    # pred_events 下标

    @property
    def n_matched(self) -> int:
        return len(self.matched)

    @property
    def is_empty_truth(self) -> bool:
        return self.truth_count == 0

    @property
    def is_empty_pred(self) -> bool:
        return self.pred_count == 0


def _normalize_events(
    events: list[dict], track_id: str, side: str
) -> list[dict]:
    """补齐 event_id 并返回按 (onset, event_id) 稳定排序的副本.

    输入下标在合成 event_id 后保留为 ``_orig_index``, 用于回写 MatchedPair
    的原始下标. 排序仅决定二分匹配的行/列顺序 (即并列打破顺序), 不影响原下标.
    """
    enriched = []
    for i, ev in enumerate(events):
        e = dict(ev)
        e["_orig_index"] = i
        e["_onset"] = _onset(ev)
        e["_pitch"] = _pitch(ev)
        e["_event_id"] = _event_id(ev, i, track_id, side)
        enriched.append(e)
    enriched.sort(key=lambda x: (x["_onset"], x["_event_id"]))
    return enriched


def match_notes(
    truth_events: list[dict],
    pred_events: list[dict],
    *,
    track_id: str = "",
    onset_tolerance: float = DEFAULT_ONSET_TOLERANCE,
) -> MatchResult:
    """对单条 track 执行 pitch-aware ±onset_tolerance 一对一最小代价二分匹配.

    truth_events / pred_events 为 dict 列表, 每项至少含:
      - ``pitch`` (int MIDI)
      - ``onset_sec`` 或 ``onset`` (秒)
    可选: ``event_id``, ``offset_sec``/``offset``, ``duration``.

    返回 :class:`MatchResult`. 空输入安全.
    """
    truth = _normalize_events(truth_events, track_id, "truth")
    pred = _normalize_events(pred_events, track_id, "gaps")

    result = MatchResult(
        track_id=track_id,
        onset_tolerance=float(onset_tolerance),
        truth_count=len(truth_events),
        pred_count=len(pred_events),
    )

    if not truth or not pred:
        result.unmatched_truth = [e["_orig_index"] for e in truth]
        result.unmatched_pred = [e["_orig_index"] for e in pred]
        return result

    # 按 pitch 分组 (只处理两侧都出现的 pitch).
    truth_by_pitch: dict[int, list[dict]] = {}
    pred_by_pitch: dict[int, list[dict]] = {}
    for e in truth:
        truth_by_pitch.setdefault(e["_pitch"], []).append(e)
    for e in pred:
        pred_by_pitch.setdefault(e["_pitch"], []).append(e)

    matched_truth_idx: set[int] = set()
    matched_pred_idx: set[int] = set()

    for pitch in sorted(set(truth_by_pitch) & set(pred_by_pitch)):
        t_sub = truth_by_pitch[pitch]
        p_sub = pred_by_pitch[pitch]
        n_t, n_p = len(t_sub), len(p_sub)
        # 代价矩阵: |Δonset|, 越界设极大值, 加极小并列打破项.
        C = np.full((n_t, n_p), _FORBIDDEN_COST, dtype=float)
        for i in range(n_t):
            for j in range(n_p):
                d = abs(t_sub[i]["_onset"] - p_sub[j]["_onset"])
                if d <= onset_tolerance:
                    # 单用 i+j 在完整指派中总和恒定，不能打破配对并列。
                    # 平方距离使排序相近的 event ID 优先配对；i+j 在矩形
                    # 匹配时优先选较小 ID。系数只处理数值并列。
                    C[i, j] = d + _TIEBREAK_WEIGHT * (
                        i + j + (i - j) ** 2 / (max(n_t, n_p) + 1))
        # linear_sum_assignment 对矩形矩阵求 min(m,n) 大小的最小代价匹配.
        row_ind, col_ind = linear_sum_assignment(C)
        for i, j in zip(row_ind, col_ind):
            d = abs(t_sub[i]["_onset"] - p_sub[j]["_onset"])
            if d > onset_tolerance:
                # 越界匹配 (因 _FORBIDDEN_COST 被强制选中), 丢弃, 两侧都算未匹配.
                continue
            t_ev = t_sub[i]
            p_ev = p_sub[j]
            result.matched.append(MatchedPair(
                truth_index=t_ev["_orig_index"],
                pred_index=p_ev["_orig_index"],
                pitch=pitch,
                truth_onset=t_ev["_onset"],
                pred_onset=p_ev["_onset"],
                onset_error=float(d),
                truth_event_id=t_ev["_event_id"],
                pred_event_id=p_ev["_event_id"],
                truth_offset=_opt_float(t_ev, ("offset_sec", "offset")),
                pred_offset=_opt_float(p_ev, ("offset_sec", "offset")),
                truth_duration=_opt_float(t_ev, ("duration",)),
                pred_duration=_opt_float(p_ev, ("duration",)),
            ))
            matched_truth_idx.add(t_ev["_orig_index"])
            matched_pred_idx.add(p_ev["_orig_index"])

    result.unmatched_truth = [e["_orig_index"] for e in truth
                              if e["_orig_index"] not in matched_truth_idx]
    result.unmatched_pred = [e["_orig_index"] for e in pred
                             if e["_orig_index"] not in matched_pred_idx]
    # 保持原始输入顺序 (便于审计与下游对齐).
    result.unmatched_truth.sort()
    result.unmatched_pred.sort()
    return result


def _opt_float(ev: dict, keys: tuple[str, ...]) -> float | None:
    for k in keys:
        if k in ev:
            v = ev[k]
            return float(v) if v is not None else None
    return None


# 敏感性分析辅助: 对同一 track 用多个容差重跑, 不替换主协议. -------------------

def match_notes_sensitivity(
    truth_events: list[dict],
    pred_events: list[dict],
    *,
    track_id: str = "",
    tolerances: tuple[float, ...] = (0.02, 0.03, 0.05, 0.10),
) -> dict[str, MatchResult]:
    """事后 onset 容差敏感性. 返回 {f"{tol_ms}ms": MatchResult}.

    仅用于 S6-D 的敏感性分析, 主结果必须取 50 ms 那一项.
    """
    return {f"{int(t * 1000)}ms": match_notes(
        truth_events, pred_events, track_id=track_id, onset_tolerance=t
    ) for t in tolerances}
