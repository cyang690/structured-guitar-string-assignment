"""Stage 6 端到端 Audio -> Tab 指标与五类互斥错误分解.

协议 (STAGE6_PLAN.md §5.2--§5.4, C10):

上游 Audio -> MIDI (§5.1, 按 track 计算后等权平均):
  - note onset precision / recall / F1 (pitch 相同 + onset ±50 ms);
  - onset absolute error 的 median 与 P90;
  - 每 track truth/predicted/matched note 数;
  - 漏音率与额外音率.

匹配音符上的下游能力 (§5.2, 只在匹配对上计算):
  - track-balanced string accuracy;
  - supported-class track macro-F1;
  - invalid string/fret rate.
  该表衡量 "上游找到正确音符后下游能否选对弦", 不得称为完整端到端性能.

完整端到端 Audio -> Tab (§5.3):
  - note+string precision / recall / F1 (pitch+onset+string 全对才算 TP);
  - pitch 与 string 唯一决定 fret; 若 pred_fret != pitch - OPEN_PITCH[pred_string]
    触发实现审计 (fret_inconsistency), 不静默修复, 不计入 invalid_rate 以外指标.

五类互斥错误分解 (§5.4, 占 truth/prediction 各自比例, 总数守恒):
  1. 上游漏音 (truth 侧): unmatched truth, 且无任何 pred 在 onset 容差内;
  2. 上游额外音 (pred 侧): unmatched pred, 且无任何 truth 在 onset 容差内;
  3. pitch/onset 不满足 (两侧分别报告): unmatched 事件在 onset 容差内有另一侧
     事件, 但 pitch 不同或 onset 超容差, 即 "检测到但音高/时间错";
  4. 下游弦位错误: pitch/onset 已匹配但 string 错误;
  5. 完整正确: pitch、onset、string 均正确.

守恒性 (C10):
  truth 侧: cat1 + cat3_truth + cat4 + cat5 == truth_count
  pred  侧: cat2 + cat3_pred  + cat4 + cat5 == pred_count
  TP/FP/FN 可由原始匹配重算:
    note TP = matched = cat4 + cat5;  note FN = truth - matched;  note FP = pred - matched
    note+string TP = cat5; FN = truth - cat5; FP = pred - cat5.

不使用 test truth 调 threshold; 不删除空预测 track; 空输入指标记为 None (未定义).
"""
from __future__ import annotations

import numpy as np

from evaluation.metrics import (
    confusion_strings,
    macro_f1_supported,
    string_accuracy,
)
from evaluation.note_matching import MatchResult
from evaluation.per_track import OPEN_PITCH


# ---------------------------------------------------------------------------
# 上游 note onset 指标
# ---------------------------------------------------------------------------

def note_metrics(result: MatchResult) -> dict:
    """单 track 上游 Audio -> MIDI note onset 指标.

    只消费 :class:`MatchResult` 的计数与匹配对的 onset_error, 不涉及 string.
    空输入安全: precision/recall 记为 None (未定义), F1 同样 None.
    """
    tp = result.n_matched
    n_truth = result.truth_count
    n_pred = result.pred_count
    onset_errs = np.array([p.onset_error for p in result.matched], dtype=float)

    precision = (tp / n_pred) if n_pred else None
    recall = (tp / n_truth) if n_truth else None
    f1 = None
    if precision is not None and recall is not None:
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "track_id": result.track_id,
        "onset_tolerance_sec": result.onset_tolerance,
        "truth_count": n_truth,
        "pred_count": n_pred,
        "matched_count": tp,
        "note_precision": precision,
        "note_recall": recall,
        "note_f1": f1,
        "onset_error_median_sec": float(np.median(onset_errs)) if onset_errs.size else None,
        "onset_error_p90_sec": float(np.percentile(onset_errs, 90)) if onset_errs.size else None,
        "miss_rate": ((n_truth - tp) / n_truth) if n_truth else None,    # 漏音率 = FN/truth
        "extra_rate": ((n_pred - tp) / n_pred) if n_pred else None,      # 额外音率 = FP/pred
        "is_empty_truth": result.is_empty_truth,
        "is_empty_pred": result.is_empty_pred,
    }


# ---------------------------------------------------------------------------
# 匹配音符上的下游 string 指标
# ---------------------------------------------------------------------------

def annotate_matched_with_strings(
    result: MatchResult,
    truth_events: list[dict],
    pred_events: list[dict],
) -> list[dict]:
    """把每个匹配对与 truth 的 true_string 和 pred 的 pred_string/pred_fret 拼接.

    pred_events[pred_index] 必须由下游模型标注 ``pred_string`` 与 ``pred_fret``
    (S6-E 产出). truth_events[truth_index] 含 ``string`` (Stage 2 真值).

    返回 list[dict], 每项含:
      truth_index, pred_index, pitch, true_string, pred_string, pred_fret,
      onset_error, truth_event_id, pred_event_id.

    本函数不校验合法性, 只做数据搬运; 校验在 :func:`matched_string_metrics`.
    """
    out = []
    for p in result.matched:
        t_ev = truth_events[p.truth_index]
        pr_ev = pred_events[p.pred_index]
        out.append({
            "truth_index": p.truth_index,
            "pred_index": p.pred_index,
            "pitch": p.pitch,
            "true_string": int(t_ev["string"]),
            "pred_string": int(pr_ev["pred_string"]),
            "pred_fret": int(pr_ev["pred_fret"]),
            "onset_error": p.onset_error,
            "truth_event_id": p.truth_event_id,
            "pred_event_id": p.pred_event_id,
            "truth_onset": p.truth_onset,
            "pred_onset": p.pred_onset,
        })
    return out


def matched_string_metrics(annotated_pairs: list[dict]) -> dict:
    """匹配对上的下游 string 指标 (§5.2).

    空匹配 (上游无匹配) 时所有指标记为 None (未定义), 不删除该 track.
    fret 一致性审计: 若 pred_fret != pitch - OPEN_PITCH[pred_string] 计入
    ``fret_inconsistency`` (实现审计项, 不静默修复).
    """
    if not annotated_pairs:
        return {
            "matched_count": 0,
            "string_accuracy": None,
            "supported_class_track_macro_f1": None,
            "invalid_rate": None,
            "fret_inconsistency": 0,
        }
    n = len(annotated_pairs)
    n_invalid = 0
    n_fret_inconsistency = 0
    n_correct = 0
    # 越界 pred_string 不进入 6x6 混淆矩阵，但对其真值类计 FN，
    # 保证 macro-F1 与 accuracy 都覆盖所有匹配对。
    C = np.zeros((6, 6), dtype=np.int64)
    invalid_by_true = np.zeros(6, dtype=np.int64)
    for p in annotated_pairs:
        s, f, pitch = p["pred_string"], p["pred_fret"], p["pitch"]
        ts = p["true_string"]
        valid_string = 0 <= s <= 5
        valid_fret = 0 <= f <= 24
        fret_consistent = valid_string and (f == pitch - OPEN_PITCH[s])
        if not (valid_string and valid_fret and fret_consistent):
            n_invalid += 1
            if valid_string and valid_fret and not fret_consistent:
                # string/fret 都在范围但与 pitch 推导矛盾 -> 实现审计项.
                n_fret_inconsistency += 1
        if s == ts:
            n_correct += 1
        if valid_string:
            C[ts, s] += 1
        else:
            invalid_by_true[ts] += 1

    # 非法 string 对其真值类贡献 FN；不可从混淆矩阵中删去。
    supported_f1 = []
    for s in range(6):
        tp = int(C[s, s])
        support = int(C[s, :].sum() + invalid_by_true[s])
        if support:
            fp = int(C[:, s].sum() - tp)
            fn = support - tp
            supported_f1.append(2 * tp / (2 * tp + fp + fn))

    return {
        "matched_count": n,
        "string_accuracy": (n_correct / n),     # 越界/非法视为错
        "supported_class_track_macro_f1": float(np.mean(supported_f1)),
        "invalid_rate": n_invalid / n,
        "fret_inconsistency": n_fret_inconsistency,
    }


# ---------------------------------------------------------------------------
# 完整端到端 note+string 指标与五类错误分解
# ---------------------------------------------------------------------------

def _has_nearby_event(
    target_onset: float,
    events: list[dict],
    onset_tolerance: float,
) -> bool:
    """是否存在任意事件 (不限 pitch) 落在 target_onset 的 ±onset_tolerance 内.

    用于区分 "完全漏检" (Cat 1/2) 与 "检测到但 pitch/onset 不满足" (Cat 3).
    事件已按 onset 排序时可用二分, 这里事件量小, 线性扫描足够且不依赖排序.
    """
    for ev in events:
        if abs(_ev_onset(ev) - target_onset) <= onset_tolerance:
            return True
    return False


def _ev_onset(ev: dict) -> float:
    if "onset_sec" in ev:
        return float(ev["onset_sec"])
    return float(ev["onset"])


def end_to_end_metrics(
    result: MatchResult,
    truth_events: list[dict],
    pred_events: list[dict],
    annotated_pairs: list[dict] | None = None,
) -> dict:
    """单 track 完整端到端指标 + 五类互斥错误分解 (§5.3, §5.4, C10).

    ``annotated_pairs`` 为 :func:`annotate_matched_with_strings` 的输出; 若为
    None, cat4/cat5 留空且 note+string 指标记为 None (仅 note 级别可用).
    """
    n_truth = result.truth_count
    n_pred = result.pred_count
    n_matched = result.n_matched

    # --- note 级别 (不需要 string) ---
    note_tp = n_matched
    note_fn = n_truth - n_matched
    note_fp = n_pred - n_matched
    note_precision = (note_tp / n_pred) if n_pred else None
    note_recall = (note_tp / n_truth) if n_truth else None
    note_f1 = None
    if note_precision is not None and note_recall is not None:
        denom = note_precision + note_recall
        note_f1 = (2 * note_precision * note_recall / denom) if denom else 0.0

    # --- note+string 级别 (需要 annotated_pairs) ---
    if annotated_pairs is not None and annotated_pairs:
        ns_tp = sum(1 for p in annotated_pairs
                    if p["pred_string"] == p["true_string"])
        # FN = truth 中未被 "完整正确" 覆盖的部分; FP = pred 中同理.
        ns_fn = n_truth - ns_tp
        ns_fp = n_pred - ns_tp
        ns_precision = (ns_tp / n_pred) if n_pred else None
        ns_recall = (ns_tp / n_truth) if n_truth else None
        ns_f1 = None
        if ns_precision is not None and ns_recall is not None:
            denom = ns_precision + ns_recall
            ns_f1 = (2 * ns_precision * ns_recall / denom) if denom else 0.0
        cat4 = n_matched - ns_tp   # 匹配但 string 错
        cat5 = ns_tp               # 完整正确
    else:
        ns_tp = ns_fn = ns_fp = ns_precision = ns_recall = ns_f1 = None
        cat4 = cat5 = 0

    # --- 五类错误分解 ---
    # Cat 1 (truth 侧): unmatched truth 且无任何 pred 在 onset 容差内.
    # Cat 3_truth: unmatched truth 但容差内有 pred (检测到但 pitch/onset 不满足).
    cat1_truth = 0
    cat3_truth = 0
    for ti in result.unmatched_truth:
        t_onset = _ev_onset(truth_events[ti])
        if _has_nearby_event(t_onset, pred_events, result.onset_tolerance):
            cat3_truth += 1
        else:
            cat1_truth += 1
    # Cat 2 (pred 侧): unmatched pred 且无任何 truth 在容差内.
    # Cat 3_pred: unmatched pred 但容差内有 truth.
    cat2_pred = 0
    cat3_pred = 0
    for pi in result.unmatched_pred:
        p_onset = _ev_onset(pred_events[pi])
        if _has_nearby_event(p_onset, truth_events, result.onset_tolerance):
            cat3_pred += 1
        else:
            cat2_pred += 1

    breakdown = {
        "cat1_upstream_missed_truth": cat1_truth,
        "cat2_upstream_extra_pred": cat2_pred,
        "cat3_pitch_onset_unsat_truth": cat3_truth,
        "cat3_pitch_onset_unsat_pred": cat3_pred,
        "cat4_downstream_string_wrong": cat4,
        "cat5_fully_correct": cat5,
    }

    # --- 守恒性自检 (C10): 不通过时写入 audit_failure, 不抛异常以保留产物. ---
    # 当 annotated_pairs=None (S6-D, string 未接入): cat4/cat5=0, 匹配对尚未按
    # string 分类; 此时用 note 级守恒 (cat1+cat3_truth + n_matched == truth_count),
    # level 标记为 note_only 以示 cat4/cat5 待 S6-E 补全.
    # 当 annotated_pairs 提供 (S6-E+): 用 5 类守恒 (cat1+cat3_truth+cat4+cat5 == truth_count).
    if annotated_pairs is not None and annotated_pairs:
        conservation = {
            "truth_side": (cat1_truth + cat3_truth + cat4 + cat5 == n_truth),
            "pred_side": (cat2_pred + cat3_pred + cat4 + cat5 == n_pred),
            "note_tp_fp_fn_reconstructable": (
                note_tp == (cat4 + cat5) and note_fn == (cat1_truth + cat3_truth)
                and note_fp == (cat2_pred + cat3_pred)
            ),
            "level": "full_5_category",
        }
    else:
        conservation = {
            "truth_side": (cat1_truth + cat3_truth + n_matched == n_truth),
            "pred_side": (cat2_pred + cat3_pred + n_matched == n_pred),
            "note_tp_fp_fn_reconstructable": (
                note_tp == n_matched and note_fn == (cat1_truth + cat3_truth)
                and note_fp == (cat2_pred + cat3_pred)
            ),
            "level": "note_only_cat4_cat5_pending",
        }

    return {
        "track_id": result.track_id,
        "onset_tolerance_sec": result.onset_tolerance,
        "truth_count": n_truth,
        "pred_count": n_pred,
        "matched_count": n_matched,
        "note_precision": note_precision,
        "note_recall": note_recall,
        "note_f1": note_f1,
        "note_string_precision": ns_precision,
        "note_string_recall": ns_recall,
        "note_string_f1": ns_f1,
        "note_string_tp": ns_tp,
        "note_tp": note_tp,
        "note_fn": note_fn,
        "note_fp": note_fp,
        "error_breakdown": breakdown,
        "conservation_audit": conservation,
    }


# ---------------------------------------------------------------------------
# 跨 track 聚合 (track 等权, 供 S6-D/S6-F 使用)
# ---------------------------------------------------------------------------

def aggregate_tracks(per_track_metrics: list[dict]) -> dict:
    """track 等权聚合上游/端到端指标, 跳过 None (未定义).

    不在此处做 cluster bootstrap (留给 S6-F 的 paired_cluster_bootstrap).
    """
    def _mean(key):
        vals = [r[key] for r in per_track_metrics if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    return {
        "n_tracks": len(per_track_metrics),
        "note_precision_mean": _mean("note_precision"),
        "note_recall_mean": _mean("note_recall"),
        "note_f1_mean": _mean("note_f1"),
        "note_string_precision_mean": _mean("note_string_precision"),
        "note_string_recall_mean": _mean("note_string_recall"),
        "note_string_f1_mean": _mean("note_string_f1"),
    }
