"""S3.7: 规则基线统一评测 (STAGE3_PLAN §4, 复用总计划 5.1 Oracle 指标集)。

指标 (全部在 val 上计算, 全程不触 test):
  - string_accuracy          事件级弦准确率 (主指标)
  - macro_f1                 六弦宏平均 F1
  - chord_exact_acc          size>=2 的和弦组内所有音弦全对的比例
  - conflict_rate            size>=2 组内同弦冲突的比例 (DP 必须 =0)
  - span_violation_rate      预测组跨度 > span_thresh 的比例 (size>=2)
  - mean_hand_shift          相邻 group 手位(预测品位中位数)平均移动
  - large_shift_rate         手位移动 > large_shift_thresh 的比例
  - invalid_rate             预测非法 (弦超界或 fret != pitch-open[s]) 比例

用法:
  python src/evaluation/evaluate_rules.py   # 读取两个预测文件, 写
                                            # outputs/stage3/validation_metrics.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from evaluation.metrics import confusion_strings, string_accuracy, macro_f1  # noqa: E402

OPEN_PITCH = [64, 59, 55, 50, 45, 40]
SPAN_THRESH = 4        # 跨度违规阈值 (两规则统一, 保证可比)
LARGE_SHIFT_THRESH = 5.0  # 大换把阈值 (品)


def _groups(preds: list[dict]) -> dict[int, list[dict]]:
    g: dict[int, list[dict]] = {}
    for p in preds:  # preds 按 event_idx 排序 => group 内 onset 有序
        g.setdefault(p["chord_group"], []).append(p)
    return g


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def evaluate_predictions(
    preds_by_track: dict[str, list[dict]],
    track_ids: list[str],
    span_thresh: int = SPAN_THRESH,
    large_shift_thresh: float = LARGE_SHIFT_THRESH,
) -> dict:
    """对给定 track 子集计算全部指标。"""
    C = np.zeros((6, 6), dtype=np.int64)
    n_events = n_invalid = 0
    n_chord = n_exact = n_conflict = n_span_viol = 0
    shifts: list[float] = []

    for tid in track_ids:
        preds = preds_by_track[tid]
        groups = _groups(preds)
        medians = []
        for cg in sorted(groups):
            evs = groups[cg]
            medians.append(_median([e["pred_fret"] for e in evs]))
            if len(evs) >= 2:
                strings = [e["pred_string"] for e in evs]
                n_chord += 1
                n_conflict += len(strings) != len(set(strings))
                frets = [e["pred_fret"] for e in evs]
                n_span_viol += (max(frets) - min(frets)) > span_thresh
                n_exact += all(e["pred_string"] == e["true_string"] for e in evs)
            for e in evs:
                C[e["true_string"], e["pred_string"]] += 1
                s, fr = e["pred_string"], e["pred_fret"]
                n_invalid += not (0 <= s <= 5 and 0 <= fr <= 24
                                  and fr == e["pitch"] - OPEN_PITCH[s])
        shifts.extend(abs(b - a) for a, b in zip(medians, medians[1:]))
        n_events += len(preds)

    return {
        "string_accuracy": string_accuracy(C),
        "macro_f1": macro_f1(C),
        "chord_exact_acc": n_exact / n_chord if n_chord else None,
        "conflict_rate": n_conflict / n_chord if n_chord else None,
        "span_violation_rate": n_span_viol / n_chord if n_chord else None,
        "mean_hand_shift": float(np.mean(shifts)) if shifts else None,
        "large_shift_rate": float(np.mean([s > large_shift_thresh for s in shifts]))
        if shifts else None,
        "invalid_rate": n_invalid / n_events if n_events else None,
        "n_events": n_events,
        "n_chord_groups": n_chord,
        "confusion_matrix": C.tolist(),
    }


def main():
    from baselines.data_io import load_player_split, OUTPUT_STAGE3

    split = load_player_split(0)
    val_tids = sorted(split["val"])

    out = {
        "scope": f"fold 0 val (player {split['val_player']}), "
                 f"{len(val_tids)} tracks",
        "span_thresh": SPAN_THRESH,
        "large_shift_thresh": LARGE_SHIFT_THRESH,
        "definitions": {
            "chord_exact_acc": "size>=2 和弦组内所有音预测弦全对的比例",
            "conflict_rate": "size>=2 组内同弦冲突比例",
            "mean_hand_shift": "相邻组预测品位中位数的平均移动",
        },
        "dp_weights": json.load(open(
            os.path.join(OUTPUT_STAGE3, "dp_weights.json"), encoding="utf-8"
        ))["best_weights"],
    }

    for name, fname in [("lowest_fret", "lowest_fret_pred.json"),
                        ("min_motion", "min_motion_pred.json")]:
        with open(os.path.join(OUTPUT_STAGE3, fname), encoding="utf-8") as f:
            data = json.load(f)
        out[name] = evaluate_predictions(
            {tid: data[tid]["predictions"] for tid in data}, val_tids)

    # 判据: DP 可演奏性全面优于 lowest-fret
    dp, lf = out["min_motion"], out["lowest_fret"]
    out["playability_comparison"] = {
        "conflict_dp0_lf_positive":
            dp["conflict_rate"] == 0.0 and lf["conflict_rate"] > 0,
        "span_violation_dp<=lf": dp["span_violation_rate"] <= lf["span_violation_rate"],
        "invalid_both_zero": dp["invalid_rate"] == 0 and lf["invalid_rate"] == 0,
        "acc_dp_gt_lf": dp["string_accuracy"] > lf["string_accuracy"],
    }

    path = os.path.join(OUTPUT_STAGE3, "validation_metrics.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"写入 {path}\n")
    for rule in ("lowest_fret", "min_motion"):
        m = out[rule]
        print(f"[{rule}]")
        for k in ("string_accuracy", "macro_f1", "chord_exact_acc",
                  "conflict_rate", "span_violation_rate", "mean_hand_shift",
                  "large_shift_rate", "invalid_rate"):
            print(f"  {k:22s} {m[k]}")
    print("判据:", json.dumps(out["playability_comparison"], ensure_ascii=False))


if __name__ == "__main__":
    main()
