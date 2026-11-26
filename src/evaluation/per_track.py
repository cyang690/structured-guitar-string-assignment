"""per-track 指标口径单一来源 (E1 对比表全部行共用)。

协议 (总计划 5.2, 与 STAGE3/STAGE4 一致):
  - 每个 track 先算指标 -> 组内算术平均 (避免长曲目支配)
  - 6 fold 的 val/test 各自并集 = 全部 360 track (每首恰一次)
  - 报告: 跨 fold mean±std + 池化 per-track 值 bootstrap 95% CI (seed=0)

使用者: scripts/run_rules_all_folds.py (规则), src/evaluation/evaluate_mlp.py (MLP)。
"""
from __future__ import annotations

import numpy as np

from evaluation.metrics import macro_f1, string_accuracy  # noqa: F401 (re-export)

OPEN_PITCH = [64, 59, 55, 50, 45, 40]
SPAN_THRESH = 4            # 跨度违规阈值 (所有方法统一, 保证可比)
LARGE_SHIFT_THRESH = 5.0   # 大换把阈值 (品)
BOOT_N = 10000
METRICS = ["string_accuracy", "macro_f1", "chord_exact_acc", "conflict_rate",
           "span_violation_rate", "mean_hand_shift", "large_shift_rate",
           "invalid_rate"]


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def track_metrics(preds: list[dict]) -> dict:
    """单个 track 的全部指标 (None 表示该 track 无定义, 聚合时跳过)。

    preds 事件须按 onset 排序, 每项含:
      chord_group, pred_string, pred_fret, true_string, pitch
    """
    groups: dict[int, list[dict]] = {}
    for p in preds:
        groups.setdefault(p["chord_group"], []).append(p)
    C = np.zeros((6, 6), dtype=np.int64)
    medians: list[float] = []
    n_chord = n_exact = n_conflict = n_span = n_invalid = 0
    for cg in sorted(groups):
        evs = groups[cg]
        medians.append(_median([e["pred_fret"] for e in evs]))
        if len(evs) >= 2:
            strings = [e["pred_string"] for e in evs]
            frets = [e["pred_fret"] for e in evs]
            n_chord += 1
            n_conflict += len(strings) != len(set(strings))
            n_span += (max(frets) - min(frets)) > SPAN_THRESH
            n_exact += all(e["pred_string"] == e["true_string"] for e in evs)
        for e in evs:
            C[e["true_string"], e["pred_string"]] += 1
            n_invalid += not (0 <= e["pred_string"] <= 5 and 0 <= e["pred_fret"] <= 24
                              and e["pred_fret"] == e["pitch"] - OPEN_PITCH[e["pred_string"]])
    shifts = [abs(b - a) for a, b in zip(medians, medians[1:])]
    return {
        "string_accuracy": string_accuracy(C),
        "macro_f1": macro_f1(C),
        "chord_exact_acc": n_exact / n_chord if n_chord else None,
        "conflict_rate": n_conflict / n_chord if n_chord else None,
        "span_violation_rate": n_span / n_chord if n_chord else None,
        "mean_hand_shift": float(np.mean(shifts)) if shifts else None,
        "large_shift_rate": float(np.mean([s > LARGE_SHIFT_THRESH for s in shifts])) if shifts else None,
        "invalid_rate": n_invalid / len(preds) if preds else None,
    }


def aggregate(per_track: list[dict], metrics: list[str] | None = None) -> dict:
    """per-track 指标列表 -> mean + bootstrap 95% CI (seed=0)。

    注意: rng 按指标顺序消费, 调用方必须以相同 METRICS 顺序传入,
    否则 CI 与历史结果不可比。
    """
    metrics = metrics or METRICS
    out = {}
    rng = np.random.default_rng(0)
    for m in metrics:
        v = np.array([d[m] for d in per_track if d[m] is not None], dtype=float)
        entry = {"mean": float(np.mean(v)) if v.size else None,
                 "n_defined": int(v.size)}
        if v.size:
            idx = rng.integers(0, v.size, size=(BOOT_N, v.size))
            boots = v[idx].mean(axis=1)
            entry["ci95"] = [float(np.percentile(boots, 2.5)),
                             float(np.percentile(boots, 97.5))]
        out[m] = entry
    return out


def fold_mean(per_track: list[dict]) -> dict:
    """单 fold 内 per-track 指标均值 (无定义的指标跳过, 全 None 则 None)。"""
    out = {}
    for m in METRICS:
        vals = [d[m] for d in per_track if d[m] is not None]
        out[m] = float(np.mean(vals)) if vals else None
    return out
