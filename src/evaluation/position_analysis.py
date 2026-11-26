"""Position analysis."""
from __future__ import annotations

from collections import Counter
import math


def pearson_r(xs: list[float], ys: list[float]) -> float | None:
    """Pearson 相关系数；零方差（无法定义）时返回 None。"""
    n = len(xs)
    if n != len(ys) or n == 0:
        raise ValueError("length mismatch or empty")
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    if vx == 0 or vy == 0:
        return None
    return cov / math.sqrt(vx * vy)


def track_position_report(preds: list[dict]) -> dict:
    """对一个 track 的预测列表做把位关系分解。

    preds 需含 pred_string / pred_fret / true_string / true_fret。
    """
    n = len(preds)
    mismatch = [p for p in preds if p["pred_string"] != p["true_string"]]
    n_mis = len(mismatch)

    joint = Counter((p["pred_string"] - p["true_string"],
                     p["pred_fret"] - p["true_fret"]) for p in mismatch)
    if n_mis:
        (top_mode, top_cnt), = joint.most_common(1)
        top_share = top_cnt / n_mis
        within1 = sum(1 for p in mismatch
                      if abs(p["pred_string"] - p["true_string"]) <= 1) / n_mis
    else:
        top_mode, top_share, within1 = None, 0.0, 0.0

    r = pearson_r([float(p["true_fret"]) for p in preds],
                  [float(p["pred_fret"]) for p in preds])

    if n_mis == 0:
        label = "exact"
    elif top_share >= 0.5:
        label = "dominant_shift"
    elif top_share >= 0.3:
        label = "mixed"
    else:
        label = "scattered"

    return {
        "n_events": n,
        "n_mismatch": n_mis,
        "mismatch_share": n_mis / n if n else 0.0,
        "top_mode": top_mode,                # (Δstring, Δfret) 或 None
        "top_mode_share": top_share,
        "within1_share": within1,            # |Δs|<=1 的分歧事件占比
        "contour_r": r,                      # GT 品位序列 vs 预测品位序列
        "label": label,
    }
