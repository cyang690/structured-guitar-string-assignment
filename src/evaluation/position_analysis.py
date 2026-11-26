"""把位关系分解诊断（STAGE4_PLAN §5，源于 Rock solo 反例的用户实测发现）。

用户实测 + 数据证实：规则模型（min-motion DP）与 GT 的分歧常是"同一手型
在另一把位的系统性平移"（等价把位实现，如 Δ=(弦+1, 品+4~5) 恰好对应调弦
间隔），而非随机错误。string accuracy 无法区分二者，本模块对每个 track 计算：

  - Δ(string, fret) 联合分布（仅统计 pred != true 的事件）
  - 指法轮廓相关 r(GT_fret, pred_fret)（Pearson，全体事件）
  - 主导 Δ 模式占比 top_share 与 |Δs|<=1 占比

自动分类标签：
  exact           全部事件与 GT 一致
  dominant_shift  主导 Δ 模式覆盖 >=50% 分歧事件（等价平移的必要条件）
  mixed           主导模式覆盖 30-50%
  scattered       主导模式覆盖 <30%（散乱，倾向真错误）

判读纪律（S4.8 规则 R1/R2，Stage 4 实测 + 17 项审计，Stage 5 必须沿用）：
  1. Δf=±4/±5 品是吉他定弦的物理恒等式（fret=pitch−open[string]），换相邻弦
     必然如此，对任何弦预测器恒真 —— **不得**用 Δ 频次证明"等价把位实现"。
  2. dominant_shift 只是必要条件不是充分条件：学习模型（MLP）的全局边际偏好
     p(string|pitch) 会让整曲 Δ 重复从而触发该标签，但手型轮廓并不保持。
  3. 等价实现结论必须 **label 与 contour_r 联读**：r≥0.8 强等价（手型保持）、
     r<0.3 弦域偏移（非等价）；阈值为描述性，报告给全分布。
     S4.8 实测：MLP 全 360 track r 中位 0.3225（281 dominant 但仅 2.2% r≥0.8）；
     DP r 中位 0.4118。详见 .plan/STAGE4_PLAN.md §10 S4.8。
"""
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
