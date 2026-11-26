"""把位关系分解全量普查: 全部 360 首逐 track 生成 Δ 分解报告 (CSV)。

重点回答: 69 个 DP 劣于 lowest-fret 的反例中, 多少是"等价把位实现"(系统性
平移), 多少是"真随机错误"(散乱)。

用法: python scripts/analyze_dp_counterexamples.py
输出: outputs/stage3/dp_counterexample_analysis.csv
"""
import csv
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src", "evaluation"))

from position_analysis import track_position_report  # noqa: E402

OUT = os.path.join(PROJECT_ROOT, "outputs", "stage3", "dp_counterexample_analysis.csv")


def main():
    with open(os.path.join(PROJECT_ROOT, "outputs", "stage3",
                           "lowest_fret_pred.json"), encoding="utf-8") as f:
        all_lf = json.load(f)
    with open(os.path.join(PROJECT_ROOT, "outputs", "stage3",
                           "min_motion_pred.json"), encoding="utf-8") as f:
        all_dp = json.load(f)

    rows = []
    for tid in sorted(all_dp):
        lf, dp = all_lf[tid]["predictions"], all_dp[tid]["predictions"]
        acc_lf = sum(1 for p in lf if p["pred_string"] == p["true_string"]) / len(lf)
        acc_dp = sum(1 for p in dp if p["pred_string"] == p["true_string"]) / len(dp)
        rep = track_position_report(dp)
        rows.append({
            "track_id": tid,
            "player": tid[:2],
            "mode": "solo" if "_solo" in tid else "comp",
            "n_events": len(lf),
            "acc_lf": round(acc_lf, 4),
            "acc_dp": round(acc_dp, 4),
            "is_dp_counterexample": int(acc_dp < acc_lf),
            "dp_n_mismatch": rep["n_mismatch"],
            "dp_mismatch_share": round(rep["mismatch_share"], 4),
            "dp_top_mode": "" if rep["top_mode"] is None else f"s{rep['top_mode'][0]:+d},f{rep['top_mode'][1]:+d}",
            "dp_top_mode_share": round(rep["top_mode_share"], 4),
            "dp_within1_share": round(rep["within1_share"], 4),
            "dp_contour_r": "" if rep["contour_r"] is None else round(rep["contour_r"], 4),
            "dp_label": rep["label"],
        })

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- 汇总 ----
    ce = [r for r in rows if r["is_dp_counterexample"]]
    from collections import Counter
    labels = Counter(r["dp_label"] for r in ce)
    print(f"写入 {OUT}")
    print(f"\n=== DP 反例 (acc_dp < acc_lf) 共 {len(ce)} 首, 分解标签分布 ===")
    for lab, n in labels.most_common():
        print(f"  {lab:15s} {n:3d}  ({n / len(ce):.1%})")
    import statistics as st
    ts = [r["dp_top_mode_share"] for r in ce]
    rs = [r["dp_contour_r"] for r in ce if r["dp_contour_r"] != ""]
    print(f"  主导模式占比: 中位 {st.median(ts):.1%}, 均值 {st.mean(ts):.1%}")
    print(f"  轮廓相关 r : 中位 {st.median(rs):.3f}, 均值 {st.mean(rs):.3f}")
    dom = [r for r in ce if r["dp_label"] in ("dominant_shift", "exact")]
    print(f"\n结论: {len(dom)}/{len(ce)} ({len(dom)/len(ce):.1%}) 的反例呈主导平移模式(等价把位实现特征)")
    worst = sorted((r for r in ce if r["dp_label"] == "scattered"),
                   key=lambda r: r["dp_contour_r"] if r["dp_contour_r"] != "" else 0)[:8]
    print("最散乱(真错误倾向)的 8 首:")
    for r in worst:
        print(f"  {r['track_id']:32s} gap={r['acc_dp']-r['acc_lf']:+.1%}  "
              f"top_share={r['dp_top_mode_share']:.0%}  r={r['dp_contour_r']}")


if __name__ == "__main__":
    main()
