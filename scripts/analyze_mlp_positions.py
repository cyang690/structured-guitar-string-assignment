"""S4.8: MLP 等价把位 Δ 分解（对已冻结预测文件的纯重算，不产生新 test 预测）。

回答 STAGE4_PLAN §5 / §3.2 的遗留要求：MLP 与 GT 的分歧中，多少是"等价把位
实现"（同手型系统性平移，Δ 集中在相邻弦 ±4/±5 品的调弦间隔），多少是散乱
真错误。MLP 与 DP 用同一函数 (track_position_report) 同口径分类，输出
交叉表；重点剖析 S4.6 的 54 个双输反例与玩家 00/01。

输入:
  outputs/stage4/mlp_pred.json          (seed 0, 冻结; 缺 true_fret, 由 pitch 补)
  outputs/stage3/min_motion_pred.json   (DP, 已含 true_fret)
  outputs/stage3/lowest_fret_pred.json
  outputs/stage4/mlp_metrics.json       (54 双输反例名单, 3-seed mean 口径)
输出:
  outputs/stage4/mlp_position_analysis.csv
  outputs/stage4/mlp_position_summary.json
  outputs/stage4/counterexamples.md     (增补 Δ 列与总体分解段)

用法: python scripts/analyze_mlp_positions.py
"""
import csv
import json
import os
import sys
from collections import Counter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from evaluation.per_track import OPEN_PITCH  # noqa: E402
from evaluation.position_analysis import track_position_report  # noqa: E402

OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage4")
# 解释纪律: 吉他定弦下 pitch 固定时 pred_fret 由 pred_string 物理决定,
# 故"换相邻弦 => Δf 恰为 4/5 品"是恒真命题, 不能作为等价把位证据。
# 真正的等价实现证据是 track 内 Δ 的一致性 (dominant_shift) 与 contour_r。


def acc(preds: list[dict]) -> float:
    return sum(1 for p in preds if p["pred_string"] == p["true_string"]) / len(preds)


def mode_str(mode: tuple | None) -> str:
    return "" if mode is None else f"s{mode[0]:+d},f{mode[1]:+d}"


def main() -> None:
    with open(os.path.join(OUT_DIR, "mlp_pred.json"), encoding="utf-8") as f:
        mlp_all = json.load(f)
    with open(os.path.join(PROJECT_ROOT, "outputs", "stage3", "min_motion_pred.json"),
              encoding="utf-8") as f:
        dp_all = json.load(f)
    with open(os.path.join(PROJECT_ROOT, "outputs", "stage3", "lowest_fret_pred.json"),
              encoding="utf-8") as f:
        lf_all = json.load(f)
    with open(os.path.join(OUT_DIR, "mlp_metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    worse_both = set(metrics["counterexamples"]["worse_than_both_tracks"])

    rows = []
    full_r: dict[str, tuple] = {}
    pooled_modes_mlp: Counter = Counter()
    n_mis_total = 0
    n_within1_total = 0
    for tid in sorted(mlp_all):
        mp = [dict(p, true_fret=p["pitch"] - OPEN_PITCH[p["true_string"]])
              for p in mlp_all[tid]["predictions"]]
        dp = dp_all[tid]["predictions"]
        lf = lf_all[tid]["predictions"]
        rm, rd = track_position_report(mp), track_position_report(dp)
        a_m, a_d, a_l = acc(mp), acc(dp), acc(lf)
        full_r[tid] = (rm["contour_r"], rd["contour_r"])
        for p in mp:
            if p["pred_string"] != p["true_string"]:
                n_mis_total += 1
                ds = p["pred_string"] - p["true_string"]
                df = p["pred_fret"] - p["true_fret"]
                pooled_modes_mlp[(ds, df)] += 1
                n_within1_total += abs(ds) <= 1
        rows.append({
            "track_id": tid, "player": tid[:2],
            "mode": "solo" if "_solo" in tid else "comp",
            "n_events": len(mp),
            "acc_mlp_seed0": round(a_m, 4), "acc_dp": round(a_d, 4),
            "acc_lf": round(a_l, 4),
            "mlp_worse_than_both_3seed": int(tid in worse_both),
            "mlp_label": rm["label"], "dp_label": rd["label"],
            "mlp_top_mode": mode_str(rm["top_mode"]),
            "mlp_top_mode_share": round(rm["top_mode_share"], 4),
            "mlp_within1_share": round(rm["within1_share"], 4),
            "mlp_contour_r": "" if rm["contour_r"] is None else round(rm["contour_r"], 4),
            "dp_top_mode": mode_str(rd["top_mode"]),
            "dp_top_mode_share": round(rd["top_mode_share"], 4),
            "dp_contour_r": "" if rd["contour_r"] is None else round(rd["contour_r"], 4),
        })

    csv_path = os.path.join(OUT_DIR, "mlp_position_analysis.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    by = {r["track_id"]: r for r in rows}
    mlp_r = {t: v[0] for t, v in full_r.items()}
    dp_r = {t: v[1] for t, v in full_r.items()}

    def label_dist(tids, col="mlp_label") -> dict:
        return dict(Counter(by[t][col] for t in tids))

    def contour_stats(tids, full_rs: dict) -> dict:
        """全精度 contour r 汇总 (full_rs: {tid: r or None})。"""
        rs = [full_rs[t] for t in tids if full_rs[t] is not None]
        n = len(rs)
        if not n:
            return {}
        srt = sorted(rs)
        med = srt[n // 2] if n % 2 else (srt[n // 2 - 1] + srt[n // 2]) / 2
        return {"n": n, "median": round(med, 4),
                "mean": round(sum(rs) / n, 4),
                "frac_r_ge_0.8": round(sum(1 for x in rs if x >= 0.8) / n, 4),
                "frac_r_lt_0.3": round(sum(1 for x in rs if x < 0.3) / n, 4)}

    all_tids = [r["track_id"] for r in rows]
    # 交叉表 MLP label × DP label
    cross = Counter((r["mlp_label"], r["dp_label"]) for r in rows)
    # 54 双输反例
    ce_tids = sorted(worse_both, key=lambda t: by[t]["acc_mlp_seed0"])
    # 玩家 00/01
    focus = {p: [t for t in all_tids if by[t]["player"] == p] for p in ("00", "01")}
    top10 = pooled_modes_mlp.most_common(10)
    summary = {
        "scope": "360 tracks test, MLP seed-0 冻结预测; 分类函数与 DP 普查同一口径",
        "n_tracks": len(rows),
        "mlp_label_distribution_all360": label_dist(all_tids),
        "dp_label_distribution_all360": label_dist(all_tids, "dp_label"),
        "mlp_x_dp_label_crosstab": {f"{k[0]}__{k[1]}": v for k, v in sorted(cross.items())},
        "mlp_mismatch_events": {
            "n": n_mis_total,
            "within1_string_share": round(n_within1_total / n_mis_total, 4),
            "adjacent_delta_note": "Δf 由弦与定弦物理决定 (相邻弦恒为 4/5 品), "
                                   "不作等价实现证据; 该占比仅描述错误在弦轴上的局部性",
            "top10_modes": [{"delta_s": k[0], "delta_f": k[1], "count": v,
                             "share": round(v / n_mis_total, 4)} for k, v in top10],
        },
        "contour_r_all360": {
            "mlp": contour_stats(all_tids, mlp_r),
            "dp": contour_stats(all_tids, dp_r),
            "note": "pred 品位序列与 GT 的 Pearson r (全精度计算后保留 4 位); 高 r = 手型轮廓保持",
        },
        "worse_than_both_54": {
            "mlp_label_distribution": label_dist(ce_tids),
            "dp_label_distribution": label_dist(ce_tids, "dp_label"),
            "mlp_contour_r": contour_stats(ce_tids, mlp_r),
            "dp_contour_r": contour_stats(ce_tids, dp_r),
            "tracks": [{"track": t, "player": by[t]["player"], "mode": by[t]["mode"],
                        "mlp_acc_seed0": by[t]["acc_mlp_seed0"],
                        "dp_acc": by[t]["acc_dp"], "lf_acc": by[t]["acc_lf"],
                        "mlp_label": by[t]["mlp_label"],
                        "mlp_top_mode": by[t]["mlp_top_mode"],
                        "mlp_top_share": by[t]["mlp_top_mode_share"],
                        "mlp_contour_r": by[t]["mlp_contour_r"],
                        "dp_label": by[t]["dp_label"]} for t in ce_tids],
        },
        "players_00_01": {
            p: {"n_tracks": len(tids),
                "mlp_label_distribution": label_dist(tids),
                "dp_label_distribution": label_dist(tids, "dp_label"),
                "mlp_contour_r": contour_stats(tids, mlp_r),
                "dp_contour_r": contour_stats(tids, dp_r),
                "mean_acc_mlp": round(sum(by[t]["acc_mlp_seed0"] for t in tids) / len(tids), 4),
                "mean_acc_dp": round(sum(by[t]["acc_dp"] for t in tids) / len(tids), 4)}
            for p, tids in focus.items()
        },
    }
    summ_path = os.path.join(OUT_DIR, "mlp_position_summary.json")
    with open(summ_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ---- 控制台 ----
    print(f"写入 {csv_path}\n写入 {summ_path}\n")
    print("MLP 全 360 label:", summary["mlp_label_distribution_all360"])
    print("DP  全 360 label:", summary["dp_label_distribution_all360"])
    mm = summary["mlp_mismatch_events"]
    cr = summary["contour_r_all360"]
    print(f"\nMLP 分歧事件 {mm['n']}: |Δs|≤1 占 {mm['within1_string_share']:.1%} "
          "(错误在弦轴上高度局部; Δf 由定弦物理决定, 非等价证据)")
    print("top10 Δ 模式:")
    for m in mm["top10_modes"]:
        print(f"  (Δs={m['delta_s']:+d}, Δf={m['delta_f']:+d})  {m['count']:6d}  {m['share']:.2%}")
    print(f"\ncontour r 全 360: MLP {cr['mlp']}")
    print(f"contour r 全 360: DP  {cr['dp']}")
    c54 = summary["worse_than_both_54"]
    print("\n54 双输反例 MLP label:", c54["mlp_label_distribution"], "| r:", c54["mlp_contour_r"])
    print("54 双输反例 DP  label:", c54["dp_label_distribution"], "| r:", c54["dp_contour_r"])
    for p in ("00", "01"):
        s = summary["players_00_01"][p]
        print(f"\n玩家 {p} (mlp {s['mean_acc_mlp']:.3f} vs dp {s['mean_acc_dp']:.3f}):")
        print("  MLP:", s["mlp_label_distribution"], s["mlp_contour_r"])
        print("  DP :", s["dp_label_distribution"], s["dp_contour_r"])

    # ---- 增补 counterexamples.md ----
    md_path = os.path.join(OUT_DIR, "counterexamples.md")
    with open(md_path, encoding="utf-8") as f:
        old = f.read()
    head = old.split("## 最差 15 track")[0].rstrip()
    lines = [head, "", "## 最差 15 track (MLP acc - max(LF, DP))；Δ 列为 S4.8 等价把位分解 (seed 0)",
             "",
             "> mlp_acc 为 3-seed mean；Δ 列来自 seed-0 事件预测（同一冻结产物）。",
             "label: dominant_shift=主导 Δ 模式≥50% 分歧（等价平移特征），mixed 30-50%，"
             "scattered<30%（散乱/真错误倾向），exact=全对。", "",
             "| track | player | mode | MLP | LF | DP | MLP label | MLP top Δ | top占比 | r | DP label |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in metrics["counterexamples"]["worst_15"]:
        t = r["track"]
        b = by[t]
        lines.append(
            f"| {t} | {r['player']} | {r['mode']} | {r['mlp_acc']:.3f} | {r['lf_acc']:.3f} | "
            f"{r['dp_acc']:.3f} | {b['mlp_label']} | {b['mlp_top_mode']} | "
            f"{b['mlp_top_mode_share']:.2f} | {b['mlp_contour_r']} | {b['dp_label']} |")
    d54 = summary["worse_than_both_54"]["mlp_label_distribution"]
    d54dp = summary["worse_than_both_54"]["dp_label_distribution"]
    r54m, r54d = c54["mlp_contour_r"], c54["dp_contour_r"]
    lines += ["", "## S4.8 等价把位总体分解（MLP seed-0，全 360 track）", "",
              "**判读纪律**：吉他定弦下 pitch 固定时品位由弦物理决定，换相邻弦"
              "Δf 恒为 4/5 品是恒真命题，不构成等价实现证据；证据看 Δ 一致性"
              "（dominant_shift）与品位轮廓相关 contour_r。", "",
              f"- 全 360 track MLP 标签分布：{summary['mlp_label_distribution_all360']}",
              f"- 全 360 track DP 标签分布：{summary['dp_label_distribution_all360']}",
              f"- MLP 分歧事件 {mm['n']} 个：|Δs|≤1 占 {mm['within1_string_share']:.1%}"
              "（错误在弦轴上高度局部，无跨远弦乱配）",
              f"- contour r 全 360：MLP 中位 {cr['mlp']['median']}，"
              f"r≥0.8 占 {cr['mlp']['frac_r_ge_0.8']:.1%}；"
              f"DP 中位 {cr['dp']['median']}，r≥0.8 占 {cr['dp']['frac_r_ge_0.8']:.1%}",
              f"- 54 个双输反例：MLP {d54}，contour r {r54m['median']}（r≥0.8 "
              f"{r54m['frac_r_ge_0.8']:.0%}）；同批 DP {d54dp}，r {r54d['median']}",
              f"- 玩家 00（acc {summary['players_00_01']['00']['mean_acc_mlp']:.3f} vs "
              f"{summary['players_00_01']['00']['mean_acc_dp']:.3f}）：MLP "
              f"{summary['players_00_01']['00']['mlp_label_distribution']}，"
              f"r 中位 {summary['players_00_01']['00']['mlp_contour_r']['median']}；"
              f"DP {summary['players_00_01']['00']['dp_label_distribution']}，"
              f"r 中位 {summary['players_00_01']['00']['dp_contour_r']['median']}",
              f"- 玩家 01（acc {summary['players_00_01']['01']['mean_acc_mlp']:.3f} vs "
              f"{summary['players_00_01']['01']['mean_acc_dp']:.3f}）：MLP "
              f"{summary['players_00_01']['01']['mlp_label_distribution']}，"
              f"r 中位 {summary['players_00_01']['01']['mlp_contour_r']['median']}；"
              f"DP {summary['players_00_01']['01']['dp_label_distribution']}，"
              f"r 中位 {summary['players_00_01']['01']['dp_contour_r']['median']}",
              "", "明细：mlp_position_analysis.csv；机器可读汇总：mlp_position_summary.json。", ""]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n增补 {md_path}")


if __name__ == "__main__":
    main()
