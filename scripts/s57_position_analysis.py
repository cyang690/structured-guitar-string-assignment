"""S5.7 (2/3): 失败性质分解 —— label × contour_r 联合分类 (R1/R2)。

沿用 S4.8 判读纪律 (src/evaluation/position_analysis.py):
  - Δf=±4/±5 品是定弦物理恒等式, 不作等价把位证据;
  - dominant_shift 标签只是必要条件;
  - 结论必须 label 与 contour_r 联读:
      exact            无分歧
      R1 等价实现       dominant_shift 且 r>=0.8 (手型轮廓保持)
      中间/混合         dominant/mixed 且 0.3<=r<0.8
      R2 弦域偏移       r<0.3 (含因边际偏好产生的假 dominant)
      scattered        主导 Δ 占比 <30% 且 r>=0.3 (散乱真错误倾向)

对象: Transformer / Trans+DP hard (主), DP / MLP (参照, 同口径重算)。
专项:
  - hard 在 acc 上输 DP 的 103 首: 双方的 label×r, 判断 hard 输在哪类 track;
  - hard vs trans 的 acc 胜负组;
  - per-player × comp/solo。
纯重算 seed0 冻结预测, 不产生新预测。

输出:
  outputs/stage5/s57_position_analysis.csv
  outputs/stage5/s57_position_summary.json
用法: python scripts/s57_position_analysis.py
"""
import csv
import json
import os
import sys
from collections import Counter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from evaluation.per_track import OPEN_PITCH, track_metrics  # noqa: E402
from evaluation.position_analysis import track_position_report  # noqa: E402

S3 = os.path.join(PROJECT_ROOT, "outputs", "stage3")
S4 = os.path.join(PROJECT_ROOT, "outputs", "stage4")
S5 = os.path.join(PROJECT_ROOT, "outputs", "stage5")

METHOD_FILES = {
    "min_motion_dp": os.path.join(S3, "min_motion_pred.json"),
    "mlp": os.path.join(S4, "mlp_pred.json"),
    "transformer": os.path.join(S5, "trans_pred.json"),
    "transdp_hard": os.path.join(S5, "transdp_pred.json"),
}


def load_preds(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {tid: d["predictions"] for tid, d in data.items()}


def with_true_fret(preds):
    return [dict(p, true_fret=p["pitch"] - OPEN_PITCH[p["true_string"]])
            for p in preds]


def r_bin(r):
    if r is None:
        return "undefined"
    if r >= 0.8:
        return "r>=0.8"
    if r < 0.3:
        return "r<0.3"
    return "0.3<=r<0.8"


def r1r2_label(label, r):
    """S4.8 纪律下的互斥五类裁决。"""
    if label == "exact":
        return "exact"
    if r is None:
        return "undefined"
    if label == "dominant_shift" and r >= 0.8:
        return "R1_equivalent"
    if r < 0.3:
        return "R2_register_bias"
    if label == "scattered":
        return "scattered"
    return "intermediate"


def contour_stats(rs):
    vals = [x for x in rs if x is not None]
    if not vals:
        return {}
    srt = sorted(vals)
    med = srt[len(srt) // 2] if len(srt) % 2 else \
        (srt[len(srt) // 2 - 1] + srt[len(srt) // 2]) / 2
    return {"n": len(vals), "median": round(med, 4),
            "mean": round(sum(vals) / len(vals), 4),
            "frac_ge_0.8": round(sum(x >= 0.8 for x in vals) / len(vals), 4),
            "frac_lt_0.3": round(sum(x < 0.3 for x in vals) / len(vals), 4)}


def main():
    preds = {k: load_preds(p) for k, p in METHOD_FILES.items()}
    tids = sorted(next(iter(preds.values())))

    reports = {k: {} for k in METHOD_FILES}
    accs = {k: {} for k in METHOD_FILES}
    tm = {k: {} for k in METHOD_FILES}
    for k in METHOD_FILES:
        for t in tids:
            pp = with_true_fret(preds[k][t])
            reports[k][t] = track_position_report(pp)
            accs[k][t] = sum(p["pred_string"] == p["true_string"]
                             for p in pp) / len(pp)
            tm[k][t] = track_metrics(preds[k][t])

    # ---- CSV ----
    rows = []
    for t in tids:
        row = {"track_id": t, "player": t[:2],
               "mode": "solo" if t.endswith("_solo") else "comp",
               "n_events": len(preds["transformer"][t])}
        for k in METHOD_FILES:
            rep = reports[k][t]
            row[f"{k}_acc"] = round(accs[k][t], 4)
            row[f"{k}_label"] = rep["label"]
            row[f"{k}_r1r2"] = r1r2_label(rep["label"], rep["contour_r"])
            row[f"{k}_contour_r"] = "" if rep["contour_r"] is None \
                else round(rep["contour_r"], 4)
            tm0 = tm[k][t]
            row[f"{k}_conflict"] = "" if tm0["conflict_rate"] is None \
                else round(tm0["conflict_rate"], 4)
        row["hard_minus_dp_acc"] = round(
            accs["transdp_hard"][t] - accs["min_motion_dp"][t], 4)
        row["hard_minus_trans_acc"] = round(
            accs["transdp_hard"][t] - accs["transformer"][t], 4)
        rows.append(row)
    csv_path = os.path.join(S5, "s57_position_analysis.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- 汇总 ----
    def label_dist(sub, k):
        return dict(Counter(reports[k][t]["label"] for t in sub))

    def r1r2_dist(sub, k):
        return dict(Counter(r1r2_label(reports[k][t]["label"],
                                       reports[k][t]["contour_r"])
                            for t in sub))

    def crosstab(sub, k):
        c = Counter((reports[k][t]["label"], r_bin(reports[k][t]["contour_r"]))
                    for t in sub)
        return {f"{a} | {b}": v for (a, b), v in sorted(c.items())}

    def block(sub):
        return {k: {"label_distribution": label_dist(sub, k),
                    "r1r2_distribution": r1r2_dist(sub, k),
                    "label_x_rbin": crosstab(sub, k),
                    "contour_r": contour_stats(
                        [reports[k][t]["contour_r"] for t in sub]),
                    "mean_acc": round(sum(accs[k][t] for t in sub) / len(sub), 4)}
                for k in METHOD_FILES}

    hard_lose_dp = [t for t in tids
                    if accs["transdp_hard"][t] + 1e-12 < accs["min_motion_dp"][t]]
    hard_win_dp = [t for t in tids
                   if accs["transdp_hard"][t] - 1e-12 > accs["min_motion_dp"][t]]
    hard_tie_dp = [t for t in tids
                   if abs(accs["transdp_hard"][t] - accs["min_motion_dp"][t]) <= 1e-12]
    prior_fix = [t for t in tids
                 if accs["transdp_hard"][t] - 1e-12 > accs["transformer"][t]]
    prior_harm = [t for t in tids
                  if accs["transdp_hard"][t] + 1e-12 < accs["transformer"][t]]

    def gap_records(sub, a, b):
        out = []
        for t in sub:
            out.append({"track": t, "player": t[:2],
                        "mode": "solo" if t.endswith("_solo") else "comp",
                        "acc_a": round(accs[a][t], 4),
                        "acc_b": round(accs[b][t], 4),
                        "gap": round(accs[a][t] - accs[b][t], 4),
                        "label_a": reports[a][t]["label"],
                        "r1r2_a": r1r2_label(reports[a][t]["label"],
                                             reports[a][t]["contour_r"]),
                        "contour_r_a": None if reports[a][t]["contour_r"] is None
                        else round(reports[a][t]["contour_r"], 4),
                        "label_b": reports[b][t]["label"],
                        "r1r2_b": r1r2_label(reports[b][t]["label"],
                                             reports[b][t]["contour_r"]),
                        "contour_r_b": None if reports[b][t]["contour_r"] is None
                        else round(reports[b][t]["contour_r"], 4)})
        return out

    summary = {
        "scope": "S5.7 R1/R2 failure decomposition; 360 test tracks, seed0 冻结预测",
        "discipline": [
            "Δf=±4/±5 品为定弦物理恒等式, 不作等价证据",
            "R1 等价实现 = dominant_shift 且 contour_r>=0.8",
            "R2 弦域偏移 = contour_r<0.3 (含假 dominant)",
            "scattered = 主导Δ<30% 且 r>=0.3; intermediate = 其余非 exact",
        ],
        "all360": block(tids),
        "hard_vs_dp_acc": {
            "hard_win": len(hard_win_dp), "tie": len(hard_tie_dp),
            "hard_lose": len(hard_lose_dp),
            "hard_lose103": {
                "n": len(hard_lose_dp),
                "block": block(hard_lose_dp),
                "worst15_for_hard": sorted(
                    gap_records(hard_lose_dp, "min_motion_dp", "transdp_hard"),
                    key=lambda x: -x["gap"])[:15],
            },
            "hard_win250": {"n": len(hard_win_dp),
                            "block": block(hard_win_dp)},
        },
        "hard_vs_trans_acc": {
            "prior_fix_tracks": len(prior_fix),
            "prior_harm_tracks": len(prior_harm),
            "prior_harm_block": block(prior_harm),
            "prior_fix_block": block(prior_fix),
        },
        "by_player": {p: block([t for t in tids if t[:2] == p])
                      for p in sorted({t[:2] for t in tids})},
        "by_mode": {m: block([t for t in tids if t.endswith("_" + m)])
                    for m in ("comp", "solo")},
    }
    summ_path = os.path.join(S5, "s57_position_summary.json")
    with open(summ_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"saved: {csv_path}\nsaved: {summ_path}\n")
    for k in METHOD_FILES:
        b = summary["all360"][k]
        print(f"{k:14s} acc {b['mean_acc']:.4f} | label {b['label_distribution']}")
        print(f"{'':14s} R1/R2 {b['r1r2_distribution']} | r {b['contour_r']}")
    l = summary["hard_vs_dp_acc"]
    print(f"\nhard vs DP (acc): win {l['hard_win']} / tie {l['tie']} / lose {l['hard_lose']}")
    lb = l["hard_lose103"]["block"]
    print("hard 输 DP 的 103 首中:")
    print(f"  hard R1/R2: {lb['transdp_hard']['r1r2_distribution']} r={lb['transdp_hard']['contour_r']}")
    print(f"  DP   R1/R2: {lb['min_motion_dp']['r1r2_distribution']} r={lb['min_motion_dp']['contour_r']}")
    wb = l["hard_win250"]["block"]
    print("hard 赢 DP 的 250 首中:")
    print(f"  hard R1/R2: {wb['transdp_hard']['r1r2_distribution']} r={wb['transdp_hard']['contour_r']}")
    print(f"  DP   R1/R2: {wb['min_motion_dp']['r1r2_distribution']} r={wb['min_motion_dp']['contour_r']}")
    h = summary["hard_vs_trans_acc"]
    print(f"\nprior 影响 track: 修复 {h['prior_fix_tracks']} / 引入错误 {h['prior_harm_tracks']}")
    print(f"  prior-harm 组 hard R1/R2: {h['prior_harm_block']['transdp_hard']['r1r2_distribution']}")
    print(f"  prior-harm 组 trans R1/R2: {h['prior_harm_block']['transformer']['r1r2_distribution']}")


if __name__ == "__main__":
    main()
