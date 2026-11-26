"""S5.7 (1/3): 可演奏性专项汇总（只读冻结预测, 不覆盖任何已存产物）。

内容:
  - 五方法 (LF / DP / MLP / Trans / Hard) 的可演奏性指标:
    conflict_rate (结构核心) / chord_exact_acc / span_violation_rate /
    mean_hand_shift / large_shift_rate; per-track 均值 + bootstrap 95% CI
  - hard vs DP 新配对 (S5.6 只做了 hard-vs-trans / hard-vs-mlp),
    hard-vs-trans 直接引用 paired_transdp.json 的冻结数字并做一致性核对;
    另附 trans-vs-DP 作为上下文信息
  - comp/solo 分层 conflict/chord-exact
输出: outputs/stage5/s57_playability.json
用法: python scripts/s57_playability.py
"""
import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from evaluation.per_track import METRICS, track_metrics  # noqa: E402

S3 = os.path.join(PROJECT_ROOT, "outputs", "stage3")
S4 = os.path.join(PROJECT_ROOT, "outputs", "stage4")
S5 = os.path.join(PROJECT_ROOT, "outputs", "stage5")

PLAY_METRICS = ["conflict_rate", "chord_exact_acc", "span_violation_rate",
                "mean_hand_shift", "large_shift_rate"]
BOOT_N = 10000


def load_preds(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {tid: d["predictions"] for tid, d in data.items()}


def boot_mean_ci(vals, seed=0):
    v = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(BOOT_N, v.size))
    boots = v[idx].mean(axis=1)
    return {"mean": float(v.mean()),
            "ci95": [float(np.percentile(boots, 2.5)),
                     float(np.percentile(boots, 97.5))],
            "n": int(v.size)}


def paired(tm_a, tm_b, tids, metric):
    d = np.array([tm_a[t][metric] - tm_b[t][metric] for t in tids
                  if tm_a[t][metric] is not None and tm_b[t][metric] is not None])
    rng = np.random.default_rng(0)
    boots = np.array([rng.choice(d, size=len(d), replace=True).mean()
                      for _ in range(BOOT_N)])
    return {"mean_diff": float(d.mean()),
            "ci95": [float(np.percentile(boots, 2.5)),
                     float(np.percentile(boots, 97.5))],
            "win": int((d > 1e-9).sum()),
            "tie": int((np.abs(d) <= 1e-9).sum()),
            "lose": int((d < -1e-9).sum()),
            "cohens_d_paired": float(d.mean() / (d.std(ddof=1) + 1e-12)),
            "ci_excludes_zero": bool(np.percentile(boots, 2.5) > 0
                                     or np.percentile(boots, 97.5) < 0)}


def main():
    methods = {
        "lowest_fret": load_preds(os.path.join(S3, "lowest_fret_pred.json")),
        "min_motion_dp": load_preds(os.path.join(S3, "min_motion_pred.json")),
        "mlp": load_preds(os.path.join(S4, "mlp_pred.json")),
        "transformer": load_preds(os.path.join(S5, "trans_pred.json")),
        "transdp_hard": load_preds(os.path.join(S5, "transdp_pred.json")),
    }
    tids = sorted(next(iter(methods.values())))
    tm = {k: {t: track_metrics(v[t]) for t in tids} for k, v in methods.items()}

    # ---- 各方法绝对水平 ----
    table = {}
    for name in methods:
        table[name] = {m: boot_mean_ci([tm[name][t][m] for t in tids
                                        if tm[name][t][m] is not None])
                       for m in PLAY_METRICS + ["string_accuracy", "macro_f1"]}

    # 结构性断言: hard 与 DP 逐 track conflict 严格 0
    hard_conf = [tm["transdp_hard"][t]["conflict_rate"] for t in tids]
    dp_conf = [tm["min_motion_dp"][t]["conflict_rate"] for t in tids]
    structural = {"hard_conflict_all_zero": all((c or 0) == 0.0 for c in hard_conf),
                  "dp_conflict_all_zero": all((c or 0) == 0.0 for c in dp_conf),
                  "hard_n_conflict_tracks": sum((c or 0) > 0 for c in hard_conf),
                  "trans_n_conflict_tracks": sum(
                      (tm["transformer"][t]["conflict_rate"] or 0) > 0
                      for t in tids)}

    # ---- 配对 ----
    pairs = {}
    for a, b in [("transdp_hard", "min_motion_dp"),
                 ("transformer", "min_motion_dp")]:
        pairs[f"{a}__minus__{b}"] = {
            m: paired(tm[a], tm[b], tids, m)
            for m in PLAY_METRICS + ["string_accuracy", "macro_f1"]}

    # 与冻结的 hard-vs-trans 数字核对
    with open(os.path.join(S5, "paired_transdp.json"), encoding="utf-8") as f:
        frozen_pair = json.load(f)
    crosscheck = {}
    for m in ("string_accuracy", "macro_f1", "chord_exact_acc",
              "conflict_rate", "mean_hand_shift", "span_violation_rate"):
        recomputed = paired(tm["transdp_hard"], tm["transformer"], tids, m)
        stored = frozen_pair["hard_vs_transformer"]["metrics"][m]
        crosscheck[m] = {
            "recomputed_mean_diff": recomputed["mean_diff"],
            "stored_mean_diff": stored["mean_diff"],
            "match": abs(recomputed["mean_diff"] - stored["mean_diff"]) < 1e-12,
            "recomputed_wtl": [recomputed["win"], recomputed["tie"],
                               recomputed["lose"]],
            "stored_wtl": [stored["win"], stored["tie"], stored["lose"]]}

    # ---- comp / solo 分层 ----
    strata = {}
    for mode in ("comp", "solo"):
        sub = [t for t in tids if t.endswith("_" + mode)]
        strata[mode] = {
            "n_tracks": len(sub),
            **{name: {
                "conflict_rate": boot_mean_ci(
                    [tm[name][t]["conflict_rate"] for t in sub
                     if tm[name][t]["conflict_rate"] is not None]),
                "chord_exact_acc": boot_mean_ci(
                    [tm[name][t]["chord_exact_acc"] for t in sub
                     if tm[name][t]["chord_exact_acc"] is not None]),
                "string_accuracy": boot_mean_ci(
                    [tm[name][t]["string_accuracy"] for t in sub]),
            } for name in methods}}

    out = {
        "scope": "S5.7 playability; 360 test tracks, seed0 冻结预测, per-track 口径",
        "bootstrap": "seed=0, n=10000 per-track 重采样",
        "metrics_table": table,
        "structural_assertions": structural,
        "paired": pairs,
        "hard_minus_trans_crosscheck_vs_frozen": crosscheck,
        "strata_comp_solo": strata,
    }
    path = os.path.join(S5, "s57_playability.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # ---- 控制台 ----
    print(f"saved: {path}\n")
    hdr = f"{'method':14s} {'conflict':>10s} {'chord-exact':>12s} {'span-viol':>10s} {'mean-shift':>11s} {'large-shift':>12s}"
    print(hdr)
    for name in methods:
        r = table[name]
        print(f"{name:14s} "
              f"{r['conflict_rate']['mean']:10.4f} "
              f"{r['chord_exact_acc']['mean']:12.4f} "
              f"{r['span_violation_rate']['mean']:10.4f} "
              f"{r['mean_hand_shift']['mean']:11.4f} "
              f"{r['large_shift_rate']['mean']:12.4f}")
    print(f"\n结构断言: {structural}")
    print("\nhard - DP:")
    for m in ("conflict_rate", "chord_exact_acc", "span_violation_rate",
              "mean_hand_shift", "string_accuracy", "macro_f1"):
        r = pairs["transdp_hard__minus__min_motion_dp"][m]
        print(f"  {m:20s} Δ={r['mean_diff']:+.4f} "
              f"CI[{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] "
              f"W/T/L={r['win']}/{r['tie']}/{r['lose']} d={r['cohens_d_paired']:+.3f}")
    ok = all(v["match"] and v["recomputed_wtl"] == v["stored_wtl"]
             for v in crosscheck.values())
    print(f"\nhard-vs-trans 与冻结配对文件核对: {'ALL MATCH' if ok else 'MISMATCH'}")


if __name__ == "__main__":
    main()
