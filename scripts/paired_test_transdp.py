"""S5.6c: Trans+DP (hard) test 配对检验 (C2/H3 判据)。

对比:
  1. Trans+DP hard vs 纯 Transformer (C2 主对比: 同神经 checkpoint, 差异仅来自解码)
  2. Trans+DP hard vs MLP (E1 第 5 行 vs 第 3 行)

per-track 差值 bootstrap 95% CI (seed=0, n=10000) + win/tie/lose + Cohen's d。
主指标 string_accuracy/macro_f1; 副指标 chord_exact/conflict/shift/span/large_shift。

C2: hard conflict=0 (结构保证)、chord-exact 提升; acc/mF1 不出现 >2pt 塌陷。

用法: python scripts/paired_test_transdp.py
输出: outputs/stage5/paired_transdp.json
"""
import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from evaluation.per_track import METRICS, track_metrics  # noqa: E402

OUTPUT_STAGE4 = os.path.join(PROJECT_ROOT, "outputs", "stage4")
OUTPUT_STAGE5 = os.path.join(PROJECT_ROOT, "outputs", "stage5")

PRIMARY = ["string_accuracy", "macro_f1"]
SECONDARY = ["chord_exact_acc", "conflict_rate", "mean_hand_shift",
             "span_violation_rate", "large_shift_rate"]
BOOT_N = 10000


def load_preds(path: str) -> dict[str, list[dict]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {tid: d["predictions"] for tid, d in data.items()}


def cohens_d_paired(diffs: np.ndarray) -> float:
    if len(diffs) < 2:
        return 0.0
    return float(diffs.mean() / (diffs.std(ddof=1) + 1e-12))


def bootstrap_ci(diffs: np.ndarray, n: int = BOOT_N, seed: int = 0):
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(diffs, size=len(diffs), replace=True).mean()
                      for _ in range(n)])
    return float(diffs.mean()), float(np.percentile(boots, 2.5)), \
        float(np.percentile(boots, 97.5))


def compare(name_a: str, preds_a: dict, name_b: str, preds_b: dict,
            tids: list[str]) -> dict:
    tm_a = {t: track_metrics(preds_a[t]) for t in tids}
    tm_b = {t: track_metrics(preds_b[t]) for t in tids}
    out = {"comparison": f"{name_a} - {name_b}", "metrics": {}}
    for m in PRIMARY + SECONDARY:
        diffs = np.array([tm_a[t][m] - tm_b[t][m] for t in tids
                          if tm_a[t][m] is not None and tm_b[t][m] is not None])
        if len(diffs) == 0:
            continue
        mean, lo, hi = bootstrap_ci(diffs)
        win = int(np.sum(diffs > 1e-9))
        tie = int(np.sum(np.abs(diffs) <= 1e-9))
        lose = int(np.sum(diffs < -1e-9))
        out["metrics"][m] = {
            "mean_diff": mean, "ci95": [lo, hi],
            "win": win, "tie": tie, "lose": lose,
            "cohens_d_paired": cohens_d_paired(diffs),
            "significant_ci_excludes_zero": bool(lo > 0 or hi < 0),
            "primary": m in PRIMARY,
        }
    return out


def print_comp(comp: dict) -> None:
    print(f"\n--- {comp['comparison']} ---")
    for m, r in comp["metrics"].items():
        tag = "[primary]" if r["primary"] else "[secondary]"
        print(f"  {tag} {m}: Δ={r['mean_diff']:+.4f} "
              f"CI=[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] "
              f"W/T/L={r['win']}/{r['tie']}/{r['lose']} d={r['cohens_d_paired']:.3f}")


def main() -> None:
    hard = load_preds(os.path.join(OUTPUT_STAGE5, "transdp_pred.json"))
    trans = load_preds(os.path.join(OUTPUT_STAGE5, "trans_pred.json"))
    mlp = load_preds(os.path.join(OUTPUT_STAGE4, "mlp_pred.json"))
    tids = sorted(set(hard) & set(trans) & set(mlp))
    print(f"配对 track 数: {len(tids)}")

    c_hard_trans = compare("Trans+DP hard", hard, "Transformer", trans, tids)
    c_hard_mlp = compare("Trans+DP hard", hard, "MLP", mlp, tids)
    print_comp(c_hard_trans)
    print_comp(c_hard_mlp)

    # C2 判据
    print("\n=== C2 判据 (H3: 先验主要改善可演奏性, 精度不塌陷) ===")
    ht = c_hard_trans["metrics"]
    acc_d = ht["string_accuracy"]["mean_diff"]
    f1_d = ht["macro_f1"]["mean_diff"]
    conflict_hard_mean = float(np.mean([
        track_metrics(hard[t])["conflict_rate"]
        for t in tids if track_metrics(hard[t])["conflict_rate"] is not None]))
    chord_d = ht["chord_exact_acc"]["mean_diff"]
    no_collapse = acc_d > -0.02 and f1_d > -0.02
    conflict_zero = conflict_hard_mean == 0.0
    chord_up = chord_d > 0 and ht["chord_exact_acc"]["ci95"][0] > 0
    c2 = no_collapse and conflict_zero and chord_up
    print(f"  acc Δ={acc_d:+.4f} (> -0.02 不塌陷: {no_collapse})")
    print(f"  mF1 Δ={f1_d:+.4f} (> -0.02 不塌陷: {no_collapse})")
    print(f"  hard conflict={conflict_hard_mean:.4f} (==0: {conflict_zero})")
    print(f"  chord_exact Δ={chord_d:+.4f} CI 全正: {chord_up}")
    print(f"  C2: {'PASS' if c2 else 'FAIL'}")

    result = {
        "n_tracks": len(tids),
        "protocol": "per-track 差值 (seed0 预测) bootstrap 95% CI (seed=0, n=10000) "
                    "+ W/T/L + Cohen's d; Trans+DP 与 Transformer 同神经 checkpoint",
        "hard_vs_transformer": c_hard_trans,
        "hard_vs_mlp": c_hard_mlp,
        "C2": {
            "pass": c2,
            "acc_diff": acc_d, "mf1_diff": f1_d,
            "hard_conflict_mean": conflict_hard_mean,
            "chord_exact_diff": chord_d,
            "no_collapse_gt_minus_2pt": no_collapse,
            "conflict_zero_structural": conflict_zero,
            "chord_exact_significant_up": chord_up,
        },
    }
    out = os.path.join(OUTPUT_STAGE5, "paired_transdp.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
