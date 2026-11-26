"""S5.4d: Transformer vs MLP test 配对检验 (C1 判据: H1 上下文有效)。

读 Stage4 mlp_pred.json 与 Stage5 trans_pred.json (seed0, 3-seed mean 指标)，
对同一 360 track 算 per-track 差值 (Transformer - MLP)，做池化 bootstrap 95% CI
(seed=0, n=10000)，并报告 win/tie/lose 与配对标准化效应 (Cohen's d)。

主指标: string_accuracy、macro_f1。
副指标: chord_exact_acc、conflict_rate、mean_hand_shift (Transformer 是否改善可演奏性)。

判据 (STAGE5_PLAN §7 C1): 6-fold per-track 差值 CI 不含 0 且为正
(acc 或 mF1 任一为主，两项都报)。

用法: python scripts/paired_test_trans_vs_mlp.py
输出: outputs/stage5/paired_trans_vs_mlp.json + 控制台摘要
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


def bootstrap_ci(diffs: np.ndarray, n: int = BOOT_N, seed: int = 0) -> tuple[float, float, float]:
    """返回 (mean, ci_low, ci_high) 池化 bootstrap 95% CI。"""
    rng = np.random.default_rng(seed)
    m = float(diffs.mean())
    if len(diffs) == 0:
        return m, m, m
    boots = np.array([rng.choice(diffs, size=len(diffs), replace=True).mean()
                      for _ in range(n)])
    return m, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main() -> None:
    mlp_preds = load_preds(os.path.join(OUTPUT_STAGE4, "mlp_pred.json"))
    trans_preds = load_preds(os.path.join(OUTPUT_STAGE5, "trans_pred.json"))
    tids = sorted(set(mlp_preds) & set(trans_preds))
    print(f"配对 track 数: {len(tids)}")

    mlp_tm = {t: track_metrics(mlp_preds[t]) for t in tids}
    trans_tm = {t: track_metrics(trans_preds[t]) for t in tids}

    result = {
        "comparison": "Transformer (alpha=0) - MLP",
        "n_tracks": len(tids),
        "primary_metrics": PRIMARY,
        "secondary_metrics": SECONDARY,
        "protocol": "per-track 差值 (3-seed mean) bootstrap 95% CI (seed=0, n=10000) + "
                    "win/tie/lose + Cohen's d 配对标准化效应",
        "metrics": {},
    }

    for m in PRIMARY + SECONDARY:
        diffs = np.array([trans_tm[t][m] - mlp_tm[t][m] for t in tids
                          if trans_tm[t][m] is not None and mlp_tm[t][m] is not None],
                         dtype=float)
        if len(diffs) == 0:
            continue
        mean, lo, hi = bootstrap_ci(diffs)
        # win/tie/lose (Transformer vs MLP, ±1e-9 视为 tie)
        win = int(np.sum(diffs > 1e-9))
        tie = int(np.sum(np.abs(diffs) <= 1e-9))
        lose = int(np.sum(diffs < -1e-9))
        d = cohens_d_paired(diffs)
        # 显著性: CI 不含 0
        significant = (lo > 0 or hi < 0)
        direction = "Transformer > MLP" if mean > 0 else "Transformer < MLP"
        result["metrics"][m] = {
            "mean_diff": mean, "ci95": [lo, hi],
            "n_defined": int(len(diffs)),
            "win": win, "tie": tie, "lose": lose,
            "cohens_d_paired": d,
            "significant": bool(significant),
            "direction": direction,
            "primary": m in PRIMARY,
        }
        tag = "[primary]" if m in PRIMARY else "[secondary]"
        sig_str = "显著" if significant else "不显著"
        print(f"  {tag} {m}: Δ={mean:+.4f} CI=[{lo:+.4f}, {hi:+.4f}] {sig_str} "
              f"({direction})  W/T/L={win}/{tie}/{lose}  d={d:.3f}")

    out = os.path.join(OUTPUT_STAGE5, "paired_trans_vs_mlp.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nsaved: {out}")

    # C1 判据结论
    print("\n=== C1 判据 (H1: 上下文有效) ===")
    c1_pass = False
    c1_details = []
    for m in PRIMARY:
        r = result["metrics"].get(m)
        if r is None:
            continue
        ok = r["significant"] and r["mean_diff"] > 0
        c1_details.append(f"{m}: Δ={r['mean_diff']:+.4f} CI=[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] "
                          f"{'显著正' if ok else '不满足'}")
        if ok:
            c1_pass = True
    for d in c1_details:
        print(f"  {d}")
    print(f"C1 (acc 或 mF1 任一显著正): {'PASS' if c1_pass else 'FAIL'}")


if __name__ == "__main__":
    main()
