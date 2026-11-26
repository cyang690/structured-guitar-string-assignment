"""S4.6 补充: MLP 与两规则的 per-track 配对 bootstrap 比较 (test)。

对已冻结的预测文件 (mlp_pred.json / lowest_fret_pred.json / min_motion_pred.json)
做纯重算: 每 track 指标 -> 配对差值 -> 跨 360 track bootstrap 95% CI (seed=0)。
不产生任何新预测, 不构成 test 二次触碰 (可由预测文件完整复现)。

用法: python scripts/paired_comparison.py
输出: outputs/stage4/paired_comparison.json
"""
import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.data_io import OUTPUT_STAGE3  # noqa: E402
from evaluation.per_track import track_metrics  # noqa: E402

OUT4 = os.path.join(PROJECT_ROOT, "outputs", "stage4")
BOOT_N = 10000


def main() -> None:
    with open(os.path.join(OUT4, "mlp_pred.json"), encoding="utf-8") as f:
        mlp = json.load(f)
    preds = {"mlp": {t: d["predictions"] for t, d in mlp.items()}}
    for name, fname in [("lowest_fret", "lowest_fret_pred.json"),
                        ("min_motion", "min_motion_pred.json")]:
        with open(os.path.join(OUTPUT_STAGE3, fname), encoding="utf-8") as f:
            preds[name] = {t: d["predictions"] for t, d in json.load(f).items()}

    tm = {m: {t: track_metrics(d) for t, d in data.items()} for m, data in preds.items()}
    tids = sorted(tm["mlp"])

    out = {"scope": "test 池化 360 track, 配对 per-track 差值, bootstrap 95% CI (seed=0)",
           "note": "对冻结预测文件的纯重算, 无新 test 预测"}
    rng = np.random.default_rng(0)
    for metric in ("string_accuracy", "macro_f1"):
        for other in ("min_motion", "lowest_fret"):
            d = np.array([tm["mlp"][t][metric] - tm[other][t][metric] for t in tids])
            idx = rng.integers(0, len(d), size=(BOOT_N, len(d)))
            boots = d[idx].mean(axis=1)
            out[f"mlp_minus_{other}_{metric}"] = {
                "mean_diff": float(d.mean()),
                "ci95": [float(np.percentile(boots, 2.5)),
                         float(np.percentile(boots, 97.5))],
                "n_win": int((d > 0).sum()), "n_tie": int((d == 0).sum()),
                "n_lose": int((d < 0).sum()),
            }
    path = os.path.join(OUT4, "paired_comparison.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"写入 {path}\n")
    for k, v in out.items():
        if isinstance(v, dict):
            print(f"{k}: diff {v['mean_diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  "
                  f"win/tie/lose = {v['n_win']}/{v['n_tie']}/{v['n_lose']}")


if __name__ == "__main__":
    main()
