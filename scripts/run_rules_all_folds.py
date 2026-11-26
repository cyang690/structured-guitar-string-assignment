"""统一评估聚合口径: 两规则在全部 6 fold 的 val+test 指标 (E1 对比表前两行)。

协议 (总计划 5.2):
  - 每个 track 先算指标 -> 组内算术平均 (避免长曲目支配)
  - 每 fold 60 track; 6 fold 的 val/test 各自并集 = 全部 360 track (每首恰一次)
  - 报告: 跨 fold 均值±std + 池化 per-track 值的 95% bootstrap CI (seed=0, 10000 次)

规则配置已冻结 (dp_weights.json 仅由 fold-0 val 产生), 本脚本对 test 的计算
不构成测试锁定违规 (无任何超参由本结果决定)。

指标实现单一来源: src/evaluation/per_track.py (本脚本为薄封装)。

用法: python scripts/run_rules_all_folds.py
输出: outputs/stage3/rules_all_folds_metrics.json
"""
import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.data_io import OUTPUT_STAGE3, load_player_split  # noqa: E402
from evaluation.per_track import (  # noqa: E402
    METRICS,
    aggregate,
    fold_mean,
    track_metrics,
)


def main():
    methods = {}
    for name, fname in [("lowest_fret", "lowest_fret_pred.json"),
                        ("min_motion", "min_motion_pred.json")]:
        with open(os.path.join(OUTPUT_STAGE3, fname), encoding="utf-8") as f:
            methods[name] = json.load(f)

    result = {
        "protocol": "per-track metric -> 组内均值; 6-fold 等权 mean±std; "
                    "池化 per-track 值 bootstrap 95% CI (seed=0, n=10000); "
                    "val/test 在 6 fold 下各覆盖全部 360 track 恰一次",
        "span_thresh": 4,
        "large_shift_thresh": 5.0,
    }

    for name, data in methods.items():
        result[name] = {}
        for split in ("val", "test"):
            per_fold, pooled = [], []
            for fold in range(6):
                sp = load_player_split(fold)
                tids = sorted(sp[split])
                tm = [track_metrics(data[tid]["predictions"]) for tid in tids]
                pooled.extend(tm)
                per_fold.append(fold_mean(tm))
            agg = aggregate(pooled)
            for m in METRICS:
                vals = [f[m] for f in per_fold if f[m] is not None]
                agg[m]["fold_mean"] = float(np.mean(vals))
                agg[m]["fold_std"] = float(np.std(vals))
            result[name][split] = {"per_fold": per_fold, "aggregate": agg}

    out_path = os.path.join(OUTPUT_STAGE3, "rules_all_folds_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"写入 {out_path}\n")
    hdr = f"{'method':12s} {'split':5s} " + " ".join(f"{m:>18s}" for m in METRICS[:4])
    print(hdr)
    for name in methods:
        for split in ("val", "test"):
            agg = result[name][split]["aggregate"]
            cells = " ".join(
                f"{agg[m]['mean']:11.4f}±{agg[m]['fold_std']:.4f}" for m in METRICS[:4])
            print(f"{name:12s} {split:5s} {cells}")
    print("\n池化 95% CI (test):")
    for name in methods:
        a = result[name]["test"]["aggregate"]
        print(f"  {name:12s} string_accuracy {a['string_accuracy']['mean']:.4f} "
              f"[{a['string_accuracy']['ci95'][0]:.4f}, {a['string_accuracy']['ci95'][1]:.4f}]  "
              f"macro_f1 {a['macro_f1']['mean']:.4f} "
              f"[{a['macro_f1']['ci95'][0]:.4f}, {a['macro_f1']['ci95'][1]:.4f}]")


if __name__ == "__main__":
    main()
