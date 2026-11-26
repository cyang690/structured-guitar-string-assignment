"""S5.4: 生成 Stage 5 纯 Transformer 的 frozen_config_fold{0..5}.yaml (test 门禁第一环)。

每 fold 记录: 训练协议（继承模板 + 模板 sha256）、val/test 玩家、3 seed 的
best_epoch 与 val 指标（来自 outputs/stage5/s54_val_summary.json）、checkpoint 路径。

test 预测仅允许在这些文件冻结且 freeze_audit.json PASS 后进行一次。
时序硬约束：纯 Transformer 的 test 必须在 S5.5 先验融合开发之前冻结。

用法: python scripts/freeze_stage5_configs.py
"""
import datetime
import hashlib
import json
import os
import sys

import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.data_io import load_player_split  # noqa: E402

OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage5")
TEMPLATE = os.path.join(OUT_DIR, "frozen_config_template.yaml")
SUMMARY = os.path.join(OUT_DIR, "s54_val_summary.json")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    with open(TEMPLATE, encoding="utf-8") as f:
        template = yaml.safe_load(f)
    with open(SUMMARY, encoding="utf-8") as f:
        summary = json.load(f)
    template_hash = sha256(TEMPLATE)
    now = datetime.datetime.now().isoformat(timespec="seconds")

    # s54_val_summary.json 结构: per_fold 是 list[{fold, val_macro_f1_mean, val_macro_f1_std, per_seed:[3]}]
    #                            all_runs 是 list[{fold, seed, best_epoch, val_acc, val_macro_f1, elapsed_sec}]
    per_fold_by_k = {item["fold"]: item for item in summary["per_fold"]}
    runs_by_key = {(r["fold"], r["seed"]): r for r in summary["all_runs"]}

    for fold in range(6):
        sp = load_player_split(fold)
        pf = per_fold_by_k[fold]
        seeds = {}
        for seed in (0, 1, 2):
            run = runs_by_key[(fold, seed)]
            seeds[str(seed)] = {
                "best_epoch": run["best_epoch"],
                "val_acc": run["val_acc"],
                "val_macro_f1": run["val_macro_f1"],
                "checkpoint": f"checkpoints/stage5/trans_fold{fold}_seed{seed}.pt",
            }
        cfg = {
            "fold": fold,
            "frozen_at": now,
            "source_template": "outputs/stage5/frozen_config_template.yaml",
            "template_sha256": template_hash,
            "feature_version": template["feature_version"],
            "sequence_only_features": template["sequence_only_features"],
            "sequence_input_dim": template["sequence_input_dim"],
            "training_protocol": template["training_protocol"],
            "alpha": 0.0,
            "alpha_decision": "S5.4: 纯 Transformer (alpha=0)，先验融合在 S5.5 开发",
            "class_weight": False,
            "class_weight_decision": "继承 S4.4 决策：不加权（六折同分布统一）",
            "val_player": sp["val_player"],
            "test_player": sp["test_player"],
            "val_macro_f1_3seed_mean": pf["val_macro_f1_mean"],
            "val_macro_f1_3seed_std": pf["val_macro_f1_std"],
            "seeds": seeds,
            "gate": "test 单次预测仅允许在本文件冻结且 freeze_audit.json PASS 后进行；"
                    "纯 Transformer test 必须先于 S5.5 先验融合开发冻结",
        }
        path = os.path.join(OUT_DIR, f"frozen_config_fold{fold}.yaml")
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        print(f"写入 {path}  (val player {sp['val_player']}, test player {sp['test_player']})")


if __name__ == "__main__":
    main()
