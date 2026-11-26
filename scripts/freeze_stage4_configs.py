"""S4.7a: 生成 frozen_config_fold{0..5}.yaml (test 锁定门禁第一环)。

每 fold 记录: 训练协议 (继承模板 + 模板 sha256)、val/test 玩家、3 seed 的
best_epoch 与 val 指标 (来自 s45_val_summary.json)、checkpoint 路径。
test 预测仅允许在这些文件冻结且 freeze_audit.json PASS 后进行一次。

用法: python scripts/freeze_stage4_configs.py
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

OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage4")
TEMPLATE = os.path.join(OUT_DIR, "frozen_config_template.yaml")
SUMMARY = os.path.join(OUT_DIR, "s45_val_summary.json")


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

    for fold in range(6):
        sp = load_player_split(fold)
        fs = summary["per_fold"][str(fold)]
        seeds = {}
        for s, meta in sorted(fs["seeds"].items()):
            seeds[s] = {
                "best_epoch": meta["best_epoch"],
                "val_acc": meta["val_acc"],
                "val_macro_f1": meta["val_macro_f1"],
                "checkpoint": f"checkpoints/stage4/mlp_fold{fold}_seed{s}.pt",
            }
        cfg = {
            "fold": fold,
            "frozen_at": now,
            "source_template": "outputs/stage4/frozen_config_template.yaml",
            "template_sha256": template_hash,
            "feature_version": template["feature_version"],
            "training_protocol": template["training_protocol"],
            "class_weight": False,
            "class_weight_decision": "S4.4: 不加权 (fold0 val macro-F1 0.6487 vs 0.6337), 六折统一",
            "val_player": sp["val_player"],
            "test_player": sp["test_player"],
            "seeds": seeds,
            "gate": "test 单次预测仅允许在本文件冻结且 freeze_audit.json PASS 后进行",
        }
        path = os.path.join(OUT_DIR, f"frozen_config_fold{fold}.yaml")
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        print(f"写入 {path}  (test player {sp['test_player']})")


if __name__ == "__main__":
    main()
