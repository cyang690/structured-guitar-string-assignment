"""S5.6a: 生成 Trans+DP 的 frozen_config_transdp_fold{0..5}.yaml (test 门禁第一环)。

每 fold 记录:
  - 路线决策 (hard 主 / soft 副报告) 与决策来源 alpha_tau_grid.json (sha256)
  - soft alpha/tau (S5.5 fold0 val 选定, 六折统一)
  - DP 冻结权重 (dp_weights.json best_weights + 文件 sha256)
  - dp_prior.npz sha256
  - 神经 checkpoint = S5.4 同批 trans_fold{k}_seed{s}.pt (不重训, 含文件 sha256)
  - val 指标 (hard/soft, 来自 transdp_metrics_val.json)
  - val/test 玩家

test 预测仅允许在这些文件冻结且 transdp_freeze_audit.json PASS 后进行一次。

用法: python scripts/freeze_stage5_transdp_configs.py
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
OUT_STAGE3 = os.path.join(PROJECT_ROOT, "outputs", "stage3")
DECISION = os.path.join(OUT_DIR, "alpha_tau_grid.json")
VAL_METRICS = os.path.join(OUT_DIR, "transdp_metrics_val.json")
DP_WEIGHTS = os.path.join(OUT_STAGE3, "dp_weights.json")
DP_PRIOR = os.path.join(OUT_STAGE3, "dp_prior.npz")
CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "stage5")
SEEDS = (0, 1, 2)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    with open(DECISION, encoding="utf-8") as f:
        decision = json.load(f)
    with open(VAL_METRICS, encoding="utf-8") as f:
        val = json.load(f)
    with open(DP_WEIGHTS, encoding="utf-8") as f:
        dp_weights = json.load(f)["best_weights"]

    decision_hash = sha256(DECISION)
    dp_weights_hash = sha256(DP_WEIGHTS)
    dp_prior_hash = sha256(DP_PRIOR)
    now = datetime.datetime.now().isoformat(timespec="seconds")

    for fold in range(6):
        sp = load_player_split(fold)
        seeds = {}
        for seed in SEEDS:
            ckpt_rel = f"checkpoints/stage5/trans_fold{fold}_seed{seed}.pt"
            ckpt_path = os.path.join(PROJECT_ROOT, ckpt_rel)
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"缺少神经 checkpoint: {ckpt_path}")
            seeds[str(seed)] = {
                "checkpoint": ckpt_rel,
                "checkpoint_sha256": sha256(ckpt_path),
                "shared_with": "S5.4 纯 Transformer (同一神经权重, 仅解码不同)",
            }
        cfg = {
            "fold": fold,
            "frozen_at": now,
            "method": "transformer+dp",
            "chosen_route": decision["chosen_route"],
            "decision_source": "outputs/stage5/alpha_tau_grid.json",
            "decision_sha256": decision_hash,
            "decision_reason": decision["decision_reason"],
            "soft_alpha": decision["soft_best"]["alpha"],
            "soft_tau": decision["soft_best"]["tau"],
            "soft_also_reported": True,
            "dp_weights": dp_weights,
            "dp_weights_source": "outputs/stage3/dp_weights.json#best_weights",
            "dp_weights_sha256": dp_weights_hash,
            "dp_prior_source": "outputs/stage3/dp_prior.npz",
            "dp_prior_sha256": dp_prior_hash,
            "hard_note": "一元=-神经log p; 转移权重=dp_weights; 单射状态 conflict=0; "
                         "不叠加 log_p_dp (避免双重计数)",
            "val_player": sp["val_player"],
            "test_player": sp["test_player"],
            "val_metrics_hard": val["hard"]["per_fold"][fold],
            "val_metrics_soft": val["soft"]["per_fold"][fold],
            "seeds": seeds,
            "gate": "test 单次预测仅允许在本文件冻结且 transdp_freeze_audit.json PASS 后进行",
        }
        path = os.path.join(OUT_DIR, f"frozen_config_transdp_fold{fold}.yaml")
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        print(f"写入 {path}  (test player {sp['test_player']})")


if __name__ == "__main__":
    main()
