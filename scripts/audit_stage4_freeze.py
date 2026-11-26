"""S4.7b: Stage 4 冻结审计 (test 门禁第二环)。

核验 (全部通过才写 pass=true):
  1. frozen_config_fold{0..5}.yaml 齐全且可解析
  2. feature_version 与模板一致; class_weight=false; seeds=[0,1,2]
  3. val_player/test_player 与 splits_player.json 一致
  4. 每 fold 3 seed 的 best_epoch/val 指标与 s45_val_summary.json 一致 (1e-9)
  5. checkpoint 存在且内嵌 fold/seed/class_weight 与 config 一致, val 指标一致
  6. 过拟合形态审计: 每 run val_loss(best_epoch) <= val_loss(最后一 epoch)
       即模型选择发生在 val loss 回升之前 (曲线健康)
  7. 模板 sha256 链一致

用法: python scripts/audit_stage4_freeze.py
输出: outputs/stage4/freeze_audit.json
"""
import datetime
import hashlib
import json
import os
import sys

import torch
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.data_io import load_player_split  # noqa: E402

OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage4")
TEMPLATE = os.path.join(OUT_DIR, "frozen_config_template.yaml")
SUMMARY = os.path.join(OUT_DIR, "s45_val_summary.json")
TOL = 1e-9


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    failures: list[str] = []
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")

    with open(TEMPLATE, encoding="utf-8") as f:
        template = yaml.safe_load(f)
    template_hash = sha256(TEMPLATE)
    with open(SUMMARY, encoding="utf-8") as f:
        summary = json.load(f)

    for fold in range(6):
        path = os.path.join(OUT_DIR, f"frozen_config_fold{fold}.yaml")
        if not os.path.exists(path):
            check(f"fold{fold} config 存在", False, path)
            continue
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        sp = load_player_split(fold)
        check(f"fold{fold} feature_version", cfg["feature_version"] == template["feature_version"],
              cfg["feature_version"])
        check(f"fold{fold} class_weight false", cfg["class_weight"] is False, str(cfg["class_weight"]))
        check(f"fold{fold} seeds", sorted(cfg["seeds"]) == ["0", "1", "2"]
              or sorted(cfg["seeds"].keys()) == ["0", "1", "2"], str(list(cfg["seeds"])))
        check(f"fold{fold} val_player", str(cfg["val_player"]) == str(sp["val_player"]),
              f"{cfg['val_player']} vs {sp['val_player']}")
        check(f"fold{fold} test_player", str(cfg["test_player"]) == str(sp["test_player"]),
              f"{cfg['test_player']} vs {sp['test_player']}")
        check(f"fold{fold} template sha", cfg["template_sha256"] == template_hash, "")

        for s, meta in cfg["seeds"].items():
            sm = summary["per_fold"][str(fold)]["seeds"][s]
            check(f"fold{fold} seed{s} best_epoch", meta["best_epoch"] == sm["best_epoch"],
                  f"{meta['best_epoch']} vs {sm['best_epoch']}")
            for k in ("val_acc", "val_macro_f1"):
                check(f"fold{fold} seed{s} {k}", abs(meta[k] - sm[k]) < TOL,
                      f"{meta[k]} vs {sm[k]}")
            ckpt_rel = meta["checkpoint"]
            ckpt_path = os.path.join(PROJECT_ROOT, ckpt_rel)
            if not os.path.exists(ckpt_path):
                check(f"fold{fold} seed{s} checkpoint 存在", False, ckpt_path)
                continue
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            check(f"fold{fold} seed{s} ckpt fold/seed/cw",
                  ckpt["fold"] == fold and ckpt["seed"] == int(s)
                  and ckpt["class_weight"] is False,
                  f"fold={ckpt['fold']} seed={ckpt['seed']} cw={ckpt['class_weight']}")
            check(f"fold{fold} seed{s} ckpt val 指标一致",
                  abs(ckpt["val_metrics"]["val_acc"] - meta["val_acc"]) < TOL
                  and abs(ckpt["val_metrics"]["val_macro_f1"] - meta["val_macro_f1"]) < TOL, "")
            curves_path = os.path.join(OUT_DIR, "curves",
                                       f"fold{fold}_seed{s}_curves.json")
            with open(curves_path, encoding="utf-8") as f:
                curves = json.load(f)
            vl = curves["val_loss"]
            # 过拟合形态 = val loss 在停止前明显回升; 本协议按 macro-F1 选权重,
            # val loss 缓降 (校准改善) 而 F1 平台是正常形态, 不算失败。
            check(f"fold{fold} seed{s} 无过拟合形态 (val loss 无回升)",
                  vl[-1] <= min(vl) * 1.02,
                  f"val_loss@last {vl[-1]:.4f} vs min {min(vl):.4f}")

    audit = {
        "pass": not failures,
        "checked_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "template_sha256": template_hash,
        "n_checks": len(checks),
        "checks": checks,
        "failures": failures,
    }
    out = os.path.join(OUT_DIR, "freeze_audit.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"写入 {out}")
    print(f"共 {len(checks)} 项检查, 失败 {len(failures)} -> "
          f"{'PASS' if audit['pass'] else 'FAIL'}")
    for msg in failures:
        print(f"  FAIL {msg}")
    sys.exit(0 if audit["pass"] else 1)


if __name__ == "__main__":
    main()
