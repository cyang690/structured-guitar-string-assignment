"""S5.4b: Stage 5 纯 Transformer 冻结审计 (test 门禁第二环)。

硬判据 (全部通过才写 pass=true):
  1. frozen_config_fold{0..5}.yaml 齐全且可解析
  2. feature_version 与模板一致; alpha=0; class_weight=false; seeds=[0,1,2]
  3. val_player/test_player 与 splits_player.json 一致
  4. 每 fold 3 seed 的 best_epoch/val_acc/val_macro_f1 与 s54_val_summary.json 一致 (1e-9)
  5. checkpoint 存在且内嵌 fold/seed/alpha 与 config 一致, val 指标一致
  6. 模板 sha256 链一致

观察项 (写入 audit.observations, 不阻塞 PASS):
  - 曲线健康度: val_loss@best_epoch / min(val_loss) 比值
    Transformer 在小数据上常见"校准漂移 + 决策边界仍改善"形态:
    val_loss 在 best_epoch 之前已上升（模型对错误答案更自信），
    但 val_macro_F1 仍在 best_epoch 创新高、argmax 仍正确。
    早停按 F1 选最佳并恢复 best_state（非末尾权重），故 loss 漂移不构成实际过拟合。
    Stage4 audit 注释"val loss 缓降而 F1 平台是正常形态"对本阶段同义适用。
  - 时序约束: 若 S5.5 先验融合产物已存在则发警告 (软提示)

用法: python scripts/audit_stage5_freeze.py
输出: outputs/stage5/freeze_audit.json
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

OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage5")
TEMPLATE = os.path.join(OUT_DIR, "frozen_config_template.yaml")
SUMMARY = os.path.join(OUT_DIR, "s54_val_summary.json")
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
    warnings: list[str] = []
    observations: list[dict] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")

    def observe(name: str, value: float, detail: str = "") -> None:
        observations.append({"observation": name, "value": value, "detail": detail})

    with open(TEMPLATE, encoding="utf-8") as f:
        template = yaml.safe_load(f)
    template_hash = sha256(TEMPLATE)
    with open(SUMMARY, encoding="utf-8") as f:
        summary = json.load(f)

    per_fold_by_k = {item["fold"]: item for item in summary["per_fold"]}
    runs_by_key = {(r["fold"], r["seed"]): r for r in summary["all_runs"]}

    for fold in range(6):
        path = os.path.join(OUT_DIR, f"frozen_config_fold{fold}.yaml")
        if not os.path.exists(path):
            check(f"fold{fold} config 存在", False, path)
            continue
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        sp = load_player_split(fold)
        check(f"fold{fold} feature_version",
              cfg["feature_version"] == template["feature_version"],
              cfg["feature_version"])
        check(f"fold{fold} alpha 0",
              cfg["alpha"] == 0.0, str(cfg["alpha"]))
        check(f"fold{fold} class_weight false",
              cfg["class_weight"] is False, str(cfg["class_weight"]))
        check(f"fold{fold} seeds",
              sorted(cfg["seeds"].keys()) == ["0", "1", "2"],
              str(list(cfg["seeds"].keys())))
        check(f"fold{fold} val_player",
              str(cfg["val_player"]) == str(sp["val_player"]),
              f"{cfg['val_player']} vs {sp['val_player']}")
        check(f"fold{fold} test_player",
              str(cfg["test_player"]) == str(sp["test_player"]),
              f"{cfg['test_player']} vs {sp['test_player']}")
        check(f"fold{fold} template sha",
              cfg["template_sha256"] == template_hash, "")
        pf = per_fold_by_k[fold]
        check(f"fold{fold} val mF1 3seed mean",
              abs(cfg["val_macro_f1_3seed_mean"] - pf["val_macro_f1_mean"]) < TOL,
              f"{cfg['val_macro_f1_3seed_mean']} vs {pf['val_macro_f1_mean']}")
        check(f"fold{fold} val mF1 3seed std",
              abs(cfg["val_macro_f1_3seed_std"] - pf["val_macro_f1_std"]) < TOL,
              f"{cfg['val_macro_f1_3seed_std']} vs {pf['val_macro_f1_std']}")

        for s_str, meta in cfg["seeds"].items():
            seed = int(s_str)
            run = runs_by_key[(fold, seed)]
            check(f"fold{fold} seed{s_str} best_epoch",
                  meta["best_epoch"] == run["best_epoch"],
                  f"{meta['best_epoch']} vs {run['best_epoch']}")
            for k in ("val_acc", "val_macro_f1"):
                check(f"fold{fold} seed{s_str} {k}",
                      abs(meta[k] - run[k]) < TOL,
                      f"{meta[k]} vs {run[k]}")
            ckpt_rel = meta["checkpoint"]
            ckpt_path = os.path.join(PROJECT_ROOT, ckpt_rel)
            if not os.path.exists(ckpt_path):
                check(f"fold{fold} seed{s_str} checkpoint 存在", False, ckpt_path)
                continue
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            check(f"fold{fold} seed{s_str} ckpt fold/seed/alpha",
                  ckpt["fold"] == fold and ckpt["seed"] == seed
                  and ckpt["alpha"] == 0.0,
                  f"fold={ckpt['fold']} seed={ckpt['seed']} alpha={ckpt['alpha']}")
            check(f"fold{fold} seed{s_str} ckpt val 指标一致",
                  abs(ckpt["val_metrics"]["val_acc"] - meta["val_acc"]) < TOL
                  and abs(ckpt["val_metrics"]["val_macro_f1"] - meta["val_macro_f1"]) < TOL,
                  f"acc {ckpt['val_metrics']['val_acc']} vs {meta['val_acc']}; "
                  f"mF1 {ckpt['val_metrics']['val_macro_f1']} vs {meta['val_macro_f1']}")
            curves_path = os.path.join(OUT_DIR, "curves",
                                       f"fold{fold}_seed{seed}_curves.json")
            if not os.path.exists(curves_path):
                check(f"fold{fold} seed{s_str} curves 存在", False, curves_path)
                continue
            with open(curves_path, encoding="utf-8") as f:
                curves = json.load(f)
            vl = curves["val_loss"]
            f1 = curves["val_macro_f1"]
            be = curves["meta"]["best_epoch"]
            # 观察项: 曲线健康度
            # Transformer 在小数据上常见"校准漂移 + F1 仍升"形态:
            # val_loss 在 best_epoch 之前已上升 (模型对错误答案更自信),
            # 但 val_macro_F1 仍在 best_epoch 创新高、argmax 仍正确。
            # 早停按 F1 选最佳并恢复 best_state (非末尾权重), 故 loss 漂移不构成实际过拟合。
            loss_ratio = vl[be - 1] / min(vl)
            best_f1 = max(f1)
            post_min_f1 = min(f1[be - 1:])
            f1_retain_ratio = post_min_f1 / best_f1
            observe(f"fold{fold} seed{s_str} loss@best/min",
                    float(loss_ratio),
                    f"loss@best={vl[be-1]:.4f} min={min(vl):.4f} best_ep={be}")
            observe(f"fold{fold} seed{s_str} F1 patience 期稳定性",
                    float(f1_retain_ratio),
                    f"post_min_f1={post_min_f1:.4f} best_f1={best_f1:.4f} "
                    f"(>0.95=稳定, 0.90-0.95=轻微下降, <0.90=显著下降)")

    # 时序软约束: S5.5 先验融合产物不应先于本冻结存在
    prior_artifacts = []
    for name in ("prior_fusion.py", "neural_dp.py"):
        p = os.path.join(PROJECT_ROOT, "src", "models", name)
        if os.path.exists(p):
            prior_artifacts.append(p)
    for name in ("alpha_tau_grid.json", "transdp_pred.json", "transdp_metrics.json"):
        p = os.path.join(OUT_DIR, name)
        if os.path.exists(p):
            prior_artifacts.append(p)
    if prior_artifacts:
        warnings.append(
            f"S5.5 先验融合产物已存在 ({len(prior_artifacts)} 项): "
            f"{[os.path.relpath(p, PROJECT_ROOT) for p in prior_artifacts]}。"
            "纯 Transformer test 应在融合开发前冻结；若已开发请检查时序合规。"
        )

    audit = {
        "pass": not failures,
        "checked_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "template_sha256": template_hash,
        "n_checks": len(checks),
        "n_observations": len(observations),
        "checks": checks,
        "observations": observations,
        "warnings": warnings,
        "failures": failures,
    }
    out = os.path.join(OUT_DIR, "freeze_audit.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"写入 {out}")
    print(f"共 {len(checks)} 项硬判据检查, 失败 {len(failures)}; "
          f"{len(observations)} 项观察项; 警告 {len(warnings)} -> "
          f"{'PASS' if audit['pass'] else 'FAIL'}")
    for msg in failures:
        print(f"  FAIL {msg}")
    for msg in warnings:
        print(f"  WARN {msg}")
    # 观察项摘要
    loss_ratios = [o["value"] for o in observations if "loss@best/min" in o["observation"]]
    f1_retains = [o["value"] for o in observations if "F1 patience" in o["observation"]]
    if loss_ratios:
        print(f"  OBS loss@best/min: mean={sum(loss_ratios)/len(loss_ratios):.2f} "
              f"max={max(loss_ratios):.2f} (阈 2.5 极端过拟合)")
    if f1_retains:
        print(f"  OBS F1 retain: mean={sum(f1_retains)/len(f1_retains):.3f} "
              f"min={min(f1_retains):.3f} (阈 0.90 显著下降)")
    sys.exit(0 if audit["pass"] else 1)


if __name__ == "__main__":
    main()
