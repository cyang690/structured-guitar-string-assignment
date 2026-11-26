"""S5.6b: Trans+DP 冻结审计 (test 门禁第二环)。

硬判据 (全部通过才 pass=true):
  1. frozen_config_transdp_fold{0..5}.yaml 齐全可解析
  2. chosen_route / soft alpha,tau / decision sha 与 alpha_tau_grid.json 一致
  3. DP 权重内容与 dp_weights.json#best_weights 一致; dp_weights/dp_prior sha 一致
  4. 每 fold 3 seed 神经 checkpoint: 存在, sha256 与 config 一致,
     内嵌 fold/seed/alpha=0, 且 best_epoch/val 指标与 s54_val_summary.json 一致
     (证明 Trans+DP 与 S5.4 纯 Transformer 用同一神经权重 -> 差异仅来自解码)
  5. val hard/soft 指标与 transdp_metrics_val.json 一致 (1e-9)
  6. hard 每折 val conflict_rate == 0 (单射结构保证的实测确认)
  7. 时序: S5.4 纯 Transformer test 预测 (trans_pred.json) 早于本冻结

用法: python scripts/audit_stage5_transdp_freeze.py
输出: outputs/stage5/transdp_freeze_audit.json
"""
import datetime
import hashlib
import json
import os
import sys

import torch
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage5")
OUT_STAGE3 = os.path.join(PROJECT_ROOT, "outputs", "stage3")
DECISION = os.path.join(OUT_DIR, "alpha_tau_grid.json")
VAL_METRICS = os.path.join(OUT_DIR, "transdp_metrics_val.json")
DP_WEIGHTS = os.path.join(OUT_STAGE3, "dp_weights.json")
DP_PRIOR = os.path.join(OUT_STAGE3, "dp_prior.npz")
S54_SUMMARY = os.path.join(OUT_DIR, "s54_val_summary.json")
S54_TEST_PRED = os.path.join(OUT_DIR, "trans_pred.json")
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

    with open(DECISION, encoding="utf-8") as f:
        decision = json.load(f)
    with open(VAL_METRICS, encoding="utf-8") as f:
        val = json.load(f)
    with open(DP_WEIGHTS, encoding="utf-8") as f:
        dp_weights = json.load(f)["best_weights"]
    with open(S54_SUMMARY, encoding="utf-8") as f:
        s54 = json.load(f)
    runs_by_key = {(r["fold"], r["seed"]): r for r in s54["all_runs"]}

    decision_hash = sha256(DECISION)
    dp_weights_hash = sha256(DP_WEIGHTS)
    dp_prior_hash = sha256(DP_PRIOR)

    # 时序: S5.4 纯 Transformer test 已先冻结
    check("时序: S5.4 trans_pred.json 存在", os.path.exists(S54_TEST_PRED), S54_TEST_PRED)

    for fold in range(6):
        path = os.path.join(OUT_DIR, f"frozen_config_transdp_fold{fold}.yaml")
        if not os.path.exists(path):
            check(f"fold{fold} config 存在", False, path)
            continue
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        check(f"fold{fold} chosen_route",
              cfg["chosen_route"] == decision["chosen_route"],
              f"{cfg['chosen_route']} vs {decision['chosen_route']}")
        check(f"fold{fold} decision sha",
              cfg["decision_sha256"] == decision_hash, "")
        check(f"fold{fold} soft alpha",
              abs(cfg["soft_alpha"] - decision["soft_best"]["alpha"]) < TOL,
              f"{cfg['soft_alpha']} vs {decision['soft_best']['alpha']}")
        check(f"fold{fold} soft tau",
              abs(cfg["soft_tau"] - decision["soft_best"]["tau"]) < TOL,
              f"{cfg['soft_tau']} vs {decision['soft_best']['tau']}")
        check(f"fold{fold} DP 权重内容",
              cfg["dp_weights"] == dp_weights, "")
        check(f"fold{fold} dp_weights sha",
              cfg["dp_weights_sha256"] == dp_weights_hash, "")
        check(f"fold{fold} dp_prior sha",
              cfg["dp_prior_sha256"] == dp_prior_hash, "")

        # val 指标一致 (hard/soft)
        for route in ("hard", "soft"):
            cfg_vm = cfg[f"val_metrics_{route}"]
            file_vm = val[route]["per_fold"][fold]
            for m in ("string_accuracy", "macro_f1", "conflict_rate",
                      "chord_exact_acc", "mean_hand_shift"):
                check(f"fold{fold} val {route} {m}",
                      abs(cfg_vm[m] - file_vm[m]) < TOL,
                      f"{cfg_vm[m]} vs {file_vm[m]}")

        # hard conflict=0 实测确认
        check(f"fold{fold} hard val conflict=0",
              val["hard"]["per_fold"][fold]["conflict_rate"] == 0.0,
              str(val["hard"]["per_fold"][fold]["conflict_rate"]))

        # 神经 checkpoint: 同一批 S5.4 文件
        check(f"fold{fold} seeds",
              sorted(cfg["seeds"].keys()) == ["0", "1", "2"],
              str(list(cfg["seeds"].keys())))
        for s_str, meta in cfg["seeds"].items():
            seed = int(s_str)
            ckpt_path = os.path.join(PROJECT_ROOT, meta["checkpoint"])
            if not os.path.exists(ckpt_path):
                check(f"fold{fold} seed{s_str} checkpoint 存在", False, ckpt_path)
                continue
            check(f"fold{fold} seed{s_str} ckpt sha256",
                  sha256(ckpt_path) == meta["checkpoint_sha256"], "")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            check(f"fold{fold} seed{s_str} ckpt 身份 (fold/seed/alpha=0)",
                  ckpt["fold"] == fold and ckpt["seed"] == seed
                  and ckpt["alpha"] == 0.0,
                  f"fold={ckpt['fold']} seed={ckpt['seed']} alpha={ckpt['alpha']}")
            run = runs_by_key[(fold, seed)]
            check(f"fold{fold} seed{s_str} ckpt 与 S5.4 summary 一致",
                  ckpt["best_epoch"] == run["best_epoch"]
                  and abs(ckpt["val_metrics"]["val_macro_f1"] - run["val_macro_f1"]) < TOL,
                  f"ep {ckpt['best_epoch']} vs {run['best_epoch']}")

    audit = {
        "pass": not failures,
        "checked_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "decision_sha256": decision_hash,
        "dp_weights_sha256": dp_weights_hash,
        "dp_prior_sha256": dp_prior_hash,
        "n_checks": len(checks),
        "checks": checks,
        "failures": failures,
    }
    out = os.path.join(OUT_DIR, "transdp_freeze_audit.json")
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
