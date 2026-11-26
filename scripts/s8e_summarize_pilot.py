"""Summarize the predeclared S8-E short pilot without accessing any test set."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/stage8/s8e_pilot_v1.json"
OUT = ROOT / "outputs/stage8/experiments/symbolic_pretraining"


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    pairs = []
    for fold in config["folds"]:
        for seed in config["seeds"]:
            path = OUT / f"pilot_fold{fold}_seed{seed}.json"
            if not path.exists():
                raise RuntimeError(f"Missing predeclared run: {path}")
            run = json.loads(path.read_text(encoding="utf-8"))
            for key in ("pretrain_steps_each", "finetune_steps_each", "batch_windows", "learning_rate"):
                if run[key] != config[key]:
                    raise RuntimeError(f"Protocol mismatch {path}: {key}")
            if run["test_loaded"] or run["goat_predictions_accessed"]:
                raise RuntimeError(f"Locked data accessed: {path}")
            a = run["arms"]["animetab_pretrain"]
            c = run["arms"]["guitarset_steps_control"]
            pairs.append({"fold": fold, "seed": seed,
                          "control_macro_f1": c["val_macro_f1"],
                          "animetab_macro_f1": a["val_macro_f1"],
                          "delta_macro_f1": a["val_macro_f1"] - c["val_macro_f1"],
                          "control_accuracy": c["val_accuracy"],
                          "animetab_accuracy": a["val_accuracy"],
                          "delta_accuracy": a["val_accuracy"] - c["val_accuracy"]})
    folds = [{"fold": fold,
              "mean_delta_macro_f1": mean(p["delta_macro_f1"] for p in pairs if p["fold"] == fold),
              "mean_delta_accuracy": mean(p["delta_accuracy"] for p in pairs if p["fold"] == fold)}
             for fold in config["folds"]]
    fold_deltas = [f["mean_delta_macro_f1"] for f in folds]
    result = {"status": "COMPLETE_SHORT_DEVELOPMENT_PILOT_NOT_FORMAL_E",
              "protocol": CONFIG.relative_to(ROOT).as_posix(), "n_pairs": len(pairs),
              "mean_control_macro_f1": mean(p["control_macro_f1"] for p in pairs),
              "mean_animetab_macro_f1": mean(p["animetab_macro_f1"] for p in pairs),
              "mean_paired_delta_macro_f1": mean(fold_deltas),
              "fold_delta_sd": stdev(fold_deltas),
              "positive_pairs": sum(p["delta_macro_f1"] > 0 for p in pairs),
              "positive_folds": sum(d > 0 for d in fold_deltas),
              "pairs": pairs, "folds": folds,
              "test_loaded": False, "goat_predictions_accessed": False,
              "interpretation": "Development-only short-budget result; no fixed-soft/adaptive decoding or external generalization claim."}
    path = OUT / "S8E_PILOT_REPLICATION_SUMMARY.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("n_pairs", "mean_control_macro_f1", "mean_animetab_macro_f1",
                                               "mean_paired_delta_macro_f1", "positive_pairs", "positive_folds")}, indent=2))


if __name__ == "__main__":
    main()
