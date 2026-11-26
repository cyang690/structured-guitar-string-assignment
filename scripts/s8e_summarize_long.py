"""Verify and summarize every frozen S8-E long-budget development pair."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/stage8/s8e_long_v1.json"
OUT = ROOT / "outputs/stage8/experiments/symbolic_pretraining/long_v1"


def main() -> None:
    config_bytes = CONFIG.read_bytes()
    config = json.loads(config_bytes)
    protocol_hash = hashlib.sha256(config_bytes).hexdigest()
    pairs = []
    missing = []
    for fold in config["folds"]:
        for seed in config["seeds"]:
            path = OUT / f"fold{fold}_seed{seed}.json"
            if not path.exists():
                missing.append(path.name)
                continue
            run = json.loads(path.read_text(encoding="utf-8"))
            if run["protocol_sha256"] != protocol_hash or run["test_loaded"] or run["goat_predictions_accessed"]:
                raise RuntimeError(f"Protocol or test isolation failure: {path}")
            if (run["pretrain_steps_each"], run["finetune_steps_each"]) != (config["pretrain_steps_each"], config["finetune_steps_each"]):
                raise RuntimeError(f"Budget mismatch: {path}")
            for arm in config["arms"]:
                ckpt = ROOT / run["arms"][arm]["checkpoint"]
                if not ckpt.exists() or hashlib.sha256(ckpt.read_bytes()).hexdigest() != run["arms"][arm]["checkpoint_sha256"]:
                    raise RuntimeError(f"Checkpoint missing or changed: {ckpt}")
            control = run["arms"]["guitarset_steps_control"]
            source = run["arms"]["animetab_pretrain"]
            pairs.append({"fold": fold, "seed": seed,
                          "control_macro_f1": control["val_macro_f1"],
                          "animetab_macro_f1": source["val_macro_f1"],
                          "delta_macro_f1": source["val_macro_f1"] - control["val_macro_f1"],
                          "control_accuracy": control["val_accuracy"],
                          "animetab_accuracy": source["val_accuracy"],
                          "delta_accuracy": source["val_accuracy"] - control["val_accuracy"]})
    result = {"status": "COMPLETE_LONG_DEVELOPMENT" if not missing else "INCOMPLETE_LONG_DEVELOPMENT",
              "protocol_sha256": protocol_hash, "n_pairs": len(pairs), "missing": missing,
              "pairs": pairs, "test_loaded": False, "goat_predictions_accessed": False}
    if pairs:
        result.update({"mean_control_macro_f1": mean(p["control_macro_f1"] for p in pairs),
                       "mean_animetab_macro_f1": mean(p["animetab_macro_f1"] for p in pairs),
                       "mean_paired_delta_macro_f1": mean(p["delta_macro_f1"] for p in pairs),
                       "positive_pairs": sum(p["delta_macro_f1"] > 0 for p in pairs)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "pairs"}, indent=2))


if __name__ == "__main__":
    main()
