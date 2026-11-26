"""S5.5-I-A: freeze inputs and the leakage-safe song soft-prior protocol."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/stage5_5"
CKPT = ROOT / "checkpoints/stage5_5"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lead_sheet_id(track_id: str) -> str:
    parts = track_id.split("_")
    return "_".join(parts[1:-1])


def main() -> None:
    split_path = ROOT / "data/processed/splits_song_v2.json"
    weights_path = OUT / "song_dp_weights_by_fold.json"
    events_path = ROOT / "data/processed/events_all.jsonl"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    weights = json.loads(weights_path.read_text(encoding="utf-8"))
    weight_folds = {row["fold"] for row in weights["folds"]}
    checks = []

    def check(name: str, passed: bool, detail) -> None:
        checks.append({"name": name, "pass": bool(passed), "detail": detail})

    checkpoint_paths = [CKPT / f"song_transformer_fold{k}_seed{s}.pt"
                        for k in range(5) for s in range(3)]
    configs = []
    for path in checkpoint_paths:
        if path.exists():
            configs.append(torch.load(path, map_location="cpu", weights_only=False)["config"])
    check("checkpoint_count", len(configs) == 15, len(configs))
    check("checkpoint_configs_identical", len(configs) == 15 and
          all(config == configs[0] for config in configs),
          configs[0] if configs else None)
    check("fold_local_weights_complete", weight_folds == set(range(5)), sorted(weight_folds))
    check("weights_validation_only",
          weights.get("selection_data") == "fold-local validation only" and
          weights.get("test_labels_used") is False,
          {"selection_data": weights.get("selection_data"),
           "test_labels_used": weights.get("test_labels_used")})

    fold_details = []
    union_test = []
    for fold in split["folds"]:
        train, val, test = map(set, (fold["train_tracks"], fold["val_tracks"], fold["test_tracks"]))
        train_ls = {lead_sheet_id(t) for t in train}
        val_ls = {lead_sheet_id(t) for t in val}
        test_ls = {lead_sheet_id(t) for t in test}
        fold_details.append({
            "fold": fold["fold"], "tracks": [len(train), len(val), len(test)],
            "lead_sheets": [len(train_ls), len(val_ls), len(test_ls)],
            "track_disjoint": not (train & val or train & test or val & test),
            "lead_sheet_disjoint": not (train_ls & val_ls or train_ls & test_ls or val_ls & test_ls),
        })
        union_test.extend(test)
    check("fold_shapes", all(row["tracks"] == [240, 48, 72] and
                             row["lead_sheets"] == [20, 4, 6] for row in fold_details),
          fold_details)
    check("fold_disjoint", all(row["track_disjoint"] and row["lead_sheet_disjoint"]
                               for row in fold_details), fold_details)
    check("outer_test_partition", len(union_test) == 360 and len(set(union_test)) == 360,
          {"rows": len(union_test), "unique": len(set(union_test))})

    input_paths = [split_path, weights_path, events_path,
                   ROOT / "src/baselines/dp_marginal.py",
                   ROOT / "src/models/prior_fusion.py", *checkpoint_paths]
    manifest = {
        "stage": "S5.5-I-A", "hash_algorithm": "sha256",
        "files": {p.relative_to(ROOT).as_posix(): {"bytes": p.stat().st_size, "sha256": sha(p)}
                  for p in input_paths},
    }
    protocol = {
        "stage": "S5.5-I", "status": "frozen_before_prior_generation",
        "question": "Does fold-local DP min-marginal soft fusion improve a frozen Transformer on unseen lead sheets?",
        "split": "data/processed/splits_song_v2.json",
        "seeds": [0, 1, 2],
        "dp_weights": "fold-local validation-only weights from song_dp_weights_by_fold.json",
        "grid": {"alpha": [0.0, 0.1, 0.25, 0.5, 1.0, 2.0],
                 "tau": [0.25, 0.5, 1.0, 2.0]},
        "selection": {
            "data": "each outer fold's four validation lead sheets only",
            "primary": "three-seed mean supported-class track macro-F1",
            "secondary": "three-seed mean track-balanced string accuracy",
            "tie_break": ["smaller alpha", "tau closest to 1 in log2 distance"],
            "alpha_zero_canonical_tau": 1.0,
        },
        "test_labels_used_for_selection": False,
        "test_evaluation": "one pass after per-fold alpha/tau freeze",
        "inference": {"unit": "lead_sheet_id", "clusters": 30,
                      "bootstrap_replicates": 10000, "seed": 0},
        "primary_metrics": ["string_accuracy", "supported_class_track_macro_f1"],
        "checks": checks,
        "pass": all(row["pass"] for row in checks),
    }
    (OUT / "song_soft_input_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT / "song_soft_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"pass": protocol["pass"], "checks": len(checks),
                      "files": len(input_paths),
                      "failed": [row["name"] for row in checks if not row["pass"]]}))
    if not protocol["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
