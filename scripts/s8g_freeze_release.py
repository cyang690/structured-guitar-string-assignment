"""Freeze Stage 8 external evaluator inputs without running locked predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.s8g_evaluate_locked import digest

REGISTRY = ROOT / "configs/stage8/data_registry_v3.json"
PROTOCOL = ROOT / "configs/stage8/protocol_v2.json"
MODEL_CARD = ROOT / "outputs/stage8/S8G_MODEL_CARD.json"
RELEASE = ROOT / "outputs/stage8/s8g_release_manifest_v2_1.json"
PREFLIGHT = ROOT / "outputs/stage8/s8g_preflight_validation.json"

CODE = [
    "scripts/s8g_evaluate_locked.py", "scripts/s8d_evaluate_validation.py",
    "scripts/s8a_scientific_audit.py", "scripts/s8c_c4_playability.py",
    "src/models/transformer.py", "src/models/adaptive_prior.py",
    "src/models/prior_fusion.py", "src/models/mlp.py",
    "src/baselines/chord_dp.py", "src/baselines/dp_marginal.py",
    "src/features/event_features.py", "src/features/sequence.py",
    "src/evaluation/evaluate_transdp.py", "src/evaluation/stage55_stats.py",
    "src/evaluation/per_track.py", "src/evaluation/metrics.py",
]
DATA_AND_CONFIG = [
    "data/processed/stage8/goat/test_population_v4_frozen.json",
    "data/processed/stage8/goat/events_primary_v4_locked.jsonl",
    "data/processed/stage8/goat/events_sensitivity_v4_locked.jsonl",
    "data/processed/stage8/egset12_events_feature_ready_v3.jsonl",
    "outputs/stage5_5/song_soft_selected_params.json",
    "outputs/stage5_5/song_dp_weights_by_fold.json",
    "configs/stage8/adaptive_selection_dev.json",
]


def main(commit: bool) -> None:
    if RELEASE.exists():
        raise RuntimeError("Release manifest already exists; cannot refreeze")
    if (ROOT / "outputs/stage8/experiments/locked_external_v2").exists():
        raise RuntimeError("Locked result directory already exists")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol["status"] != "FROZEN_BEFORE_LOCKED_PREDICTIONS":
        raise RuntimeError("v2 protocol is not frozen")
    preflight = json.loads(PREFLIGHT.read_text(encoding="utf-8"))
    if preflight["status"] != "PASS_PRE_RELEASE_NO_LOCKED_PREDICTIONS" or \
       preflight["evaluator_sha256"] != digest(ROOT / CODE[0]):
        raise RuntimeError("Evaluator changed after validation preflight")
    goat = json.loads((ROOT / "data/processed/stage8/goat/test_population_v4_frozen.json").read_text(encoding="utf-8"))
    if goat["model_predictions_used_to_select"] or goat["primary_groups"] != 76:
        raise RuntimeError("GOAT population manifest changed")
    if digest(ROOT / DATA_AND_CONFIG[1]) != goat["artifacts_sha256"]["primary_events"]:
        raise RuntimeError("GOAT primary SHA mismatch")
    eg = json.loads((ROOT / "outputs/stage8/egset12_quality_audit.json").read_text(encoding="utf-8"))
    if eg["status"] != "PASS_SCOPED_ORACLE_STRING_ONLY" or eg["predictions_accessed"]:
        raise RuntimeError("EGSet12 symbolic data gate failed")
    selection = json.loads((ROOT / DATA_AND_CONFIG[-1]).read_text(encoding="utf-8"))
    if selection["selected_method"] != "validation_selected_fixed_soft" or \
       selection["candidate_only_choice"] != "adaptive_structure_cap0.5" or selection["goat_used"]:
        raise RuntimeError("Development selection changed")
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q",
                            "tests/test_dp_marginal.py", "tests/test_prior_fusion.py",
                            "tests/test_neural_dp.py"], cwd=ROOT,
                           capture_output=True, text=True, check=False)
    if tests.returncode:
        raise RuntimeError(f"Mathematical tests failed: {tests.stdout}\n{tests.stderr}")
    checkpoints = []
    for fold in range(5):
        for seed in range(3):
            name = f"fold{fold}_seed{seed}"
            checkpoints.extend([
                f"checkpoints/stage5_5/song_transformer_{name}.pt",
                f"checkpoints/stage8/adaptive_gates/{name}_adaptive_structure_cap0.5.pt",
            ])
    hashes = {path: digest(ROOT / path) for path in CODE + DATA_AND_CONFIG + checkpoints}
    model_card = {"status": "FROZEN_BEFORE_EXTERNAL_PREDICTIONS",
                  "default": "S5.5 Transformer plus fold-specific validation-selected fixed soft DP",
                  "candidate_only": "S8-D adaptive_structure_cap0.5 using same Transformer checkpoints",
                  "model_selection_source": "GuitarSet development and Guitar-TECHS scoped validation",
                  "selection_result": "adaptive did not outperform fixed soft; no test-driven model switch allowed",
                  "feature_version": "EventFeatureEncoder v1.0, 36 current-event dimensions plus Transformer gap",
                  "folds": 5, "seeds": 3,
                  "checkpoint_sha256": {path: hashes[path] for path in checkpoints},
                  "fixed_parameters_sha256": hashes[DATA_AND_CONFIG[4]],
                  "dp_weights_sha256": hashes[DATA_AND_CONFIG[5]],
                  "gate_selection_sha256": hashes[DATA_AND_CONFIG[6]],
                  "scope": "oracle annotated note to string; audio end-to-end omitted pending separate alignment gate"}
    MODEL_CARD.write_text(json.dumps(model_card, indent=2) + "\n", encoding="utf-8")
    hashes[MODEL_CARD.relative_to(ROOT).as_posix()] = digest(MODEL_CARD)
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    entries = {row["id"]: row for row in registry["datasets"]}
    if entries["goat"]["predictions_allowed"] or entries["egset12"]["predictions_allowed"]:
        raise RuntimeError("Registry was opened before release freeze")
    summary = {"status": "READY_FOR_ONE_TIME_EVALUATION" if commit else "PREPARED_NOT_RELEASED",
               "protocol_sha256": digest(PROTOCOL), "artifact_sha256": hashes,
               "math_test_command": "pytest -q tests/test_dp_marginal.py tests/test_prior_fusion.py tests/test_neural_dp.py",
               "math_test_result": tests.stdout.strip(), "preflight_sha256": digest(PREFLIGHT),
               "model_card_sha256": digest(MODEL_CARD),
               "locked_predictions_accessed_during_freeze": False}
    if commit:
        registry["status"] = "ONE_TIME_EXTERNAL_EVALUATION_RELEASED"
        entries["goat"]["predictions_allowed"] = True
        entries["goat"]["status"] = "released_one_time_external_v2"
        entries["goat"]["blockers"] = []
        entries["egset12"]["predictions_allowed"] = True
        entries["egset12"]["allowed_prediction_scopes"] = ["S8_G_oracle_MIDI_note_to_string_secondary"]
        entries["egset12"]["status"] = "released_one_time_scoped_external_v2"
        entries["egset12"]["blockers"] = ["audio_alignment_and_technique_labels_for_broader_claims"]
        REGISTRY.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary["registry_sha256"] = digest(REGISTRY)
    if commit:
        RELEASE.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    else:
        (ROOT / "outputs/stage8/s8g_release_preparation.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "artifact_sha256"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit-release", action="store_true")
    main(parser.parse_args().commit_release)
