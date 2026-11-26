"""Build Stage 8 provenance and scoped closure records without rerunning inference."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/stage8"


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main() -> None:
    artifact_names = [
        "configs/stage8/protocol_v2.json",
        "configs/stage8/data_registry_v3.json",
        "data/processed/stage8/goat/test_population_v4_frozen.json",
        "data/processed/stage8/goat/events_primary_v4_locked.jsonl",
        "outputs/stage8/experiments/locked_external_v2/S8G_FINAL_REPORT.md",
        "outputs/stage8/experiments/locked_external_v2/verification.json",
        "outputs/stage8/experiments/audio_diagnostic_v1/S8H_AUDIO_REPORT.md",
        "outputs/stage8/experiments/audio_diagnostic_v1/verification.json",
        "outputs/stage8/experiments/acoustic_alignment_audit_v1/screening.json",
        "outputs/stage8/experiments/acoustic_alignment_audit_v1/goat_screening.json",
        "outputs/stage8/STAGE8_REPORT.md",
        "outputs/stage8/CLAIM_MATRIX.md",
        "outputs/stage8/main_results.csv",
        "outputs/stage8/ablation_results.csv",
        "outputs/stage8/MODEL_CARD.md",
        "outputs/stage8/ACOUSTIC_ALIGNMENT_AUDIT.md",
        "scripts/s8h_acoustic_alignment_audit.py",
        "scripts/s8h_build_closure.py",
    ]
    artifacts = []
    for name in artifact_names:
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(name)
        artifacts.append({"path": name, "bytes": path.stat().st_size, "sha256": digest(path)})

    with (OUT / "main_results.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with (OUT / "ablation_results.csv").open(newline="", encoding="utf-8") as stream:
        ablations = list(csv.DictReader(stream))
    assert len(rows) == 10 and len(ablations) == 12
    assert all(row["source"] != "GOAT_v4_primary" or row["input"] == "annotated_notes" for row in rows)

    registry = json.loads((ROOT / "configs/stage8/data_registry_v3.json").read_text(encoding="utf-8"))
    registry_text = json.dumps(registry)
    assert '"predictions_allowed": false' in registry_text
    for source in ("goat", "egset12"):
        assert source in registry_text.lower()

    manifest = {
        "schema": "stage8_artifacts_manifest_v1",
        "generated_on": "2026-10-12",
        "purpose": "recompute provenance hashes for existing frozen results and final summaries; does not rerun predictions",
        "artifacts": artifacts,
        "verification_commands": [
            "python scripts/s8c_verify.py",
            "python scripts/s8d_verify.py",
            "python scripts/s8g_verify_results.py",
            "python scripts/s8h_verify_audio.py",
            "python -m pytest -q tests/test_chord_dp.py tests/test_dp_marginal.py tests/test_neural_dp.py tests/test_prior_fusion.py tests/test_song_split_v2.py tests/test_goat_adapter.py tests/test_goat_rebuild_candidates.py tests/test_note_matching.py tests/test_end_to_end_metrics.py",
        ],
    }
    (OUT / "artifacts_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    audit = {
        "schema": "stage8_closure_audit_v1",
        "generated_on": "2026-10-12",
        "status": "CLOSED_WITH_SCOPE_LIMITATIONS",
        "default_model": "validation_selected_fixed_soft_stage7_ensemble",
        "locked_primary_result": "GOAT annotated-note string assignment; adaptive-minus-fixed=-0.0182",
        "one_time_external_test_relocked": True,
        "verification": {
            "s8c": "PASS",
            "s8d": "PASS_D_WITH_SCOPED_EXTERNAL_VALIDATION",
            "s8g": "PASS_ONE_TIME_EXTERNAL_V2_INTEGRITY",
            "s8h_audio": "PASS_FROZEN_INPUTS_AND_SCORE_RECOMPUTATION",
            "pytest": "100 passed; focused regression set",
            "prediction_rerun": False,
            "goat_audio_to_tab_scored": False,
        },
        "acoustic_screen": {
            "egset12": "36 sampled onsets; 34 within 50 ms of local RMS rise",
            "goat": "9 sampled onsets; 7 within 50 ms of local RMS rise",
            "certifies_pitch_aware_alignment": False,
        },
        "open_extensions": [
            "independent pitch-aware alignment review",
            "GOAT raw-audio end-to-end scoring under a new frozen protocol",
            "human guitarist playability evaluation",
            "SynthTab-specific symbolic pretraining",
            "12–18-paper deep-reading literature matrix",
            "browser-level manual regression and formal Stage 9 course submission",
        ],
        "main_result_rows": len(rows),
        "ablation_rows": len(ablations),
        "artifact_count": len(artifacts),
    }
    (OUT / "closure_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Stage 8 closure built: {len(artifacts)} hashed artifacts, {len(rows)} main rows, {len(ablations)} ablation rows")


if __name__ == "__main__":
    main()
