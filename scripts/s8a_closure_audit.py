"""Close Stage 8-A from machine-readable audit artifacts."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/stage8"
AUDIT = OUT / "audit"


def load(name):
    return json.loads((AUDIT / name).read_text(encoding="utf-8"))


def main():
    ident = load("fusion_identifiability.json")
    ablation = load("support_cost_ablation.json")
    lineage = load("checkpoint_lineage.json")
    implementation = load("implementation_audit.json")
    required = [AUDIT / "claim_inventory.md", OUT / "S8A_REPORT.md",
                ROOT / "scripts/s8a_scientific_audit.py"]
    checks = {
        "required_files_present": all(path.is_file() and path.stat().st_size > 0 for path in required),
        "identifiability_pass": ident["status"] == "PASS" and ident["all_argmax_equal"],
        "five_fold_lambda_reported": len(ident["selected_by_fold"]) == 5,
        "support_cost_ablation_pass": ablation["status"] == "PASS",
        "ablation_full_coverage": ablation["coverage"]["tracks"] == 360 and
                                  ablation["coverage"]["training_seeds"] == 3 and
                                  ablation["coverage"]["events"] == 187428,
        "fixed_soft_regression_exact": abs(
            ablation["paired_comparisons"]["fixed_soft_minus_transformer"]
                    ["string_accuracy"]["raw_track_mean_diff"] - 0.012942358949970608) < 1e-12,
        "checkpoint_role_and_dataset_verified": lineage["status"] == "VERIFIED_WITH_RECIPE_LIMIT" and
                                         lineage["gaps"]["training_data_identity"] ==
                                         "GAPS_PER_OFFICIAL_PACKAGE_METADATA",
        "implementation_limits_recorded": implementation["status"] == "PASS_WITH_LIMITATIONS",
        "claim_inventory_marks_exploratory": "exploratory" in
            (AUDIT / "claim_inventory.md").read_text(encoding="utf-8"),
    }
    result = {
        "stage": "S8-A", "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "meaning": "scientific audit completed; PASS does not upgrade post-hoc findings to confirmatory evidence",
        "open_boundary": "package role and GAPS training identity are verified; exact paper configuration and full training recipe remain undocumented",
    }
    (OUT / "s8a_closure_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
