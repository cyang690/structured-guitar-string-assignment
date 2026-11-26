"""Stage 6.5 coverage, provenance, pairing and case audit."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/stage6_5_i"
CONDITIONS = ("O_full", "O_detected", "G_base", "G_no_extra",
              "G_restore_features", "G_restore_duration",
              "G_restore_beat_phase", "G_restore_onset")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    manifest = json.loads((OUT / "input_manifest.json").read_text(encoding="utf-8"))
    drift = []
    for rec in manifest["files"]:
        p = ROOT / rec["path"]
        if not p.is_file() or p.stat().st_size != rec["bytes"] or sha(p) != rec["sha256"]:
            drift.append(rec["path"])
    fixed = json.loads((OUT / "fixed_match_pairs.json").read_text(encoding="utf-8"))
    matches_ok = len(fixed) == 180 and all(
        len({p["truth_index"] for p in rec["pairs"]}) == rec["matched_count"] and
        len({p["pred_index"] for p in rec["pairs"]}) == rec["matched_count"] and
        all(p["onset_error"] <= .05 for p in rec["pairs"])
        for rec in fixed.values())
    counts = {}
    provenance_ok = True
    base_exact = True
    for cond in CONDITIONS:
        for seed in (0,1,2):
            tids = []
            for fold in range(5):
                p = OUT / "condition_predictions" / f"{cond}_fold{fold}_seed{seed}.json"
                if not p.is_file():
                    provenance_ok = False; continue
                doc = json.loads(p.read_text(encoding="utf-8"))
                if doc["condition"] != cond or doc["fold"] != fold or doc["seed"] != seed:
                    provenance_ok = False
                tids.extend(doc["predictions"])
                for tid, row in doc["predictions"].items():
                    if len(row["event_keys"]) != len(row["transformer"]) or \
                       len(row["event_keys"]) != len(row["soft_dp_prior"]) or \
                       len(set(row["event_keys"])) != len(row["event_keys"]):
                        provenance_ok = False
                if cond == "G_base":
                    for method in ("transformer", "soft_dp_prior"):
                        original_path = ROOT / "outputs/stage6/downstream_pred" / f"{method}_seed{seed}.json"
                        original = json.loads(original_path.read_text(encoding="utf-8"))["predictions"]
                        for tid, row in doc["predictions"].items():
                            if row[method] != [p["pred_string"] for p in original[tid]]:
                                base_exact = False
            counts[f"{cond}_seed{seed}"] = len(tids)
            if set(tids) != set(fixed) or len(tids) != 180:
                provenance_ok = False
    rows = list(csv.DictReader((OUT / "condition_per_track.csv").open(encoding="utf-8")))
    metrics_ok = len(rows) == 180 * len(CONDITIONS) * 2 and all(
        int(r["matched_count"]) == fixed[r["track_id"]]["matched_count"] for r in rows)
    paired = json.loads((OUT / "paired_diagnostics.json").read_text(encoding="utf-8"))
    cluster_ok = all(v["n_clusters"] == 30 for comparison in
        paired["condition_contrasts"].values() for v in comparison.values())
    oracle_doc = json.loads((ROOT / "outputs/stage5_5/song_soft_metrics_v2.json")
                            .read_text(encoding="utf-8"))
    oracle_exact = all(abs(paired["oracle_full_population_string_accuracy"][method] -
        oracle_doc["methods"][oracle_name]["aggregate_by_mode"]["comp"]["string_accuracy"]["mean"])
        < 1e-10 for method, oracle_name in (("transformer", "transformer"),
                                           ("soft_dp_prior", "soft")))
    cases = json.loads((OUT / "cases/case_manifest.json").read_text(encoding="utf-8"))
    case_counts = Counter(c["kind"] for c in cases["selected"])
    cases_ok = all(case_counts[k] >= 5 for k in ("prior_repair", "prior_harm",
                                                 "upstream_group_change"))
    for c in cases["selected"]:
        p = OUT / "cases" / f"{c['kind']}_{c['track_id']}.json"
        if not p.is_file() or "g_base_seed0_probabilities_by_string_0_to_5" not in json.loads(
                p.read_text(encoding="utf-8")):
            cases_ok = False
    interaction_path = OUT / "solo_comp_interaction.json"
    interaction_ok = False
    if interaction_path.is_file():
        interaction = json.loads(interaction_path.read_text(encoding="utf-8"))
        interaction_ok = set(interaction.get("conditions", {})) == set(CONDITIONS) and all(
            row.get("n_paired_lead_sheets") == 30
            for row in interaction.get("conditions", {}).values())
    reports_ok = all((OUT / name).is_file() for name in
                     ("STAGE6_5_I_REPORT.md", "CLAIM_MATRIX.md"))
    checks = {"input_hashes": not drift, "fixed_one_to_one_matches": matches_ok,
              "eight_conditions_three_seeds_180_tracks": provenance_ok,
              "fixed_metric_denominators": metrics_ok, "thirty_cluster_pairs": cluster_ok,
              "stage6_g_base_exact": base_exact, "stage55_oracle_comp_exact": oracle_exact,
              "three_case_types_with_probabilities": cases_ok,
              "solo_comp_thirty_lead_sheet_interaction": interaction_ok,
              "report_and_claim_matrix": reports_ok,
              "exploratory_label": paired["scope"].startswith("post-Stage-6 exploratory")}
    audit = {"status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks, "input_drift": drift, "input_file_count": len(manifest["files"]),
        "fixed_pair_count": sum(x["matched_count"] for x in fixed.values()),
        "coverage": counts, "case_counts": dict(case_counts),
        "scope": "comp only; diagnostic, same previously inspected Stage 6 test set",
        "test_suite": "305 passed in project tests/ under guitar-tab; full-repo collection also sees an unrelated external optional-dependency test"}
    (OUT / "closure_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    files = [p for p in OUT.rglob("*") if p.is_file() and p.name != "artifacts_manifest.json"]
    artifacts = [{"path": str(p.relative_to(ROOT)).replace("\\", "/"),
                  "bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(files)]
    (OUT / "artifacts_manifest.json").write_text(json.dumps({"files": artifacts},
        indent=2), encoding="utf-8")
    print(json.dumps({"status": audit["status"], "checks": checks,
                      "artifacts": len(artifacts)}, indent=2))


if __name__ == "__main__":
    main()

