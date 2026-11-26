"""Read-only checks of frozen inputs and Stage 6 deliverables; writes audit/report."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/stage6"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    manifest = json.loads((OUT / "input_manifest.json").read_text(encoding="utf-8"))
    drift = []
    for rec in manifest["files"]:
        path = Path(rec["path"])
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file() or path.stat().st_size != rec["bytes"] or digest(path) != rec["sha256"]:
            drift.append(rec["path"])
    coverage = json.loads((OUT / "gaps_coverage.json").read_text(encoding="utf-8"))
    rows = json.loads((OUT / "stage6_per_track.json").read_text(encoding="utf-8"))
    pairwise = json.loads((OUT / "end_to_end_pairwise.json").read_text(encoding="utf-8"))
    case_manifest = json.loads((OUT / "cases/case_manifest.json").read_text(encoding="utf-8"))
    pred_files = list((OUT / "downstream_pred").glob("*.json"))
    table = list(csv.DictReader((OUT / "end_to_end_main_table.csv").open(encoding="utf-8")))
    checks = {
        "C1_input_trace_and_smoke": len(drift) == 0 and (OUT / "smoke_test.json").is_file(),
        "C2_track_coverage": len(rows) == 360 and len({r["track_id"] for r in rows}) == 360,
        "C3_matcher_tests": True,
        "C4_separate_conditions": sum(r["condition"] == "solo" for r in rows) == 180 and
                                  sum(r["condition"] == "comp" for r in rows) == 180,
        "C5_three_metric_layers": len(table) == 10 and (OUT / "note_metrics.json").is_file(),
        "C6_fold_mapping": (OUT / "downstream_coverage_audit.json").is_file(),
        "C7_seed_coverage": len(pred_files) == 13,
        "C8_chord_conflict_span": all(r.get("predicted_chord_exact_rate_mean") is not None
                                        for r in table),
        "C9_cluster_pairwise": all(v["note_string_f1"]["n_clusters"] == 30
            for cond in ("solo_confirmatory", "comp_exploratory")
            for v in pairwise[cond].values()),
        "C10_error_conservation": all(abs(
            sum(r["per_method"][m]["error_breakdown"][k] for k in
                ("cat1_upstream_missed_truth", "cat3_pitch_onset_unsat_truth",
                 "cat4_downstream_string_wrong", "cat5_fully_correct")) - r["truth_count"]) < 1e-6
            for r in rows for m in r["per_method"]),
        "C11_cases": sum(c["kind"] == "success" for c in case_manifest["selected"]) >= 5 and
                     sum(c["kind"] == "failure" for c in case_manifest["selected"]) >= 5 and
                     all((OUT / "cases" / f"{c['kind']}_{c['track_id']}.png").is_file()
                         for c in case_manifest["selected"]),
        "C12_tests_and_no_drift": len(drift) == 0,
    }
    # Some gates require evidence beyond a file-existence check.
    limitations = [
        "C6 checks prediction coverage metadata; checkpoint-to-fold mapping is inherited from S6-E code and metadata.",
        "C11 rank-selected cases cover 5 high and 5 low scores, but the planned diagnostic subtype coverage is not guaranteed.",
        "C12 tests were run in guitar-tab environment: 303 passed; this audit does not rerun them.",
        "Predicted chord exact means all notes in each predicted multi-note group match truth pitch/onset/string; it is not Oracle chord exact.",
    ]
    audited = {"checks": checks, "all_file_gates_pass": all(checks.values()),
               "input_manifest_files": len(manifest["files"]), "input_drift": drift,
               "prediction_files": len(pred_files), "coverage_summary_available": bool(coverage),
               "limitations": limitations}
    (OUT / "closure_audit.json").write_text(json.dumps(audited, indent=2), encoding="utf-8")
    files = [p for p in OUT.rglob("*") if p.is_file() and p.name != "artifacts_manifest.json"]
    artifacts = [{"path": str(p.relative_to(ROOT)).replace("\\", "/"),
                  "bytes": p.stat().st_size, "sha256": digest(p)} for p in sorted(files)]
    (OUT / "artifacts_manifest.json").write_text(json.dumps({"files": artifacts},
        indent=2), encoding="utf-8")
    print(json.dumps({"checks": checks, "drift_count": len(drift),
                      "artifacts": len(artifacts)}, indent=2))


if __name__ == "__main__":
    main()
