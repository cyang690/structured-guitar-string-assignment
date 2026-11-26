"""Machine-checkable Stage 5.5 closure audit and artifact manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/stage5_5"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, name, detail, checks):
    checks.append({"name": name, "pass": bool(condition), "detail": detail})


def main():
    protocol = json.loads((OUT / "song_experiment_protocol.json").read_text(encoding="utf-8"))
    split = json.loads((ROOT / "data/processed/splits_song_v2.json").read_text(encoding="utf-8"))
    split_audit = json.loads((OUT / "song_split_v2_audit.json").read_text(encoding="utf-8"))
    metrics = json.loads((OUT / "song_metrics_v2.json").read_text(encoding="utf-8"))
    pairwise = json.loads((OUT / "song_pairwise_v2.json").read_text(encoding="utf-8"))
    prediction = json.loads((OUT / "song_pred.json").read_text(encoding="utf-8"))
    threshold = json.loads((OUT / "chord_threshold_sensitivity.json").read_text(encoding="utf-8"))
    freeze = json.loads((OUT / "song_freeze_audit.json").read_text(encoding="utf-8"))
    original = json.loads((OUT / "input_manifest.json").read_text(encoding="utf-8"))
    e4 = json.loads((OUT / "e4_intervention_v2.json").read_text(encoding="utf-8"))
    checks = []

    check(split_audit["pass"] and split_audit["all_test_tracks_exactly_once"],
          "song_split_outer_partition", "30 lead sheets / 360 tracks exactly once", checks)
    check(len(split["folds"]) == 5 and all((f["n_train_lead_sheets"], f["n_val_lead_sheets"],
                                             f["n_test_lead_sheets"]) == (20, 4, 6)
                                            for f in split["folds"]),
          "song_split_fold_sizes", "each fold 20/4/6 lead sheets", checks)

    checkpoints = sorted((ROOT / "checkpoints/stage5_5").glob("song_*_fold*_seed*.pt"))
    check(len(checkpoints) == 30, "checkpoint_count", f"found {len(checkpoints)}", checks)
    hash_ok = all(freeze["checkpoints"].get(str(p.relative_to(ROOT)).replace("\\", "/")) == sha(p)
                  for p in checkpoints)
    check(hash_ok and len(freeze["checkpoints"]) == 30,
          "checkpoint_freeze_hashes", "30/30 checkpoint hashes match", checks)

    methods = prediction["methods"]
    coverage_ok = all(len(by_track) == 360 for by_track in methods.values())
    event_counts = {m: sum(len(v) for v in rows.values()) for m, rows in methods.items()}
    check(coverage_ok and all(v == 62476 for v in event_counts.values()),
          "prediction_coverage", event_counts, checks)
    required_methods = {"lowest_fret", "dp", "mlp", "transformer", "transdp_hard"}
    check(required_methods <= set(metrics["methods"]), "song_main_table_methods",
          sorted(metrics["methods"]), checks)
    check(metrics.get("seeds") == [0, 1, 2], "song_metric_seeds", metrics.get("seeds"), checks)
    check(pairwise["n_clusters"] == 30 and
          {"transformer_minus_mlp", "hard_minus_transformer", "hard_minus_dp"}
          <= set(pairwise["comparisons"]), "song_pairwise_complete",
          list(pairwise["comparisons"]), checks)
    check(threshold["thresholds_ms"] == [20, 30, 40, 50],
          "thresholds_complete", threshold["thresholds_ms"], checks)
    check(threshold["methods"]["transdp_hard"]["30"]["conflict_rate"] == 0.0 and
          threshold["group_counts"]["30"]["all_groups"] == 37289,
          "threshold_30ms_regression",
          "hard conflict=0 and 37,289 groups at the frozen primary threshold", checks)

    critical_bad = []
    for rel, entry in original["critical_files"].items():
        path = ROOT / rel
        if not path.exists() or sha(path) != entry["sha256"]:
            critical_bad.append(rel)
    check(not critical_bad, "original_critical_files_unchanged",
          {"checked": len(original["critical_files"]), "drift": critical_bad}, checks)
    for scope in ("outputs/stage3", "outputs/stage4", "outputs/stage5",
                  "checkpoints/stage4", "checkpoints/stage5"):
        files = [p for p in (ROOT / scope).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        entry = original["immutable_scopes"][scope]
        check(len(files) == entry["file_count"] and sum(p.stat().st_size for p in files) == entry["byte_count"],
              f"legacy_scope_size_{scope.replace('/', '_')}",
              {"files": len(files), "bytes": sum(p.stat().st_size for p in files)}, checks)

    required_md = [OUT / "run_log.md", OUT / "CLAIM_MATRIX.md",
                   OUT / "PROPOSAL_PATCH_NOTES.md"]
    check(all(p.exists() and p.stat().st_size > 1000 for p in required_md),
          "markdown_records", [p.name for p in required_md], checks)
    check(protocol["evaluation"]["no_test_time_retuning"] is True,
          "protocol_no_test_retuning", True, checks)
    check(e4["conditions"] == ["normal", "noisy_1.0", "noisy_2.0", "random", "zero", "shuffled"],
          "e4_conditions_complete", e4["conditions"], checks)
    e4_audit_ok = all(row["events"] == 187428 and row["illegal_predictions"] == 0
                      for row in e4["event_audit"].values())
    check(e4_audit_ok, "e4_legal_support_audit",
          "6 conditions x 187,428 seed-events; zero illegal predictions", checks)
    check(all(row["string_accuracy"]["n_lead_sheet_clusters"] == 30
              for row in e4["paired_cluster_comparisons"].values()),
          "e4_cluster_inference", "all five paired comparisons use 30 lead-sheet clusters", checks)
    proposal_md = ROOT / "reports/PROPOSAL.md"
    proposal_pdf = ROOT / "reports/PROPOSAL.pdf"
    proposal_text = proposal_md.read_text(encoding="utf-8")
    check(proposal_pdf.exists() and proposal_pdf.stat().st_size > 10000 and
          "H4 Prior sensitivity" in proposal_text and "0.713" in proposal_text,
          "proposal_rewritten", {"pdf_bytes": proposal_pdf.stat().st_size}, checks)

    frozen_config = {
        "stage": "S5.5", "status": "closed", "date": "2026-09-16",
        "player_metrics": "outputs/stage5_5/oracle_metrics_v2.json",
        "song_split": {"path": "data/processed/splits_song_v2.json", "sha256": sha(ROOT / "data/processed/splits_song_v2.json")},
        "song_protocol": protocol,
        "song_primary": {"seeds": [0, 1, 2], "hard_route": "structure_only",
                         "dp_route": "fold_local_validation_tuning"},
        "statistics": {"track_weighting": "equal", "cluster": "lead_sheet_id",
                       "bootstrap_replicates": 10000, "bootstrap_seed": 0},
        "chord_grouping_primary_ms": 30,
        "e4_prior_intervention": "outputs/stage5_5/e4_intervention_v2.json",
        "claim_entrypoint": "outputs/stage5_5/CLAIM_MATRIX.md",
    }
    (OUT / "frozen_config.yaml").write_text(json.dumps(frozen_config, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    audit = {"stage": "S5.5-H", "pass": all(row["pass"] for row in checks),
             "n_checks": len(checks), "checks": checks,
             "test_suite": {"command": "python -m pytest tests -q", "expected": "265 passed"}}
    (OUT / "closure_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    roots = [OUT, ROOT / "checkpoints/stage5_5"]
    extra = [ROOT / "data/processed/splits_song_v2.json", proposal_md, proposal_pdf]
    paths = sorted({p for root in roots for p in root.rglob("*") if p.is_file()} | set(extra),
                   key=lambda p: p.relative_to(ROOT).as_posix())
    paths = [p for p in paths if p.name != "artifacts_manifest.json"]
    manifest = {"stage": "S5.5", "hash_algorithm": "sha256", "n_files": len(paths),
                "files": {p.relative_to(ROOT).as_posix(): {"bytes": p.stat().st_size, "sha256": sha(p)}
                          for p in paths}}
    (OUT / "artifacts_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    print(json.dumps({"pass": audit["pass"], "checks": len(checks),
                      "manifest_files": len(paths),
                      "failed": [x["name"] for x in checks if not x["pass"]]}))
    if not audit["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
