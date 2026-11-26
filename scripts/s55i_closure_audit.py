"""Machine-checkable closure audit for Stage 5.5-I."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/stage5_5"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protocol = json.loads((OUT / "song_soft_protocol.json").read_text(encoding="utf-8"))
    inputs = json.loads((OUT / "song_soft_input_manifest.json").read_text(encoding="utf-8"))
    prior = json.loads((OUT / "song_soft_prior_audit.json").read_text(encoding="utf-8"))
    selected = json.loads((OUT / "song_soft_selected_params.json").read_text(encoding="utf-8"))
    metrics = json.loads((OUT / "song_soft_metrics_v2.json").read_text(encoding="utf-8"))
    pair = json.loads((OUT / "song_soft_pairwise_v2.json").read_text(encoding="utf-8"))
    h2 = json.loads((OUT / "h2_soft_efficiency_v2.json").read_text(encoding="utf-8"))
    checks = []

    def check(name, condition, detail):
        checks.append({"name": name, "pass": bool(condition), "detail": detail})

    check("protocol_frozen", protocol["pass"] and not protocol["test_labels_used_for_selection"],
          protocol["status"])
    drift = [rel for rel, row in inputs["files"].items()
             if not (ROOT / rel).exists() or sha(ROOT / rel) != row["sha256"]]
    check("input_hashes_unchanged", not drift, {"checked": len(inputs["files"]), "drift": drift})
    check("prior_caches", prior["pass"] and prior["totals"] ==
          {"caches": 10, "track_fold_partitions": 600, "events": 102783}, prior["totals"])
    check("prior_numeric_audit", all(row["pass"] for row in prior["entries"]),
          "10/10 cache entries pass all shape/legal/finite checks")
    params = selected["folds"]
    check("validation_only_selection", selected["status"] == "frozen_before_test" and
          selected["test_labels_used"] is False and len(params) == 5,
          [{"fold": x["fold"], "alpha": x["alpha"], "tau": x["tau"]} for x in params])
    check("alpha_zero_exact", selected["alpha_zero_prediction_exact"] is True, True)
    check("all_folds_nonzero_prior", all(row["alpha"] > 0 for row in params),
          [row["alpha"] for row in params])
    coverage = metrics["coverage"]
    check("test_coverage", coverage["tracks"] == 360 and
          coverage["events_seed0"] == {"transformer": 62476, "soft": 62476} and
          coverage["events_all_seeds_per_method"] == 187428, coverage)
    regression = metrics["pure_transformer_regression"]
    check("pure_transformer_regression", all(row["pass"] for row in regression.values()),
          {k: v["abs_diff"] for k, v in regression.items()})
    primary = [pair["metrics"][m] for m in
               ("string_accuracy", "supported_class_track_macro_f1")]
    check("primary_cluster_inference", pair["n_clusters"] == 30 and
          all(row["n_lead_sheet_clusters"] == 30 and row["ci_excludes_zero"] and
              row["benefit_cluster_bootstrap_ci95"][0] > 0 for row in primary),
          {row["metric"]: row["benefit_cluster_bootstrap_ci95"] for row in primary})
    structural = [pair["metrics"][m] for m in
                  ("chord_exact_acc", "conflict_rate", "span_violation_rate",
                   "mean_hand_shift", "large_shift_rate")]
    check("structural_proxy_inference", all(row["ci_excludes_zero"] and
          row["benefit_cluster_bootstrap_ci95"][0] > 0 for row in structural),
          {row["metric"]: row["benefit_cluster_bootstrap_ci95"] for row in structural})
    report = OUT / "SONG_SOFT_PRIOR_REPORT.md"
    stage6 = ROOT / ".plan/STAGE6_PLAN.md"
    check("reports_and_stage6_updated", report.exists() and report.stat().st_size > 3000 and
          "Transformer+soft DP prior" in stage6.read_text(encoding="utf-8"),
          [report.relative_to(ROOT).as_posix(), stage6.relative_to(ROOT).as_posix()])
    check("h2_coverage", h2["coverage"] == {"levels": [10, 25, 50, 100],
          "tracks_per_level": 360, "events_per_level": 62476, "model_runs": 24},
          h2["coverage"])
    h2_primary = h2["h2_contrast"]["all_six_players"]
    h2_five = h2["h2_contrast"]["five_player_confirmatory"]
    check("h2_low_data_contrast", all(row["supports_larger_low_data_gain"] and
          row["n_lead_sheet_clusters"] == 30 for row in h2_primary.values()), h2_primary)
    check("h2_five_player_confirmatory", all(row["supports_larger_low_data_gain"] and
          row["n_tracks"] == 300 for row in h2_five.values()), h2_five)
    h2_report = OUT / "H2_SOFT_EFFICIENCY_V2_REPORT.md"
    proposal = (ROOT / "reports/PROPOSAL.md").read_text(encoding="utf-8")
    check("h2_documentation_updated", h2_report.exists() and h2_report.stat().st_size > 2000 and
          "data-efficiency curves under the v2 protocol are pending" not in proposal and
          "fixed DP min-marginal soft prior" in proposal,
          h2_report.relative_to(ROOT).as_posix())

    audit = {"stage": "S5.5-I-G", "pass": all(row["pass"] for row in checks),
             "n_checks": len(checks), "checks": checks,
             "test_suite": {"command": "python -m pytest tests -q", "expected": "265 passed"}}
    (OUT / "song_soft_closure_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    paths = sorted({p for p in OUT.rglob("song_soft*") if p.is_file()} |
                   {p for p in OUT.rglob("h2_soft*") if p.is_file()} |
                   {OUT / "SONG_SOFT_PRIOR_REPORT.md", h2_report, ROOT / ".plan/STAGE5_5_I_PLAN.md",
                    ROOT / ".plan/STAGE6_PLAN.md"} |
                   set(ROOT.glob("scripts/s55i_*.py")),
                   key=lambda p: p.relative_to(ROOT).as_posix())
    paths = [p for p in paths if p.name != "song_soft_artifacts_manifest.json"]
    manifest = {"stage": "S5.5-I", "hash_algorithm": "sha256", "n_files": len(paths),
                "files": {p.relative_to(ROOT).as_posix(): {"bytes": p.stat().st_size,
                                                            "sha256": sha(p)} for p in paths}}
    (OUT / "song_soft_artifacts_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"pass": audit["pass"], "checks": len(checks),
                      "manifest_files": len(paths),
                      "failed": [row["name"] for row in checks if not row["pass"]]}))
    if not audit["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
