"""Post-release integrity check; never runs a model or changes selections."""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.s8g_evaluate_locked import (METHODS, digest,
                                         exploratory_secondary_summary,
                                         paired_group_summary)

BASE = ROOT / "outputs/stage8/experiments/locked_external_v2"
RELEASE = ROOT / "outputs/stage8/s8g_release_manifest_v2_1.json"
SPEC = {
    "goat_primary": ("work_group_id", 76, 76, 40188),
    "goat_sensitivity": ("work_group_id", 104, 105, 47854),
    "egset12_secondary": ("group_id", 12, 12, 1567),
}


def main():
    release = json.loads(RELEASE.read_text(encoding="utf-8"))
    if release["status"] != "READY_FOR_ONE_TIME_EVALUATION":
        raise RuntimeError("Release status invalid")
    for relative, expected in release["artifact_sha256"].items():
        if digest(ROOT / relative) != expected:
            raise RuntimeError(f"Frozen artifact changed: {relative}")
    snapshot = ROOT / "outputs/stage8/data_registry_v3_release_snapshot.json"
    if digest(snapshot) != release["registry_sha256"]:
        raise RuntimeError("Registry release snapshot changed")
    current = json.loads((ROOT / "configs/stage8/data_registry_v3.json").read_text(encoding="utf-8"))
    if current["status"] != "ONE_TIME_EXTERNAL_EVALUATION_COMPLETE_RELOCKED" or \
       any(row["predictions_allowed"] for row in current["datasets"]
           if row["id"] in ("goat", "egset12")):
        raise RuntimeError("External test sources were not relocked")
    audited = {}
    for source, (group_key, expected_groups, expected_tracks, expected_events) in SPEC.items():
        path = BASE / f"{source}.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        rows = doc["rows"]
        if doc["release_sha256"] != digest(RELEASE) or doc["protocol_sha256"] != release["protocol_sha256"]:
            raise RuntimeError(f"Release provenance mismatch: {source}")
        tracks = {r["track_id"] for r in rows}
        groups = {r[group_key] for r in rows}
        counts = Counter((r["track_id"], r["fold"], r["seed"], r["method"]) for r in rows)
        if len(tracks) != expected_tracks or len(groups) != expected_groups or \
           len(rows) != expected_tracks * 5 * 3 * len(METHODS) or \
           set(counts.values()) != {1}:
            raise RuntimeError(f"Incomplete tracks, groups, or model cells: {source}")
        once = [r for r in rows if r["fold"] == 0 and r["seed"] == 0 and r["method"] == "fixed_soft"]
        if sum(r["events"] for r in once) != expected_events:
            raise RuntimeError(f"Event population mismatch: {source}")
        for row in rows:
            for metric, value in row["metrics"].items():
                if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
                    raise RuntimeError(f"Metric out of range: {source} {metric}")
        rebuilt = paired_group_summary(rows, group_key)
        if rebuilt != doc["group_summary"] or \
           exploratory_secondary_summary(rows, group_key) != doc["exploratory_secondary"]:
            raise RuntimeError(f"Statistics not reproducible: {source}")
        audited[source] = {"groups": len(groups), "tracks": len(tracks),
                           "events": expected_events, "model_method_rows": len(rows),
                           "output_sha256": digest(path),
                           "adaptive_minus_fixed": rebuilt["adaptive_minus_fixed"],
                           "ci95": rebuilt["paired_group_bootstrap_ci95"]}
    result = {"status": "PASS_ONE_TIME_EXTERNAL_V2_INTEGRITY",
              "release_sha256": digest(RELEASE), "sources": audited,
              "model_predictions_rerun": False}
    out = ROOT / "outputs/stage8/experiments/locked_external_v2/verification.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
