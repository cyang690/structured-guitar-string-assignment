"""Paired lead-sheet bootstrap for frozen C4 soft versus neural predictions."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluation.stage55_stats import lead_sheet_id

OUT = ROOT / "outputs/stage8/experiments/playability_audit"


def paired_lower_is_better(a, b, metric):
    grouped = defaultdict(list)
    for tid in sorted(set(a) & set(b)):
        if a[tid][metric] is not None and b[tid][metric] is not None:
            grouped[lead_sheet_id(tid)].append(b[tid][metric] - a[tid][metric])
    clusters = np.asarray([np.mean(grouped[k]) for k in sorted(grouped)])
    rng = np.random.default_rng(20261009)
    idx = rng.integers(0, len(clusters), size=(10000, len(clusters)))
    boots = clusters[idx].mean(axis=1)
    return {"comparison": "neural_minus_soft; positive favors soft",
            "n_tracks": sum(map(len, grouped.values())), "n_lead_sheet_clusters": len(clusters),
            "cluster_mean_benefit": float(clusters.mean()),
            "cluster_bootstrap_ci95": [float(np.quantile(boots, .025)),
                                       float(np.quantile(boots, .975))]}


def main():
    doc = json.loads((OUT / "c4_track_audit.json").read_text(encoding="utf-8"))
    if doc["tracks"] != 360:
        raise RuntimeError("Full C4 audit required")
    comparisons = {}
    for arm, threshold in (("historical_30ms", 30), ("evaluation_only", 20),
                           ("evaluation_only", 30), ("evaluation_only", 50)):
        a = {r["track_id"]: r["metrics"] for r in doc["rows"]
             if r["arm"] == arm and r["method"] == "soft"
             and r["threshold_ms"] == threshold}
        b = {r["track_id"]: r["metrics"] for r in doc["rows"]
             if r["arm"] == arm and r["method"] == "transformer"
             and r["threshold_ms"] == threshold}
        comparisons[f"soft_minus_neural_{arm}_{threshold}ms"] = {
            metric: paired_lower_is_better(a, b, metric)
            for metric in a[next(iter(a))]}
    path = OUT / "c4_paired_summary.json"
    path.write_text(json.dumps({"scope": "GuitarSet seed-0 frozen predictions, exploratory",
        "bootstrap": "lead-sheet cluster, paired 10000 resamples",
        "warning": "Metrics are operational proxies, not human ergonomic ratings",
        "comparisons": comparisons}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
