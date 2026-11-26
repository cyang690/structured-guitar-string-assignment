"""Summarize the frozen S8-D development choice on historical GuitarSet."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluation.stage55_stats import lead_sheet_id, paired_cluster_bootstrap

BASE = ROOT / "outputs/stage8/experiments/adaptive_fusion"
ACCURACY_METRICS = ("string_accuracy", "supported_class_track_macro_f1")


def paired_lower(a, b, metric):
    clusters = defaultdict(list)
    for tid in sorted(set(a) & set(b)):
        av, bv = a[tid][metric], b[tid][metric]
        if av is not None and bv is not None:
            clusters[lead_sheet_id(tid)].append(bv - av)
    values = np.asarray([np.mean(clusters[key]) for key in sorted(clusters)])
    rng = np.random.default_rng(20261009)
    idx = rng.integers(0, len(values), size=(10000, len(values)))
    boot = values[idx].mean(1)
    return {"n_clusters": len(values), "benefit_for_a": float(values.mean()),
            "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]}


def main():
    choice = json.loads((ROOT / "configs/stage8/adaptive_selection_dev.json").read_text(encoding="utf-8"))
    selected = choice["selected_method"]
    candidate = choice["candidate_only_choice"]
    per_method = defaultdict(lambda: defaultdict(list))
    fallback = 0
    for fold in range(5):
        for seed in range(3):
            path = BASE / "historical_test" / f"fold{fold}_seed{seed}.json"
            doc = json.loads(path.read_text(encoding="utf-8"))
            if doc["selected_method"] != selected:
                raise RuntimeError("Selected method changed after test")
            fallback += doc["hard_fallback_groups"]
            for row in doc["per_track"]:
                for method, metrics in row["metrics"].items():
                    per_method[method][row["track_id"]].append(metrics)
    averaged = {}
    for method, tracks in per_method.items():
        if len(tracks) != 360 or any(len(values) != 3 for values in tracks.values()):
            raise RuntimeError(f"Incomplete seeds/tracks for {method}")
        averaged[method] = {tid: {metric: float(np.mean([row[metric] for row in values
                                                if row[metric] is not None]))
                                   if any(row[metric] is not None for row in values) else None
                                   for metric in values[0]}
                            for tid, values in tracks.items()}
    aggregate = {method: {metric: float(np.mean([row[metric] for row in tracks.values()
                              if row[metric] is not None])) for metric in next(iter(tracks.values()))}
                 for method, tracks in averaged.items()}
    comparisons = {}
    for reference in ("validation_selected_fixed_soft", "mask_only", "hard_structure"):
        comparisons[f"{candidate}_vs_{reference}"] = {
            **{metric: paired_cluster_bootstrap(averaged[candidate], averaged[reference], metric,
                  n_boot=10000, seed=20261009) for metric in ACCURACY_METRICS},
            **{metric: paired_lower(averaged[candidate], averaged[reference], metric)
               for metric in ("group_conflict_rate", "overlap_pairs_per_event")}}
    doc = {"stage": "S8-D", "status": "HISTORICAL_GUITARSET_EXPLORATORY_ONLY",
           "selection_file": "configs/stage8/adaptive_selection_dev.json",
           "selected_method": selected, "candidate_only_choice": candidate, "jobs": 15, "tracks": 360,
           "hard_fallback_groups": fallback, "aggregate_track_macro": aggregate,
           "comparisons": comparisons,
           "bootstrap": "average 3 model/gate seeds within track; resample 30 lead-sheet clusters",
           "external_validation_status": "PENDING_GUITAR_TECHS_QUALITY_GATE",
           "goat_used": False}
    path = BASE / "d_historical_test_summary.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": selected, "aggregate": aggregate,
                      "comparisons": {k: v["string_accuracy"]["benefit_cluster_mean_diff"]
                                      for k, v in comparisons.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
