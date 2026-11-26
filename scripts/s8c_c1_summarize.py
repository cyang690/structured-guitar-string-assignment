"""Summarize the 15 frozen S8-C1 runs using lead-sheet paired bootstrap."""
import json
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluation.stage55_stats import paired_cluster_bootstrap

BASE = ROOT / "outputs/stage8/experiments/interventions"
METRICS = ("string_accuracy", "supported_class_track_macro_f1")


def main():
    runs = []
    for fold in range(5):
        for seed in range(3):
            path = BASE / f"c1_fold{fold}_seed{seed}.json"
            if not path.is_file():
                raise RuntimeError(f"Missing run: {path}")
            row = json.loads(path.read_text(encoding="utf-8"))
            if row["fold"] != fold or row["training_seed"] != seed:
                raise RuntimeError(f"Wrong fold/seed in {path}")
            runs.append(row)
    first_hashes = {key: value for key, value in runs[0]["source_hashes"].items()
                    if key in ("events", "split", "selected_params")}
    if any(any(run["source_hashes"][key] != value for key, value in first_hashes.items())
           for run in runs):
        raise RuntimeError("Source hashes disagree across runs")
    by_method = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)
    for run in runs:
        for row in run["per_track"]:
            tid = row["track_id"]
            counts[tid] += 1
            for method, metrics in row["metrics"].items():
                by_method[method][tid].append(metrics)
    if len(counts) != 360 or any(count != 3 for count in counts.values()):
        raise RuntimeError("Expected 360 tracks, each evaluated at 3 training seeds")
    averaged = {
        method: {tid: {metric: sum(row[metric] for row in values if row[metric] is not None)
                        / sum(row[metric] is not None for row in values)
                        if any(row[metric] is not None for row in values) else None
                        for metric in METRICS}
                 for tid, values in tracks.items()}
        for method, tracks in by_method.items()
    }
    comparisons = {}
    for method, reference in (("fixed_soft", "mask_only"),
                              ("cost_half", "fixed_soft"),
                              ("cost_double", "fixed_soft"),
                              ("fixed_soft", "random_cost_0"),
                              ("fixed_soft", "random_cost_1"),
                              ("fixed_soft", "random_cost_2"),
                              ("fixed_soft", "noise_25"),
                              ("fixed_soft", "noise_50"),
                              ("fixed_soft", "noise_75"),
                              ("hard_structure", "mask_only"),
                              ("fixed_soft", "hard_structure")):
        comparisons[f"{method}_minus_{reference}"] = {
            metric: paired_cluster_bootstrap(averaged[method], averaged[reference], metric,
                                             n_boot=10000, seed=20261009)
            for metric in METRICS}
    result = {
        "stage": "S8-C1", "status": "COMPLETE_EXPLORATORY_GUITARSET",
        "scope": "Previously used GuitarSet song-split folds; no new independent test",
        "jobs": len(runs), "tracks": len(counts),
        "total_event_inferences": sum(run["events"] for run in runs),
        "hard_structure_fallback_groups": sum(run["hard_structure_fallback_groups"] for run in runs),
        "train_seed_aggregation": "mean the 3 model seeds within each track before inference",
        "bootstrap_unit": "lead-sheet cluster, 10000 paired resamples",
        "source_hashes": first_hashes,
        "aggregate_track_macro": {
            method: {metric: sum(row[metric] for row in tracks.values() if row[metric] is not None)
                     / sum(row[metric] is not None for row in tracks.values())
                     for metric in METRICS}
            for method, tracks in averaged.items()},
        "comparisons": comparisons,
        "interpretation_limit": "Inference-time intervention on frozen models; does not show DP knowledge learned during training",
    }
    path = BASE / "c1_full_summary.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "comparisons"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
