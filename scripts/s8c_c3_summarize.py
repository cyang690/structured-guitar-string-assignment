"""Clustered paired summary of C3 clean and real-GAPS robustness."""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluation.stage55_stats import paired_cluster_bootstrap

OUT = ROOT / "outputs/stage8/experiments/noise_robustness"
METRICS = ("string_accuracy", "supported_class_track_macro_f1")


def main():
    gathered = defaultdict(lambda: defaultdict(list))
    gaps_counts = {}
    for fold in range(5):
        for seed in range(3):
            path = OUT / f"c3_eval_fold{fold}_seed{seed}.json"
            if not path.exists():
                raise RuntimeError(f"Missing {path}")
            doc = json.loads(path.read_text(encoding="utf-8"))
            for row in doc["per_track"]:
                key = (row["input"], row["method"])
                gathered[key][row["track_id"]].append(row["metrics"])
                if row["input"] == "real_gaps":
                    gaps_counts[row["track_id"]] = row["gaps_counts"]
    averaged = {}
    aggregate = {}
    for key, tracks in gathered.items():
        if len(tracks) != 360 or any(len(rows) != 3 for rows in tracks.values()):
            raise RuntimeError(f"Incomplete tracks/seeds: {key}")
        averaged[key] = {tid: {metric: sum(row[metric] for row in rows if row[metric] is not None)
                                 / sum(row[metric] is not None for row in rows)
                                 if any(row[metric] is not None for row in rows) else None
                               for metric in METRICS} for tid, rows in tracks.items()}
        aggregate[f"{key[0]}__{key[1]}"] = {
            metric: sum(row[metric] for row in averaged[key].values() if row[metric] is not None)
                    / sum(row[metric] is not None for row in averaged[key].values())
            for metric in METRICS}
    inputs = sorted({key[0] for key in averaged})
    comparisons = {}
    for input_name in inputs:
        comparisons[f"augmented_minus_clean__{input_name}"] = {
            metric: paired_cluster_bootstrap(averaged[(input_name, "gaps_augmented")],
                averaged[(input_name, "clean_only")], metric, n_boot=10000, seed=20261009)
            for metric in METRICS}
    for method in ("clean_only", "gaps_augmented"):
        comparisons[f"real_gaps_minus_oracle_matched__{method}"] = {
            metric: paired_cluster_bootstrap(averaged[("real_gaps", method)],
                averaged[("oracle_matched", method)], metric, n_boot=10000, seed=20261009)
            for metric in METRICS}
    counts = {name: sum(row[name] for row in gaps_counts.values())
              for name in ("truth", "raw_gaps", "kept_gaps", "matched", "unlabeled_inserted",
                           "excluded_unplayable_pitch", "missed_truth")}
    doc = {"stage": "S8-C3", "scope": "Historical GuitarSet, not external confirmation",
           "jobs": 15, "tracks": 360, "matched_scoring_counts": counts,
           "aggregate_track_macro": aggregate, "comparisons": comparisons,
           "bootstrap": "3 model seeds averaged per track; 30 lead-sheet cluster paired resamples",
           "caveat": "GAPS matched-note accuracy is conditional on a note being matched; miss/extra counts separately reported"}
    path = OUT / "c3_summary.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
