"""Data-efficiency contrasts with track-level seed averaging and lead-sheet CI."""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluation.stage55_stats import paired_cluster_bootstrap

OUT = ROOT / "outputs/stage8/experiments/data_efficiency"
METRICS = ("string_accuracy", "supported_class_track_macro_f1")


def load_condition(percent, subset):
    data = defaultdict(lambda: defaultdict(list))
    training_counts = []
    for fold in range(5):
        for seed in range(3):
            path = OUT / f"fold{fold}_p{percent}_subset{subset}_seed{seed}_test.json"
            if not path.exists():
                raise RuntimeError(f"Missing {path}")
            doc = json.loads(path.read_text(encoding="utf-8"))
            if doc["percent"] != percent or doc["subset_seed"] != subset:
                raise RuntimeError(f"Wrong condition {path}")
            training_counts.append((fold, seed, doc["train_track_count"], doc["train_event_count"]))
            for row in doc["per_track"]:
                for method, metrics in row["metrics"].items():
                    data[method][row["track_id"]].append(metrics)
    averaged = {}
    for method, tracks in data.items():
        if len(tracks) != 360 or any(len(values) != 3 for values in tracks.values()):
            raise RuntimeError("Expected 360 tracks with 3 seeds")
        averaged[method] = {tid: {m: sum(x[m] for x in values if x[m] is not None)
                                   / sum(x[m] is not None for x in values)
                                   if any(x[m] is not None for x in values) else None
                                   for m in METRICS} for tid, values in tracks.items()}
    return averaged, training_counts


def main():
    conditions = [(10, 0), (25, 0), (50, 0), (100, 0), (10, 1), (10, 2)]
    loaded = {f"p{p}_subset{s}": load_condition(p, s) for p, s in conditions}
    gains = {}
    aggregates = {}
    for name, (methods, counts) in loaded.items():
        gains[name] = {m: paired_cluster_bootstrap(methods["fixed_soft"],
                      methods["mask_only"], m, n_boot=10000, seed=20261009)
                       for m in METRICS}
        aggregates[name] = {method: {m: sum(row[m] for row in tracks.values() if row[m] is not None)
                                      / sum(row[m] is not None for row in tracks.values())
                                      for m in METRICS}
                            for method, tracks in methods.items()}
    # Low-minus-high is paired at the 30 lead-sheet cluster level, not independent CI subtraction.
    low = loaded["p10_subset0"][0]
    high = loaded["p100_subset0"][0]
    contrast = {}
    for metric in METRICS:
        low_gain = {tid: {metric: low["fixed_soft"][tid][metric] - low["mask_only"][tid][metric]}
                    for tid in low["fixed_soft"]}
        high_gain = {tid: {metric: high["fixed_soft"][tid][metric] - high["mask_only"][tid][metric]}
                     for tid in high["fixed_soft"]}
        contrast[metric] = paired_cluster_bootstrap(low_gain, high_gain, metric,
                                                     n_boot=10000, seed=20261009)
    result = {"stage": "S8-C2", "scope": "Previously used GuitarSet song split; exploratory",
              "conditions": conditions, "training_counts": {name: rows for name, (_, rows) in loaded.items()},
              "aggregate_track_macro": aggregates, "soft_minus_mask": gains,
              "predefined_low_10_minus_high_100_soft_gain": contrast,
              "subset_stability": "10% subset seeds 0,1,2 reported separately; 100% identical population",
              "external_efficiency_claim": "DEFERRED_UNTIL_LOCKED_EXTERNAL_TEST"}
    path = OUT / "c2_summary.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(path), "contrast": contrast}, ensure_ascii=False))


if __name__ == "__main__":
    main()
