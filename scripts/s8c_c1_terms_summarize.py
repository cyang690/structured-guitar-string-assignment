"""Lead-sheet clustered summary of the fixed-weight C1 DP term ablations."""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluation.stage55_stats import paired_cluster_bootstrap

OUT = ROOT / "outputs/stage8/experiments/interventions"
METRICS = ("string_accuracy", "supported_class_track_macro_f1")


def main():
    per_method = defaultdict(lambda: defaultdict(list))
    for fold in range(5):
        for seed in range(3):
            path = OUT / f"c1_terms_fold{fold}_seed{seed}.json"
            if not path.exists():
                raise RuntimeError(f"Missing {path}")
            doc = json.loads(path.read_text(encoding="utf-8"))
            if not doc["support_preserved"]:
                raise RuntimeError(f"Support changed {path}")
            for row in doc["per_track"]:
                for method, metrics in row["metrics"].items():
                    per_method[method][row["track_id"]].append(metrics)
    averaged = {}
    for method, tracks in per_method.items():
        if len(tracks) != 360 or any(len(values) != 3 for values in tracks.values()):
            raise RuntimeError(f"Incomplete tracks/seeds for {method}")
        averaged[method] = {tid: {metric: sum(x[metric] for x in rows if x[metric] is not None)
                                             / sum(x[metric] is not None for x in rows)
                                    if any(x[metric] is not None for x in rows) else None
                                    for metric in METRICS}
                            for tid, rows in tracks.items()}
    comparisons = {name: {metric: paired_cluster_bootstrap(
        averaged["fixed_soft"], averaged[name], metric, n_boot=10000, seed=20261009)
        for metric in METRICS} for name in ("no_span", "no_high", "no_open", "no_motion")}
    summary = {"stage": "S8-C1-TERMS", "scope": "Previously used GuitarSet; exploratory mechanism evidence",
               "jobs": 15, "tracks": 360, "support_preserved": True,
               "comparison_direction": "fixed_soft_minus_ablated_term",
               "aggregate_track_macro": {method: {metric: sum(row[metric] for row in tracks.values()
                       if row[metric] is not None) / sum(row[metric] is not None for row in tracks.values())
                       for metric in METRICS} for method, tracks in averaged.items()},
               "comparisons": comparisons}
    path = OUT / "c1_term_ablation_summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(path), "aggregate": summary["aggregate_track_macro"],
                      "comparisons": comparisons}, ensure_ascii=False))


if __name__ == "__main__":
    main()
