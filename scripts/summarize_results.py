"""Recompute paper summaries from frozen scores or a fresh GuitarSet evaluation."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.statistics import lead_sheet_id, paired_cluster_bootstrap

FROZEN = ROOT / "results/frozen"
PAPER_METRICS = ("string_accuracy", "supported_class_track_macro_f1",
                 "chord_exact_acc", "conflict_rate", "span_violation_rate")
ACCURACY = PAPER_METRICS[0]


def read_csv(filename):
    with (FROZEN / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def seed_means(rows, metrics):
    by_method = defaultdict(lambda: defaultdict(list))
    seen = set()
    for row in rows:
        key = (row["method"], row["track"], row["seed"])
        if key in seen:
            raise ValueError(f"Duplicate score: {key}")
        seen.add(key)
        by_method[row["method"]][row["track"]].append(row)
    return {
        method: {track: {
            metric: mean(values) if (values := [float(r[metric]) for r in scores
                                               if r.get(metric) not in (None, "")]) else None
            for metric in metrics}
            for track, scores in tracks.items()}
        for method, tracks in by_method.items()
    }


def aggregate(tracks, metrics):
    return {metric: mean(values) if (values := [row[metric] for row in tracks.values()
                                               if row[metric] is not None]) else None
            for metric in metrics}


def contrasts(methods, pairs, metrics, seed):
    return {
        f"{a}_minus_{b}": {
            metric: paired_cluster_bootstrap(methods[a], methods[b], metric, seed=seed)
            for metric in metrics}
        for a, b in pairs if a in methods and b in methods
    }


def bootstrap(values, seed):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(values), (10_000, len(values)))].mean(axis=1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def external_summary():
    rows = read_csv("external_work_metrics.csv")
    result = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        groups = sorted((r for r in rows if r["dataset"] == dataset), key=lambda r: int(r["group"]))
        scores = {method: [float(r[method]) for r in groups]
                  for method in ("transformer", "fixed_soft", "adaptive")}
        differences = [a - b for a, b in zip(scores["adaptive"], scores["fixed_soft"], strict=True)]
        result[dataset] = {"groups": len(groups), "means": {k: mean(v) for k, v in scores.items()},
                           "adaptive_minus_fixed": mean(differences),
                           "ci95": bootstrap(differences, 20260928)}
    return result


def audio_summary():
    rows = read_csv("audio_track_metrics.csv")
    metrics = ("note_f1", "string_accuracy", "note_string_f1")
    result = {}
    for condition in ("solo", "comp"):
        methods = seed_means(({**r, "seed": 0} for r in rows if r["condition"] == condition), metrics)
        fixed, neural = methods["fixed_soft"], methods["transformer"]
        grouped = defaultdict(list)
        for tid in sorted(fixed):
            diff = fixed[tid]["note_string_f1"] - neural[tid]["note_string_f1"]
            grouped[lead_sheet_id(tid)].append(diff)
        result[condition] = {
            "means": {k: aggregate(v, metrics) for k, v in methods.items()},
            "note_string_f1_gain": mean(diff for group in grouped.values() for diff in group),
            "ci95": bootstrap([mean(grouped[k]) for k in sorted(grouped)], 0),
        }
    return result


def budget_summary():
    rows = read_csv("training_budgets.csv")
    conditions = sorted({r["condition"] for r in rows})
    result = {}
    gains = {}
    for condition in conditions:
        methods = seed_means((row for row in rows if row["condition"] == condition), PAPER_METRICS[:2])
        result[condition] = {
            "means": {name: aggregate(tracks, PAPER_METRICS[:2]) for name, tracks in methods.items()},
            "contrasts": contrasts(methods, [("fixed_soft", "mask_only")], PAPER_METRICS[:2], 20261009),
        }
        gains[condition] = {tid: {ACCURACY: row[ACCURACY] - methods["mask_only"][tid][ACCURACY]}
                            for tid, row in methods["fixed_soft"].items()}
    return {"conditions": result, "10pct_minus_100pct": paired_cluster_bootstrap(
        gains["10pct_subset0"], gains["100pct_subset0"], ACCURACY, seed=20261009)}


def frozen_summary():
    metrics = PAPER_METRICS[:2]
    benchmark = seed_means(read_csv("guitarset_track_metrics.csv"), PAPER_METRICS)
    costs = seed_means(read_csv("cost_interventions.csv"), metrics)
    terms = seed_means(read_csv("cost_terms.csv"), metrics)
    benchmark_means = {name: aggregate(tracks, PAPER_METRICS) for name, tracks in benchmark.items()}
    for row in read_csv("guitarset_benchmark.csv"):
        for metric in PAPER_METRICS:
            if not np.isclose(benchmark_means[row["method"]][metric], float(row[metric]),
                              rtol=0, atol=1e-10):
                raise ValueError(f"Reference benchmark mismatch: {row['method']} {metric}")
    return {
        "guitarset_benchmark": benchmark_means,
        "guitarset_contrasts": contrasts(benchmark, [("fixed_soft", "transformer"),
                                                     ("transformer", "event_mlp"),
                                                     ("hard_structure", "transformer")],
                                        PAPER_METRICS, 0),
        "cost_interventions": {
            "means": {k: aggregate(v, metrics) for k, v in costs.items()},
            "contrasts": contrasts(costs, [("fixed_soft", m) for m in costs if m != "fixed_soft"],
                                   metrics, 20261009),
        },
        "cost_term_ablation": {
            "means": {k: aggregate(v, metrics) for k, v in terms.items()},
            "contrasts": contrasts(terms, [("fixed_soft", m) for m in terms if m != "fixed_soft"],
                                   metrics, 20261009),
        },
        "training_budget": budget_summary(),
        "external_annotated_notes": external_summary(),
        "guitarset_audio": audio_summary(),
    }


def fresh_summary(path):
    jobs, methods = load_evaluation(path)
    return {
        "means": {name: aggregate(tracks, PAPER_METRICS) for name, tracks in methods.items()},
        "contrasts": contrasts(methods, [("fixed_soft", "transformer"),
                                       ("transformer", "event_mlp"),
                                       ("hard_structure", "transformer")], PAPER_METRICS, 0),
        "cost_contrasts": contrasts(methods, [("fixed_soft", name) for name in methods
                                            if name != "fixed_soft"], PAPER_METRICS, 20261009),
        "folds": sorted({r["fold"] for r in jobs}),
        "seeds": sorted({r["seed"] for r in jobs}),
    }


def load_evaluation(path):
    jobs = json.loads(path.read_text(encoding="utf-8"))
    rows = ({**record, **scores, "method": method}
            for record in jobs for method, scores in record["metrics"].items())
    return jobs, seed_means(rows, PAPER_METRICS)


def fresh_budget_contrast(low_path, full_path):
    low_jobs, low = load_evaluation(low_path)
    full_jobs, full = load_evaluation(full_path)
    population = lambda jobs: {(r["track"], r["fold"], r["seed"]) for r in jobs}
    if population(low_jobs) != population(full_jobs):
        raise ValueError("Training-budget files must cover the same tracks, folds and seeds")
    gains = [
        {tid: {ACCURACY: row[ACCURACY] - methods["mask_only"][tid][ACCURACY]}
         for tid, row in methods["fixed_soft"].items()}
        for methods in (low, full)
    ]
    return paired_cluster_bootstrap(*gains, ACCURACY, seed=20261009)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Scores written by evaluate_guitarset.py")
    source.add_argument("--budget", type=Path, nargs=2, metavar=("LOW", "FULL"),
                        help="Compute a paired cost-gain contrast for two evaluation files")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.budget:
        result = fresh_budget_contrast(*args.budget)
    elif args.input:
        result = fresh_summary(args.input)
    else:
        result = frozen_summary()
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
