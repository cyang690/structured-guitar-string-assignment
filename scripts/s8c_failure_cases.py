"""Select transparently ranked exploratory GuitarSet failure cases for C1-C4."""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/stage8/experiments"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, rows, rank_rule):
    path.write_text(json.dumps({"scope": "Previously used GuitarSet; descriptive failures only",
                                "selection_rule": rank_rule, "cases": rows[:20]},
                               ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    c1 = defaultdict(list)
    for fold in range(5):
        for seed in range(3):
            doc = read(BASE / "interventions" / f"c1_fold{fold}_seed{seed}.json")
            for row in doc["per_track"]:
                m = row["metrics"]
                c1[row["track_id"]].append(m["fixed_soft"]["string_accuracy"]
                                            - m["mask_only"]["string_accuracy"])
    rows = [{"track_id": tid, "soft_minus_mask_accuracy": sum(values) / len(values)}
            for tid, values in c1.items()]
    rows.sort(key=lambda row: (row["soft_minus_mask_accuracy"], row["track_id"]))
    save(BASE / "interventions" / "c1_failure_cases.json", rows,
         "20 most negative fixed-soft minus mask-only accuracy, model seeds averaged")

    c2 = defaultdict(list)
    for fold in range(5):
        for seed in range(3):
            doc = read(BASE / "data_efficiency" / f"fold{fold}_p10_subset0_seed{seed}_test.json")
            for row in doc["per_track"]:
                m = row["metrics"]
                c2[row["track_id"]].append(m["fixed_soft"]["string_accuracy"]
                                            - m["mask_only"]["string_accuracy"])
    rows = [{"track_id": tid, "p10_soft_minus_mask_accuracy": sum(values) / len(values)}
            for tid, values in c2.items()]
    rows.sort(key=lambda row: (row["p10_soft_minus_mask_accuracy"], row["track_id"]))
    save(BASE / "data_efficiency" / "c2_failure_cases.json", rows,
         "20 most negative 10%-subset-0 fixed-soft minus mask accuracy, model seeds averaged")

    c3 = defaultdict(list)
    for fold in range(5):
        for seed in range(3):
            doc = read(BASE / "noise_robustness" / f"c3_eval_fold{fold}_seed{seed}.json")
            by_track = defaultdict(dict)
            for row in doc["per_track"]:
                if row["input"] == "real_gaps":
                    by_track[row["track_id"]][row["method"]] = row["metrics"]["string_accuracy"]
            for tid, scores in by_track.items():
                c3[tid].append(scores["gaps_augmented"] - scores["clean_only"])
    rows = [{"track_id": tid, "augmented_minus_clean_real_gaps_accuracy": sum(values) / len(values)}
            for tid, values in c3.items()]
    rows.sort(key=lambda row: (row["augmented_minus_clean_real_gaps_accuracy"], row["track_id"]))
    save(BASE / "noise_robustness" / "c3_failure_cases.json", rows,
         "20 most negative augmented minus clean matched-note accuracy on real GAPS input")

    c4 = read(BASE / "playability_audit" / "c4_track_audit.json")
    rows = [{"track_id": row["track_id"], "soft_overlap_pairs_per_event":
             row["metrics"]["overlap_pairs_per_event"]}
            for row in c4["rows"] if row["arm"] == "evaluation_only"
            and row["method"] == "soft" and row["threshold_ms"] == 30]
    rows.sort(key=lambda row: (-row["soft_overlap_pairs_per_event"], row["track_id"]))
    save(BASE / "playability_audit" / "c4_failure_cases.json", rows,
         "20 highest duration-aware same-string overlap pairs per event in frozen soft predictions")
    print("wrote four descriptive failure-case files")


if __name__ == "__main__":
    main()
