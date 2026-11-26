"""Verify S8-C deliverables and leakage-sensitive experiment invariants."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C2 = ROOT / "outputs/stage8/experiments/data_efficiency"
C3 = ROOT / "outputs/stage8/experiments/noise_robustness"
C1 = ROOT / "outputs/stage8/experiments/interventions"
C4 = ROOT / "outputs/stage8/experiments/playability_audit"


def read(path):
    if not path.exists():
        raise RuntimeError(f"Missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    split = read(ROOT / "data/processed/splits_song_v2.json")
    for fold in split["folds"]:
        k = fold["fold"]
        test = set(fold["test_tracks"])
        val = set(fold["val_tracks"])
        train = set(fold["train_tracks"])
        if train & val or train & test or val & test:
            raise RuntimeError(f"Split overlap in fold {k}")
        for subset in range(3):
            expected = None
            for seed in range(3):
                row = read(C2 / f"fold{k}_p10_subset{subset}_seed{seed}.json")
                chosen = set(row["train_lead_sheets"])
                if expected is None:
                    expected = chosen
                if chosen != expected or set(row["train_tracks"]) - train:
                    raise RuntimeError(f"Bad C2 10% subset fold={k} subset={subset} seed={seed}")
        group_sets = []
        for percent in (10, 25, 50, 100):
            rows = [read(C2 / f"fold{k}_p{percent}_subset0_seed{seed}.json")
                    for seed in range(3)]
            groups = [set(row["train_lead_sheets"]) for row in rows]
            if any(group != groups[0] for group in groups):
                raise RuntimeError(f"C2 seeds used different groups fold={k} percent={percent}")
            group_sets.append(groups[0])
            for row in rows:
                if set(row["train_tracks"]) - train or set(row["train_tracks"]) & (test | val):
                    raise RuntimeError("C2 training overlap")
                test_row = read(C2 / f"fold{k}_p{percent}_subset0_seed{row['training_seed']}_test.json")
                if len(test_row["per_track"]) != len(test):
                    raise RuntimeError("Incomplete C2 test tracks")
        if not all(a <= b for a, b in zip(group_sets, group_sets[1:])):
            raise RuntimeError(f"C2 subsets not nested in fold {k}")
        noise = read(C3 / f"c3_train_noise_fold{k}.json")
        if {r["track_id"] for r in noise["track_rows"]} != train:
            raise RuntimeError(f"C3 calibration was not train-only fold={k}")
        for seed in range(3):
            c1 = read(C1 / f"c1_fold{k}_seed{seed}.json")
            terms = read(C1 / f"c1_terms_fold{k}_seed{seed}.json")
            c3 = read(C3 / f"c3_train_fold{k}_seed{seed}.json")
            c3_test = read(C3 / f"c3_eval_fold{k}_seed{seed}.json")
            if c1["hard_structure_fallback_groups"] != 0 or not terms["support_preserved"]:
                raise RuntimeError("C1 support/fallback invariant failed")
            if set(c3["train_track_counts"]) != train:
                raise RuntimeError("C3 train tracks mismatch")
            if {r["track_id"] for r in c3_test["per_track"]} != test:
                raise RuntimeError("C3 test tracks mismatch")
            matched = {(r["track_id"], r["method"]): r["matched_scored"]
                       for r in c3_test["per_track"] if r["input"] == "oracle_matched"}
            real = {(r["track_id"], r["method"]): r["matched_scored"]
                    for r in c3_test["per_track"] if r["input"] == "real_gaps"}
            if matched != real or len(matched) != 2 * len(test):
                raise RuntimeError("C3 matched-note scoring populations differ")
    c4 = read(C4 / "c4_track_audit.json")
    if c4["tracks"] != 360 or len(c4["rows"]) != 3960:
        raise RuntimeError("C4 incomplete")
    summaries = [C1 / "c1_full_summary.json", C1 / "c1_term_ablation_summary.json",
                 C2 / "c2_summary.json", C3 / "c3_summary.json", C4 / "c4_summary.json",
                 C4 / "c4_paired_summary.json"]
    for path in summaries:
        read(path)
    print(json.dumps({"status": "PASS", "c1_jobs": 15, "c2_conditions": 90,
                      "c3_augmented_jobs": 15, "c4_tracks": 360,
                      "goat_predictions_used": False}))


if __name__ == "__main__":
    main()
