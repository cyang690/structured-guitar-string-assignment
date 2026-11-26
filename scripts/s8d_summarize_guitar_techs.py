"""Summarize scoped Guitar-TECHS D validation without tuning on this source."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/stage8/experiments/adaptive_fusion/guitar_techs_validation"


def main():
    records = defaultdict(lambda: defaultdict(list))
    support = defaultdict(list)
    selection = json.loads((ROOT / "configs/stage8/adaptive_selection_dev.json").read_text(encoding="utf-8"))
    for fold in range(5):
        for seed in range(3):
            doc = json.loads((BASE / f"fold{fold}_seed{seed}.json").read_text(encoding="utf-8"))
            if doc["fold"] != fold or doc["seed"] != seed or doc["goat_used"] or doc["audio_e2e_evaluated"]:
                raise ValueError("Invalid scoped external result")
            if doc["selected_method"] != selection["selected_method"]:
                raise ValueError("Selection changed after external access")
            for row in doc["per_track"]:
                support[row["track_id"]].append((row["events"], row["truth_supported_by_dp"]))
                for method, metrics in row["metrics"].items():
                    records[method][row["track_id"]].append(metrics)
    if len(support) != 12 or any(len(v) != 15 for v in support.values()):
        raise ValueError("Expected 12 excerpts and 15 frozen models")
    means = {}
    per_track = {}
    metrics = ("string_accuracy", "supported_class_track_macro_f1",
               "group_conflict_rate", "overlap_pairs_per_event")
    for method, tracks in records.items():
        if len(tracks) != 12 or any(len(v) != 15 for v in tracks.values()):
            raise ValueError(f"Incomplete method {method}")
        per_track[method] = {tid: {metric: float(np.mean([r[metric] for r in rows if r[metric] is not None]))
                                   if any(r[metric] is not None for r in rows) else None
                                   for metric in metrics} for tid, rows in tracks.items()}
        means[method] = {metric: float(np.mean([v[metric] for v in per_track[method].values()
                                                if v[metric] is not None])) for metric in metrics}
    fixed = "validation_selected_fixed_soft"
    comparisons = {}
    for method in ("pure_transformer", selection["candidate_only_choice"], selection["best_full_adaptive"], "hard_structure"):
        differences = {tid: per_track[method][tid]["string_accuracy"] - per_track[fixed][tid]["string_accuracy"]
                       for tid in sorted(support)}
        comparisons[f"{method}_minus_fixed_soft"] = {
            "mean_track_accuracy_difference": float(np.mean(list(differences.values()))),
            "tracks_better": sum(v > 0 for v in differences.values()),
            "tracks_equal": sum(v == 0 for v in differences.values()),
            "tracks_worse": sum(v < 0 for v in differences.values()),
            "per_excerpt_difference": differences}
    result = {"stage": "S8-D", "status": "EXTERNAL_SYMBOLIC_VALIDATION_COMPLETE",
              "scope": "oracle per-string MIDI notes to string; no audio onset evaluation",
              "performer_groups": 1, "excerpts": 12, "models": 15,
              "events": sum(v[0][0] for v in support.values()),
              "truth_supported_events": sum(v[0][1] for v in support.values()),
              "selected_method_before_external_access": selection["selected_method"],
              "candidate_only_choice": selection["candidate_only_choice"],
              "best_full_adaptive": selection["best_full_adaptive"],
              "track_macro_mean_over_models": means,
              "accuracy_comparisons": comparisons,
              "uncertainty_limit": "Twelve excerpts from one performer; excerpt bootstrap is not an independent-performer confidence interval.",
              "goat_used": False}
    target = BASE / "summary.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "methods": means,
                      "accuracy_differences": {k: v["mean_track_accuracy_difference"]
                                               for k, v in comparisons.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
