"""Freeze a single S8-D development choice from outer validation only."""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/stage8/experiments/adaptive_fusion/validation"
OUT = ROOT / "configs/stage8/adaptive_selection_dev.json"


def main():
    per_method = defaultdict(lambda: defaultdict(list))
    for fold in range(5):
        for seed in range(3):
            doc = json.loads((BASE / f"fold{fold}_seed{seed}_candidate_scores.json").read_text(encoding="utf-8"))
            if doc["fold"] != fold or doc["seed"] != seed:
                raise RuntimeError("Wrong fold/seed candidate file")
            for row in doc["per_track"]:
                for method, metrics in row["metrics"].items():
                    # Outer validation folds may reuse a track; each fold is a
                    # distinct development evaluation unit with three seeds.
                    per_method[method][(fold, row["track_id"])].append(metrics)
    aggregates = {}
    for method, tracks in per_method.items():
        counts = [len(values) for values in tracks.values()]
        if not counts or any(count != 3 for count in counts):
            raise RuntimeError(f"Expected 3 backbone/gate seeds per validation track: {method}")
        aggregates[method] = {metric: sum(sum(row[metric] for row in values
                                if row[metric] is not None) / sum(row[metric] is not None for row in values)
                                for values in tracks.values() if any(row[metric] is not None for row in values)) /
                                sum(any(row[metric] is not None for row in values) for values in tracks.values())
                              for metric in ("string_accuracy", "supported_class_track_macro_f1",
                                             "group_conflict_rate", "overlap_pairs_per_event")}
    candidates = {name: score for name, score in aggregates.items()
                  if name.startswith(("adaptive_full_", "adaptive_structure_",
                                      "global_lambda_", "simple_rule_"))}
    simplicity = {"simple_rule": 0, "global_lambda": 1,
                  "adaptive_structure": 2, "adaptive_full": 3}
    ranked = sorted(candidates, key=lambda name: (
        -candidates[name]["supported_class_track_macro_f1"],
        -candidates[name]["string_accuracy"],
        next(v for k, v in simplicity.items() if name.startswith(k)), name))
    best = ranked[0]
    # A simpler model within 0.001 F1 and 0.001 accuracy is preferred.
    selected = min((name for name in ranked
                    if candidates[best]["supported_class_track_macro_f1"] -
                       candidates[name]["supported_class_track_macro_f1"] <= .001
                    and candidates[best]["string_accuracy"] -
                        candidates[name]["string_accuracy"] <= .001),
                   key=lambda name: (next(v for k, v in simplicity.items() if name.startswith(k)), name))
    fixed = aggregates["validation_selected_fixed_soft"]
    adaptive = max((name for name in candidates if name.startswith("adaptive_full_")),
                   key=lambda name: candidates[name]["supported_class_track_macro_f1"])
    a = candidates[adaptive]
    accuracy_diff = a["string_accuracy"] - fixed["string_accuracy"]
    conflict_reduction = ((fixed["group_conflict_rate"] - a["group_conflict_rate"]) /
                          fixed["group_conflict_rate"] if fixed["group_conflict_rate"] else None)
    engineering_gate = accuracy_diff >= .01 or (accuracy_diff >= -.005 and
        conflict_reduction is not None and conflict_reduction >= .2)
    if not engineering_gate or (fixed['supported_class_track_macro_f1'] >= candidates[selected]['supported_class_track_macro_f1']
                                and fixed['string_accuracy'] >= candidates[selected]['string_accuracy']):
        selected = 'validation_selected_fixed_soft'
    result = {"stage": "S8-D", "status": "GUITARSET_DEVELOPMENT_CHOICE_ONLY",
              "selected_method": selected, "selection_partition": "GuitarSet outer validation folds only",
              "candidate_budget": sorted(candidates), "all_validation_aggregates": aggregates,
              "selection_rule": "maximize supported-class track-macro F1, then accuracy; prefer simpler within 0.001 both",
              "best_full_adaptive": adaptive,
              "candidate_only_choice": ranked[0],
              "best_full_adaptive_minus_historical_fixed_accuracy": accuracy_diff,
              "best_full_adaptive_relative_conflict_reduction": conflict_reduction,
              "full_adaptive_passes_predeclared_engineering_gate": engineering_gate,
              "external_validation_status": "GUITAR_TECHS_NOT_QUALITY_GATE_APPROVED",
              "goat_used": False,
              "warning": "Historical fixed soft was also selected on GuitarSet validation; compare descriptively. Do not call this an external frozen configuration until Guitar-TECHS validation is approved"}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected_method": selected, "best_full_adaptive": adaptive,
                      "engineering_gate": engineering_gate,
                      "fixed": fixed, "selected": aggregates[selected]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
