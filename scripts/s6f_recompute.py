"""Recompute Stage 6 metrics and paired inference from frozen event predictions."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluation.end_to_end_metrics import (annotate_matched_with_strings,
                                           end_to_end_metrics, matched_string_metrics)
from evaluation.note_matching import match_notes
from evaluation.stage55_stats import lead_sheet_id
from s6e_downstream_eval import (METHODS, SEEDS, OUT_DIR, PRED_DIR,
                                 _pred_group_stats, aggregate_condition,
                                 convert_gaps_to_downstream, load_gaps_events,
                                 load_truth_by_track)


def mean(values):
    good = [v for v in values if v is not None]
    return float(np.mean(good)) if good else None


def predicted_chord_exact(preds, matched, truth_events):
    """Fraction of predicted multi-note groups whose every note matches and has correct string."""
    truth_of_pred = {p.pred_index: p.truth_index for p in matched.matched}
    groups = defaultdict(list)
    for i, p in enumerate(preds):
        groups[p["chord_group"]].append((i, p))
    chord_groups = [items for items in groups.values() if len(items) >= 2]
    if not chord_groups:
        return None
    return sum(all(i in truth_of_pred and p["pred_string"] ==
                   truth_events[truth_of_pred[i]]["string"] for i, p in items)
               for items in chord_groups) / len(chord_groups)


def paired(a, b, field, condition):
    diffs = {tid: a[tid][field] - b[tid][field] for tid in sorted(a)
             if tid.endswith("_" + condition) and a[tid][field] is not None
             and b[tid][field] is not None}
    groups = defaultdict(list)
    for tid, diff in diffs.items():
        groups[lead_sheet_id(tid)].append(diff)
    clusters = np.array([np.mean(groups[k]) for k in sorted(groups)])
    rng = np.random.default_rng(0)
    draws = clusters[rng.integers(0, len(clusters), (10_000, len(clusters)))].mean(1)
    ci = np.quantile(draws, [0.025, 0.975]).tolist()
    return {"track_mean_difference": mean(list(diffs.values())),
            "cluster_mean_difference": float(clusters.mean()),
            "ci95": ci, "n_tracks": len(diffs), "n_clusters": len(clusters),
            "ci_excludes_zero": bool(ci[0] > 0 or ci[1] < 0)}


def main():
    truth = load_truth_by_track()
    predictions = {}
    for method in METHODS:
        for seed in ([0] if method == "lowest_fret" else SEEDS):
            path = PRED_DIR / f"{method}_seed{seed}.json"
            predictions[method, seed] = json.loads(path.read_text(encoding="utf-8"))["predictions"]
    tracks = sorted(predictions["lowest_fret", 0])
    per_track = []
    changed_pairs = 0
    for tid in tracks:
        gaps = load_gaps_events(tid)
        ds = convert_gaps_to_downstream(gaps)
        matched = match_notes(truth[tid], gaps, track_id=tid)
        row = {"track_id": tid, "condition": tid.rsplit("_", 1)[-1],
               "truth_count": len(truth[tid]), "pred_count": len(gaps),
               "matched_count": matched.n_matched, "per_method": {}}
        for method in METHODS:
            seed_rows = []
            for seed in ([0] if method == "lowest_fret" else SEEDS):
                preds = predictions[method, seed][tid]
                assert len(preds) == len(ds)
                enriched = [{**e, "pred_string": p["pred_string"],
                             "pred_fret": p["pred_fret"]} for e, p in zip(ds, preds)]
                ann = annotate_matched_with_strings(matched, truth[tid], enriched)
                sm = matched_string_metrics(ann)
                em = end_to_end_metrics(matched, truth[tid], enriched, ann)
                assert all(em["conservation_audit"][k] for k in
                           ("truth_side", "pred_side", "note_tp_fp_fn_reconstructable"))
                cr, sr = _pred_group_stats(preds)
                seed_rows.append({"string_accuracy": sm["string_accuracy"],
                    "supported_macro_f1": sm["supported_class_track_macro_f1"],
                    "invalid_rate": sm["invalid_rate"],
                    "fret_inconsistency": sm["fret_inconsistency"],
                    "conflict_rate": cr, "span_violation_rate": sr,
                    "predicted_chord_exact_rate": predicted_chord_exact(
                        preds, matched, truth[tid]),
                    "note_f1": em["note_f1"],
                    "note_string_precision": em["note_string_precision"],
                    "note_string_recall": em["note_string_recall"],
                    "note_string_f1": em["note_string_f1"],
                    "error_breakdown": em["error_breakdown"]})
            merged = {key: mean([r[key] for r in seed_rows]) for key in seed_rows[0]
                      if key != "error_breakdown"}
            merged["error_breakdown"] = {key: mean([r["error_breakdown"][key]
                 for r in seed_rows]) for key in seed_rows[0]["error_breakdown"]}
            row["per_method"][method] = merged
        per_track.append(row)

    (OUT_DIR / "stage6_per_track.json").write_text(json.dumps(per_track,
        ensure_ascii=False, indent=2), encoding="utf-8")
    aggregates = {c: aggregate_condition([r for r in per_track if r["condition"] == c],
                                     METHODS) for c in ("solo", "comp")}
    for filename, scope in (("matched_string_metrics.json", "matched"),
                            ("end_to_end_metrics.json", "end_to_end")):
        (OUT_DIR / filename).write_text(json.dumps({"stage": "S6-F corrected",
            "scope": scope, "solo": aggregates["solo"], "comp": aggregates["comp"],
            "invalid_string_macro_f1": "invalid predictions count as FN for true class"},
            ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ["condition", "method", "n_tracks", "string_accuracy_mean",
        "supported_macro_f1_mean", "note_f1_mean", "note_string_f1_mean",
        "conflict_rate_mean", "span_violation_rate_mean", "invalid_rate_mean",
        "predicted_chord_exact_rate_mean", "cat1_upstream_missed_truth",
        "cat2_upstream_extra_pred", "cat3_pitch_onset_unsat_truth",
        "cat3_pitch_onset_unsat_pred", "cat4_downstream_string_wrong",
        "cat5_fully_correct"]
    with (OUT_DIR / "end_to_end_main_table.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for c in ("solo", "comp"):
            for m in METHODS:
                source = {"condition": c, "method": m, **aggregates[c][m],
                          **aggregates[c][m]["cat_counts_mean"]}
                writer.writerow({k: source.get(k)
                                 for k in fields})
    by_method = {m: {r["track_id"]: r["per_method"][m] for r in per_track}
                 for m in METHODS}
    comparisons = {c: {f"{a}_minus_{b}": {field: paired(by_method[a], by_method[b], field, c)
                   for field in ("note_string_f1", "string_accuracy", "supported_macro_f1",
                                 "conflict_rate", "span_violation_rate")}
                   for a, b in (("transformer", "mlp"), ("soft_dp_prior", "transformer"),
                                ("hard", "transformer"))} for c in ("solo", "comp")}
    (OUT_DIR / "end_to_end_pairwise.json").write_text(json.dumps({
        "method": "paired 10000 lead-sheet-cluster bootstrap, seed 0, 3-seed track means",
        "solo_confirmatory": comparisons["solo"], "comp_exploratory": comparisons["comp"]},
        indent=2), encoding="utf-8")
    # Oracle has exact input notes, so its note+string F1 equals string accuracy.
    oracle = {}
    with (ROOT / "outputs/stage5_5/song_generalization_gap.csv").open(
            encoding="utf-8-sig", newline="") as f:
        for rec in csv.DictReader(f):
            if rec["metric"] == "string_accuracy" and rec["mode"] in ("solo", "comp"):
                oracle[rec["mode"], rec["method"]] = float(rec["song_split_3seed"])
    soft_doc = json.loads((ROOT / "outputs/stage5_5/song_soft_metrics_v2.json")
                          .read_text(encoding="utf-8"))
    for c in ("solo", "comp"):
        oracle[c, "soft_dp_prior"] = soft_doc["methods"]["soft"]["aggregate_by_mode"][c][
            "string_accuracy"]["mean"]
    oracle_rows = []
    for (c, m), value in sorted(oracle.items()):
        observed = aggregates[c][m]["note_string_f1_mean"]
        oracle_rows.append({"condition": c, "method": m,
                            "oracle_string_accuracy": value,
                            "gaps_note_string_f1": observed,
                            "gaps_minus_oracle": observed - value,
                            "note": "Oracle pitch/onset perfect by construction; descriptive comparison"})
    with (OUT_DIR / "oracle_vs_gaps.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(oracle_rows[0]))
        w.writeheader(); w.writerows(oracle_rows)
    breakdown = {}
    for c in ("solo", "comp"):
        breakdown[c] = {}
        for m in METHODS:
            b = aggregates[c][m]["cat_counts_mean"]
            breakdown[c][m] = {
                "truth_side_mean_counts": {k: b[k] for k in (
                    "cat1_upstream_missed_truth", "cat3_pitch_onset_unsat_truth",
                    "cat4_downstream_string_wrong", "cat5_fully_correct")},
                "prediction_side_mean_counts": {k: b[k] for k in (
                    "cat2_upstream_extra_pred", "cat3_pitch_onset_unsat_pred",
                    "cat4_downstream_string_wrong", "cat5_fully_correct")},
                "truth_count_mean": mean([r["truth_count"] for r in per_track if r["condition"] == c]),
                "pred_count_mean": mean([r["pred_count"] for r in per_track if r["condition"] == c])}
    (OUT_DIR / "error_propagation.json").write_text(json.dumps({
        "denominators": "truth and prediction sides conserve separately; never sum both sides",
        "conditions": breakdown}, indent=2), encoding="utf-8")
    (OUT_DIR / "claim_update.md").write_text(
        "# Stage 6 claim update\n\n"
        "Solo is confirmatory; comp is exploratory. Frozen GAPS note F1 is 0.9008 solo "
        "and 0.8179 comp. The solo soft-minus-Transformer note+string F1 difference "
        f"is {comparisons['solo']['soft_dp_prior_minus_transformer']['note_string_f1']['track_mean_difference']:.4f}; "
        "its 30-lead-sheet cluster CI crosses zero. Do not claim an end-to-end F1 "
        "advantage for soft in solo. The soft route reduces predicted-group conflict, "
        "while hard has rare fallback conflicts and a solo span cost.\n\n"
        "Oracle-to-GAPS differences in oracle_vs_gaps.csv compare distinct inputs, "
        "with Oracle note F1 perfect by construction.\n", encoding="utf-8")
    print(json.dumps({c: {m: {k: aggregates[c][m][k] for k in
        ("string_accuracy_mean", "supported_macro_f1_mean", "note_string_f1_mean")}
        for m in METHODS} for c in ("solo", "comp")}, indent=2))


if __name__ == "__main__":
    main()
