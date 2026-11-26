"""Stage 6.5 fixed-population descriptive comparisons and mechanism cases."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from baselines.legal_strings import legal_strings
from evaluation.end_to_end_metrics import matched_string_metrics
from evaluation.per_track import OPEN_PITCH
from evaluation.stage55_stats import lead_sheet_id
from s6e_downstream_eval import (build_fold_of_track, convert_gaps_to_downstream,
                                 load_gaps_events, load_truth_by_track)
from s65_conditions import build_conditions
from s65i_run import CONDITIONS, OUT, SEEDS

METHODS = ("transformer", "soft_dp_prior")


def mean(values):
    vals = [x for x in values if x is not None]
    return float(np.mean(vals)) if vals else None


def paired(diffs):
    grouped = defaultdict(list)
    for tid, val in diffs.items():
        if val is not None:
            grouped[lead_sheet_id(tid)].append(val)
    clusters = np.array([np.mean(grouped[k]) for k in sorted(grouped)])
    rng = np.random.default_rng(0)
    boot = clusters[rng.integers(len(clusters), size=(10_000, len(clusters)))].mean(1)
    return {"track_mean_difference": mean(diffs.values()),
            "cluster_mean_difference": float(clusters.mean()),
            "ci95": np.quantile(boot, [.025, .975]).tolist(),
            "n_tracks": sum(v is not None for v in diffs.values()),
            "n_clusters": len(clusters), "exploratory": True}


def lookup(doc, method):
    return dict(zip(doc["event_keys"], doc[method]))


def scored_pairs(pairs, truth, mapping, prefix):
    ann = []
    for p in pairs:
        ti, gi = p["truth_index"], p["pred_index"]
        s = mapping[f"{prefix}:{ti if prefix == 't' else gi}"]
        pitch = truth[ti]["pitch"]
        ann.append({"true_string": truth[ti]["string"], "pred_string": s,
                    "pred_fret": pitch - OPEN_PITCH[s] if 0 <= s < 6 else -1,
                    "pitch": pitch})
    return matched_string_metrics(ann)


def load_predictions(fold_of):
    data = {name: {s: {} for s in SEEDS} for name in CONDITIONS}
    for name in CONDITIONS:
        for seed in SEEDS:
            for fold in range(5):
                path = OUT / "condition_predictions" / f"{name}_fold{fold}_seed{seed}.json"
                doc = json.loads(path.read_text(encoding="utf-8"))
                for tid, row in doc["predictions"].items():
                    assert fold_of[tid] == fold
                    data[name][seed][tid] = row
            assert len(data[name][seed]) == 180, (name, seed)
    return data


def main():
    truth = load_truth_by_track()
    fixed = json.loads((OUT / "fixed_match_pairs.json").read_text(encoding="utf-8"))
    fold_of = build_fold_of_track()
    pred = load_predictions(fold_of)
    tracks = sorted(fixed)
    per_track = {}
    per_seed = {}
    for tid in tracks:
        pairs = fixed[tid]["pairs"]
        per_track[tid] = {}
        per_seed[tid] = {}
        for name in CONDITIONS:
            per_track[tid][name] = {}
            per_seed[tid][name] = {}
            for method in METHODS:
                rows = []
                for seed in SEEDS:
                    mapping = lookup(pred[name][seed][tid], method)
                    expected = {f"t:{p['truth_index']}" if name.startswith("O_")
                                else f"g:{p['pred_index']}" for p in pairs}
                    assert expected <= mapping.keys()
                    rows.append(scored_pairs(pairs, truth[tid], mapping,
                                             "t" if name.startswith("O_") else "g"))
                per_seed[tid][name][method] = rows
                per_track[tid][name][method] = {
                    "string_accuracy": mean(r["string_accuracy"] for r in rows),
                    "supported_macro_f1": mean(r["supported_class_track_macro_f1"]
                                               for r in rows)}
        # Oracle full-population result is only a selection diagnostic.
        full = []
        for seed in SEEDS:
            for method in METHODS:
                mapping = lookup(pred["O_full"][seed][tid], method)
                acc = sum(mapping[f"t:{i}"] == e["string"] for i, e in
                          enumerate(truth[tid])) / len(truth[tid])
                full.append((method, acc))
        per_track[tid]["O_full_population"] = {
            m: mean(x for method, x in full if method == m) for m in METHODS}

    main_rows = []
    for name in CONDITIONS:
        for method in METHODS:
            main_rows.append({"condition": name, "method": method,
                "n_tracks": len(tracks), "n_fixed_pairs": sum(fixed[t]["matched_count"] for t in tracks),
                "string_accuracy_mean": mean(per_track[t][name][method]["string_accuracy"]
                                             for t in tracks),
                "supported_macro_f1_mean": mean(per_track[t][name][method][
                    "supported_macro_f1"] for t in tracks)})
    with (OUT / "condition_per_track.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["track_id", "lead_sheet", "fold", "condition", "method",
                  "matched_count", "string_accuracy", "supported_macro_f1"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for tid in tracks:
            for name in CONDITIONS:
                for method in METHODS:
                    w.writerow({"track_id": tid, "lead_sheet": lead_sheet_id(tid),
                        "fold": fold_of[tid], "condition": name, "method": method,
                        "matched_count": fixed[tid]["matched_count"],
                        **per_track[tid][name][method]})
    n_fixed_pairs = sum(fixed[t]["matched_count"] for t in tracks)
    (OUT / "condition_summary.json").write_text(json.dumps({"rows": main_rows,
        "population": f"same {n_fixed_pairs} original GAPS-truth matched pairs, 180 comp tracks"},
        indent=2), encoding="utf-8")
    contrast_names = (("O_full", "G_base"), ("O_full", "O_detected"),
                      ("O_detected", "G_base"), ("G_no_extra", "G_base"),
                      ("G_restore_features", "G_base"),
                      ("G_restore_duration", "G_base"),
                      ("G_restore_beat_phase", "G_base"),
                      ("G_restore_onset", "G_base"))
    comparisons = {}
    for a, b in contrast_names:
        comparisons[f"{a}_minus_{b}"] = {}
        for method in METHODS:
            comparisons[f"{a}_minus_{b}"][method] = paired({tid:
                per_track[tid][a][method]["string_accuracy"] -
                per_track[tid][b][method]["string_accuracy"] for tid in tracks})
    selection = {method: paired({tid:
        per_track[tid]["O_full"][method]["string_accuracy"] -
        per_track[tid]["O_full_population"][method] for tid in tracks})
        for method in METHODS}
    oracle_full = {method: mean(per_track[tid]["O_full_population"][method]
                                for tid in tracks) for method in METHODS}
    frozen_oracle = json.loads((ROOT / "outputs/stage5_5/song_soft_metrics_v2.json")
                               .read_text(encoding="utf-8"))
    for method, oracle_name in (("transformer", "transformer"),
                                ("soft_dp_prior", "soft")):
        expected = frozen_oracle["methods"][oracle_name]["aggregate_by_mode"]["comp"][
            "string_accuracy"]["mean"]
        assert abs(oracle_full[method] - expected) < 1e-10, (method, oracle_full[method], expected)
    gains = {name: paired({tid:
        per_track[tid][name]["soft_dp_prior"]["string_accuracy"] -
        per_track[tid][name]["transformer"]["string_accuracy"]
        for tid in tracks}) for name in CONDITIONS}
    (OUT / "paired_diagnostics.json").write_text(json.dumps({
        "scope": "post-Stage-6 exploratory fixed-population comparisons",
        "n_tracks": 180, "n_fixed_pairs": sum(fixed[t]["matched_count"] for t in tracks),
        "selection_effect_oracle_matched_minus_all": selection,
        "oracle_full_population_string_accuracy": oracle_full,
        "condition_contrasts": comparisons, "soft_minus_transformer_by_condition": gains,
        "bootstrap": "10000 paired lead-sheet clusters, seed 0; descriptive CI"},
        indent=2), encoding="utf-8")

    # Event strata from original matching only; never reselect matches after intervention.
    meta = []
    for tid in tracks:
        gaps = load_gaps_events(tid)
        ds = convert_gaps_to_downstream(gaps)
        for p in fixed[tid]["pairs"]:
            ti, gi = p["truth_index"], p["pred_index"]
            t, g = truth[tid][ti], ds[gi]
            meta.append({"track_id": tid, "truth_index": ti, "pred_index": gi,
                "onset_error": p["onset_error"], "chord_size": t["chord_size"],
                "group_size_same": t["chord_size"] == g["chord_size"],
                "legal_strings": len(legal_strings(t["pitch"])),
                "duration_error": abs(t["duration"] - g["duration"])})
    bounds = np.quantile([e["duration_error"] for e in meta], [.25, .5, .75]).tolist()
    strata = defaultdict(list)
    for e in meta:
        strata["onset_le20" if e["onset_error"] <= .02 else "onset_20to50"].append(e)
        n = e["chord_size"]
        strata["chord_1" if n == 1 else "chord_2to3" if n <= 3 else "chord_4plus"].append(e)
        strata["group_size_same" if e["group_size_same"] else "group_size_diff"].append(e)
        strata["legal_1" if e["legal_strings"] == 1 else "legal_multiple"].append(e)
        q = sum(e["duration_error"] > b for b in bounds) + 1
        strata[f"duration_q{q}"].append(e)
    stratified = {}
    for key in ("onset_le20", "onset_20to50", "chord_1", "chord_2to3",
                "chord_4plus", "group_size_same", "group_size_diff",
                "legal_1", "legal_multiple", "duration_q1", "duration_q2",
                "duration_q3", "duration_q4"):
        events = strata.get(key, [])
        if not events:
            stratified[key] = {"n_events": 0, "n_seed_events": 0,
                               "n_tracks": 0, "n_clusters": 0,
                               "event_outcomes": {k: 0 for k in
                                   ("repair", "harm", "both_correct", "both_wrong")},
                               "soft_minus_transformer_accuracy": None}
            continue
        by_track = defaultdict(list)
        counts = {"repair": 0, "harm": 0, "both_correct": 0, "both_wrong": 0}
        for e in events:
            tid, gi, ti = e["track_id"], e["pred_index"], e["truth_index"]
            true_s = truth[tid][ti]["string"]
            for seed in SEEDS:
                tr = lookup(pred["G_base"][seed][tid], "transformer")[f"g:{gi}"] == true_s
                so = lookup(pred["G_base"][seed][tid], "soft_dp_prior")[f"g:{gi}"] == true_s
                by_track[tid].append(int(so) - int(tr))
                counts["repair" if so and not tr else "harm" if tr and not so
                       else "both_correct" if tr else "both_wrong"] += 1
        stratified[key] = {"n_events": len(events), "n_seed_events": len(events) * 3,
            "n_tracks": len(by_track), "n_clusters": len({lead_sheet_id(t) for t in by_track}),
            "event_outcomes": counts,
            "soft_minus_transformer_accuracy": paired({t: mean(v) for t, v in by_track.items()})}
    (OUT / "stratified_prior_effects.json").write_text(json.dumps({
        "scope": "G_base, fixed matched pairs, exploratory",
        "duration_error_quartile_bounds_sec": bounds, "strata": stratified},
        indent=2), encoding="utf-8")
    make_cases_and_figures(tracks, truth, fixed, pred, per_track, main_rows, stratified)
    print(json.dumps({"main_rows": main_rows, "soft_gains": gains}, indent=2))


def make_cases_and_figures(tracks, truth, fixed, pred, per_track, main_rows, stratified):
    cases_dir = OUT / "cases"; cases_dir.mkdir(exist_ok=True)
    fig_dir = OUT / "figures"; fig_dir.mkdir(exist_ok=True)
    # Frozen deterministic rule: lexical first distinct tracks in each mechanism class, seed 0.
    buckets = {"prior_repair": [], "prior_harm": [], "upstream_group_change": []}
    for tid in tracks:
        gaps = load_gaps_events(tid); ds = convert_gaps_to_downstream(gaps)
        cond = build_conditions(truth[tid], ds, fixed[tid]["pairs"])
        tr = lookup(pred["G_base"][0][tid], "transformer")
        so = lookup(pred["G_base"][0][tid], "soft_dp_prior")
        o_full = {e["_event_key"]: e for e in cond["O_full"]}
        o_det = {e["_event_key"]: e for e in cond["O_detected"]}
        for p in fixed[tid]["pairs"]:
            ti, gi = p["truth_index"], p["pred_index"]
            correct_t = tr[f"g:{gi}"] == truth[tid][ti]["string"]
            correct_s = so[f"g:{gi}"] == truth[tid][ti]["string"]
            if correct_s and not correct_t:
                buckets["prior_repair"].append((tid, ti, gi))
            if correct_t and not correct_s:
                buckets["prior_harm"].append((tid, ti, gi))
            if o_full[f"t:{ti}"]["chord_size"] != o_det[f"t:{ti}"]["chord_size"]:
                buckets["upstream_group_change"].append((tid, ti, gi))
    rule = {"order": "lexical track_id, then original truth/pred index",
            "quota": "first 5 distinct tracks per mechanism, seed 0",
            "mechanisms": list(buckets), "selection_uses_truth": True,
            "role": "descriptive only"}
    selected = []
    for kind, candidates in buckets.items():
        used = set()
        for tid, ti, gi in candidates:
            if tid in used: continue
            used.add(tid)
            selected.append({"kind": kind, "track_id": tid,
                             "truth_index": ti, "pred_index": gi})
            if len(used) == 5: break
    (cases_dir / "case_manifest.json").write_text(json.dumps({"rule": rule,
        "selected": selected, "available_counts": {k: len(v) for k,v in buckets.items()}},
        indent=2), encoding="utf-8")
    for item in selected:
        tid, ti, gi = item["track_id"], item["truth_index"], item["pred_index"]
        gaps = load_gaps_events(tid); ds = convert_gaps_to_downstream(gaps)
        cond = build_conditions(truth[tid], ds, fixed[tid]["pairs"])
        context = {}
        for name in CONDITIONS:
            events = cond[name]
            index = {e["_event_key"]: i for i, e in enumerate(events)}
            key = f"t:{ti}" if name.startswith("O_") else f"g:{gi}"
            pos = index[key]
            context[name] = {"event": events[pos],
                "nearby_events": events[max(0,pos-2):pos+3],
                "transformer_seed0": lookup(pred[name][0][tid], "transformer")[key],
                "soft_seed0": lookup(pred[name][0][tid], "soft_dp_prior")[key]}
        onset = truth[tid][ti]["onset"]
        doc = {**item, "audio_locator": {"track_id": tid,
            "field": "audio_mic", "start_sec": max(0., onset-1.), "end_sec": onset+2.},
            "truth_event": truth[tid][ti], "gaps_event": gaps[gi],
            "fixed_match": next(p for p in fixed[tid]["pairs"] if p["truth_index"] == ti),
            "conditions": context, "note": "Oracle-assisted conditions are diagnostic, not deployable."}
        (cases_dir / f"{item['kind']}_{tid}.json").write_text(json.dumps(
            doc, ensure_ascii=False, indent=2), encoding="utf-8")
    x = np.arange(len(CONDITIONS))
    fig, ax = plt.subplots(figsize=(11,4))
    for method, offset, marker in (("transformer", -.08, "o"),
                                   ("soft_dp_prior", .08, "s")):
        vals = [next(r["string_accuracy_mean"] for r in main_rows if
                r["condition"] == c and r["method"] == method) for c in CONDITIONS]
        ax.scatter(x+offset, vals, marker=marker, s=55, label=method)
    ax.set_xticks(x, CONDITIONS, rotation=25, ha="right")
    ax.set_ylabel("Matched-note string accuracy")
    plotted = [r["string_accuracy_mean"] for r in main_rows]
    margin = max(.005, (max(plotted) - min(plotted)) * .08)
    ax.set_ylim(min(plotted) - margin, max(plotted) + margin)
    ax.grid(axis="y", alpha=.25)
    ax.legend(); fig.tight_layout()
    fig.savefig(fig_dir / "condition_accuracy.png", dpi=200); plt.close(fig)
    keys = ("chord_1", "chord_2to3", "chord_4plus")
    fig, ax = plt.subplots(figsize=(6,4))
    ax.bar(np.arange(3)-.18, [stratified[k]["event_outcomes"]["repair"] for k in keys],
           width=.36, label="prior repair")
    ax.bar(np.arange(3)+.18, [stratified[k]["event_outcomes"]["harm"] for k in keys],
           width=.36, label="prior harm")
    ax.set_xticks(range(3), keys); ax.set_ylabel("Seed-events")
    ax.legend(); fig.tight_layout()
    fig.savefig(fig_dir / "prior_repair_harm_by_chord.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()

