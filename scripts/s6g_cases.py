"""Deterministic Stage 6 case export and summary figures from frozen predictions."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluation.note_matching import match_notes
from s6e_downstream_eval import load_truth_by_track, load_gaps_events

OUT = ROOT / "outputs/stage6"


def main():
    rows = json.loads((OUT / "stage6_per_track.json").read_text(encoding="utf-8"))
    cases = OUT / "cases"
    figures = OUT / "figures"
    cases.mkdir(exist_ok=True); figures.mkdir(exist_ok=True)
    rule = {"score": "soft_dp_prior three-seed mean note_string_f1",
            "quotas": "success top 3 solo + top 2 comp; failure bottom 3 solo + bottom 2 comp",
            "tie_break": "lexical track_id", "selection_uses_truth": True,
            "role": "descriptive error analysis only; no model or threshold selection"}
    selected = []
    for kind, reverse in (("success", True), ("failure", False)):
        for condition, count in (("solo", 3), ("comp", 2)):
            subset = [r for r in rows if r["condition"] == condition]
            subset.sort(key=lambda r: ((-1 if reverse else 1) *
                        r["per_method"]["soft_dp_prior"]["note_string_f1"],
                        r["track_id"]))
            for r in subset[:count]:
                selected.append({"kind": kind, "track_id": r["track_id"],
                    "condition": condition, "score": r["per_method"]["soft_dp_prior"][
                        "note_string_f1"]})
    (cases / "case_manifest.json").write_text(json.dumps({"selection_rule": rule,
        "selected": selected}, indent=2), encoding="utf-8")
    truth = load_truth_by_track()
    methods = ("lowest_fret", "mlp", "transformer", "soft_dp_prior", "hard")
    predictions = {m: json.loads((OUT / "downstream_pred" / f"{m}_seed0.json")
        .read_text(encoding="utf-8"))["predictions"] for m in methods}
    for entry in selected:
        tid = entry["track_id"]
        gaps = load_gaps_events(tid)
        match = match_notes(truth[tid], gaps, track_id=tid)
        soft = predictions["soft_dp_prior"][tid]
        matched_by_pred = {p.pred_index: p.truth_index for p in match.matched}
        wrong_string = sum(soft[i]["pred_string"] != truth[tid][ti]["string"]
                           for i, ti in matched_by_pred.items())
        candidate_times = ([gaps[i]["onset_sec"] for i in match.unmatched_pred] +
                           [truth[tid][i]["onset"] for i in match.unmatched_truth])
        start = max(0.0, min(candidate_times) - 0.5) if candidate_times else 0.0
        end = start + 6.0
        doc = {**entry, "audio_locator": {"track_id": tid,
                "field": "audio_mic", "start_sec": start,
                "end_sec": end, "time_unit": "seconds"},
               "truth_events": truth[tid], "gaps_events": gaps,
               "predicted_tab_seed0": {m: predictions[m][tid] for m in methods},
               "matched_pairs": [vars(p) for p in match.matched],
               "unmatched_truth_indices": match.unmatched_truth,
               "unmatched_pred_indices": match.unmatched_pred,
               "error_summary": {"missed_truth": len(match.unmatched_truth),
                   "extra_predictions": len(match.unmatched_pred),
                   "matched_wrong_string_seed0": wrong_string},
               "note": ("Selected by frozen rank for descriptive inspection; "
                        "audio window starts at the first unmatched event when present.")}
        (cases / f"{entry['kind']}_{tid}.json").write_text(json.dumps(
            doc, ensure_ascii=False, indent=2), encoding="utf-8")
        fig, axes = plt.subplots(2, 1, figsize=(9, 4), sharex=True)
        for ax, events, label in ((axes[0], truth[tid], "Truth"),
                                  (axes[1], gaps, "GAPS + soft strings")):
            for i, ev in enumerate(events):
                onset = ev.get("onset_sec", ev.get("onset"))
                if start <= onset <= end:
                    color = ("tab:red" if (label == "Truth" and i in match.unmatched_truth)
                             else "tab:orange" if (label != "Truth" and i in match.unmatched_pred)
                             else "tab:blue")
                    ax.scatter(onset, ev["pitch"], color=color, s=18)
                    if label != "Truth":
                        ax.text(onset, ev["pitch"] + .4, str(soft[i]["pred_string"]), fontsize=5)
            ax.set_ylabel(label + " pitch")
        axes[1].set_xlabel("Seconds")
        axes[1].set_xlim(start, end)
        fig.tight_layout()
        fig.savefig(cases / f"{entry['kind']}_{tid}.png", dpi=160)
        plt.close(fig)
    for condition in ("solo", "comp"):
        subset = [r for r in rows if r["condition"] == condition]
        m = "soft_dp_prior"
        counts = [sum(r["per_method"][m]["error_breakdown"][k] for r in subset)
            for k in ("cat1_upstream_missed_truth", "cat3_pitch_onset_unsat_truth",
                      "cat4_downstream_string_wrong", "cat5_fully_correct")]
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.bar(["Miss", "Pitch/onset", "Wrong string", "Correct"], counts)
        ax.set_ylabel("Truth-side events")
        ax.set_title(f"{condition}: Stage 6 soft DP prior")
        fig.tight_layout(); fig.savefig(figures / f"error_breakdown_{condition}.png", dpi=200)
        plt.close(fig)
    oracle = __import__("csv").DictReader((OUT / "oracle_vs_gaps.csv").open(encoding="utf-8"))
    items = [r for r in oracle if r["method"] in ("transformer", "soft_dp_prior")]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    x = list(range(len(items)))
    ax.bar([i - .2 for i in x], [float(r["oracle_string_accuracy"]) for r in items],
           width=.4, label="Oracle")
    ax.bar([i + .2 for i in x], [float(r["gaps_note_string_f1"]) for r in items],
           width=.4, label="GAPS")
    ax.set_xticks(x, [f"{r['condition']} {r['method']}" for r in items], rotation=20)
    ax.set_ylim(0, 1); ax.set_ylabel("F1 / Oracle string accuracy")
    ax.legend(); fig.tight_layout()
    fig.savefig(figures / "oracle_vs_gaps.png", dpi=200); plt.close(fig)
    print(f"exported {len(selected)} cases and 3 figures")


if __name__ == "__main__":
    main()
