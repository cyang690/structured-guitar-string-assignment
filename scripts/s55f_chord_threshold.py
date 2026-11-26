"""Read-only chord grouping sensitivity for frozen song-split seed-0 predictions."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines.data_io import load_tracks  # noqa: E402
from evaluation.per_track import track_metrics  # noqa: E402

THRESHOLDS_MS = (20, 30, 40, 50)
METRICS = ("chord_exact_acc", "conflict_rate", "span_violation_rate")


def regroup(events, tolerance_s):
    groups, first, current = [], None, -1
    for event in events:
        if first is None or event["onset"] - first > tolerance_s + 1e-9:
            current += 1
            first = event["onset"]
        groups.append(current)
    return groups


def main():
    tracks = load_tracks()
    frozen = json.loads((ROOT / "outputs/stage5_5/song_pred.json").read_text(encoding="utf-8"))
    predictions = frozen["methods"]
    result = {
        "stage": "S5.5-F", "prediction_source": "song_pred.json seed 0",
        "scope": "evaluation-definition sensitivity only; models were trained with 30 ms groups",
        "thresholds_ms": list(THRESHOLDS_MS), "methods": {}, "group_counts": {},
    }
    for threshold in THRESHOLDS_MS:
        key = str(threshold)
        group_map = {tid: regroup(events, threshold / 1000) for tid, events in tracks.items()}
        total_groups = sum(max(groups) + 1 for groups in group_map.values())
        multi_groups = 0
        for groups in group_map.values():
            counts = np.bincount(groups)
            multi_groups += int((counts >= 2).sum())
        result["group_counts"][key] = {"all_groups": total_groups,
                                               "multi_note_groups": multi_groups}
        for method, by_track in predictions.items():
            rows = []
            for tid, preds in by_track.items():
                adjusted = [dict(p, chord_group=group_map[tid][i]) for i, p in enumerate(preds)]
                rows.append(track_metrics(adjusted))
            result["methods"].setdefault(method, {})[key] = {
                metric: float(np.mean([r[metric] for r in rows if r[metric] is not None]))
                for metric in METRICS}
    out = ROOT / "outputs/stage5_5/chord_threshold_sensitivity.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    display = ["mlp", "transformer", "transdp_hard", "dp"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), dpi=160)
    colors = ["#C44E52", "#6F4C9B", "#E17C05", "#CCB974"]
    labels = {"mlp": "MLP", "transformer": "Transformer",
              "transdp_hard": "Hard structure", "dp": "DP fold-local"}
    for ax, metric in zip(axes, METRICS):
        for method, color in zip(display, colors):
            y = [result["methods"][method][str(t)][metric] for t in THRESHOLDS_MS]
            ax.plot(THRESHOLDS_MS, y, marker="o", color=color, label=labels[method])
        ax.set_xlabel("Grouping threshold (ms)")
        ax.set_ylabel(metric.replace("_", " "))
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "outputs/stage5_5/chord_threshold_sensitivity.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
