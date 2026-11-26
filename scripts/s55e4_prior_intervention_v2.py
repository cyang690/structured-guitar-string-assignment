"""Stage 5.5 E4: leakage-safe, three-seed soft-prior intervention.

The current event's legal-string mask is preserved in every condition.
Random uses actual random logits; it is therefore distinct from zero/uniform.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines.data_io import load_player_split, load_tracks  # noqa: E402
from evaluation.evaluate_transdp import (  # noqa: E402
    load_dp_prior_logp, load_model, neural_log_prob_track, predict_soft,
    track_prior_rows,
)
from evaluation.stage55_stats import (  # noqa: E402
    V2_METRICS, bootstrap_track_summary, mean_metric_dicts,
    paired_cluster_bootstrap, track_metrics_v2,
)

ALPHA, TAU = 0.25, 0.5
CONDITIONS = ("normal", "noisy_1.0", "noisy_2.0", "random", "zero", "shuffled")
OUT = ROOT / "outputs/stage5_5"


def rng_for(*parts) -> np.random.Generator:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def normalize_legal(logits: np.ndarray, legal: np.ndarray) -> np.ndarray:
    out = np.full_like(logits, -np.inf, dtype=float)
    for i in range(len(logits)):
        values = logits[i, legal[i]]
        if not len(values):
            continue
        values = values - np.max(values)
        out[i, legal[i]] = values - np.log(np.exp(values).sum())
    return out


def perturb(logp: np.ndarray, legal: np.ndarray, condition: str,
            rng: np.random.Generator) -> np.ndarray:
    if condition == "normal":
        return logp.copy()
    if condition == "zero":
        return np.where(legal, 0.0, -np.inf)
    if condition == "random":
        return normalize_legal(rng.normal(size=logp.shape), legal)
    if condition.startswith("noisy_"):
        sigma = float(condition.split("_")[1])
        return normalize_legal(np.where(legal, logp, 0.0) +
                               rng.normal(0, sigma, logp.shape), legal)
    if condition == "shuffled":
        # Shuffle event identity, then transfer the finite source probabilities
        # onto the current event's legal strings. Empty intersections fall back
        # to a uniform current-legal prior, never to an illegal mask.
        source = logp[rng.permutation(len(logp))]
        logits = np.zeros_like(logp, dtype=float)
        for i in range(len(logp)):
            finite = source[i][np.isfinite(source[i])]
            target = np.flatnonzero(legal[i])
            if len(finite) and len(target):
                ranks = np.resize(np.sort(finite), len(target))
                logits[i, target] = ranks[rng.permutation(len(ranks))]
        return normalize_legal(logits, legal)
    raise ValueError(condition)


def main(device: str):
    tracks = load_tracks()
    tid_arr, eidx_arr, prior_all, legal_all = load_dp_prior_logp(TAU)
    per_seed = {condition: {tid: [] for tid in tracks} for condition in CONDITIONS}
    event_audit = {condition: {"events": 0, "illegal_predictions": 0} for condition in CONDITIONS}
    for fold in range(6):
        tids = sorted(load_player_split(fold)["test"])
        for seed in range(3):
            model = load_model(fold, seed, device)
            for tid in tids:
                events = tracks[tid]
                neural = neural_log_prob_track(model, events, device)
                prior, legal = track_prior_rows(tid_arr, eidx_arr, prior_all, legal_all,
                                                tid, len(events))
                for condition in CONDITIONS:
                    changed = perturb(prior, legal, condition,
                                      rng_for("e4v2", fold, seed, tid, condition))
                    preds = predict_soft(neural, changed, legal, ALPHA, events)
                    per_seed[condition][tid].append(track_metrics_v2(preds))
                    event_audit[condition]["events"] += len(preds)
                    event_audit[condition]["illegal_predictions"] += sum(
                        not legal[i, p["pred_string"]] for i, p in enumerate(preds))
            print(f"fold={fold} seed={seed} complete", flush=True)

    averaged = {condition: {tid: mean_metric_dicts(rows) for tid, rows in by_tid.items()}
                for condition, by_tid in per_seed.items()}
    summaries = {condition: bootstrap_track_summary(rows)
                 for condition, rows in averaged.items()}
    comparisons = {}
    for condition in CONDITIONS[1:]:
        comparisons[f"normal_minus_{condition}"] = {
            metric: paired_cluster_bootstrap(averaged["normal"], averaged[condition], metric)
            for metric in V2_METRICS}
    result = {
        "stage": "S5.5-E4-v2", "route": "soft fusion",
        "scope": "player split, 6 folds, seeds 0/1/2, 360 tracks, 30 lead-sheet clusters",
        "alpha": ALPHA, "tau": TAU, "conditions": list(CONDITIONS),
        "intervention_protocol": {
            "legal_mask": "current-event legal mask preserved in every condition",
            "random": "iid normal logits normalized over current legal strings",
            "zero": "zero prior contribution over current legal strings",
            "shuffled": "event identity shuffled; source finite values transferred to current legal support",
            "noise": "Gaussian logit noise followed by legal-support renormalization",
        },
        "event_audit": event_audit, "summary": summaries,
        "paired_cluster_comparisons": comparisons,
        "per_track_three_seed_mean": averaged,
    }
    (OUT / "e4_intervention_v2.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    labels = ["normal", "noise 1", "noise 2", "random", "zero", "shuffled"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=160)
    for ax, metric, ylabel in zip(
            axes, ("string_accuracy", "supported_class_track_macro_f1"),
            ("Track-balanced accuracy", "Supported-class track macro-F1")):
        values = [summaries[c][metric]["mean"] for c in CONDITIONS]
        low = [summaries[c][metric]["ci95_track_bootstrap"][0] for c in CONDITIONS]
        high = [summaries[c][metric]["ci95_track_bootstrap"][1] for c in CONDITIONS]
        errors = np.array([np.array(values) - low, np.array(high) - values])
        ax.errorbar(range(len(values)), values, yerr=errors, marker="o",
                    color="#6F4C9B", capsize=3, linewidth=2)
        ax.set_xticks(range(len(values)), labels, rotation=25, ha="right")
        ax.set_ylabel(ylabel); ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "e4_intervention_v2.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved E4 v2 outputs", flush=True)


if __name__ == "__main__":
    main("cuda" if torch.cuda.is_available() else "cpu")
