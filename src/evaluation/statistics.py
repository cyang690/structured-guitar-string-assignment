"""Track-balanced metrics and paired cluster inference.

All summaries are track-balanced.  Paired confidence intervals resample lead
sheets, keeping the twelve player/mode realizations of a lead sheet together.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from evaluation.metrics import (
    confusion_strings,
    macro_f1_legacy,
    macro_f1_pooled_six_class,
    macro_f1_supported,
)
from evaluation.per_track import track_metrics


V2_METRICS = [
    "string_accuracy",
    "supported_class_track_macro_f1",
    "legacy_track_macro_f1",
    "chord_exact_acc",
    "conflict_rate",
    "span_violation_rate",
    "mean_hand_shift",
    "large_shift_rate",
    "invalid_rate",
]

HIGHER_IS_BETTER = {
    "string_accuracy": True,
    "supported_class_track_macro_f1": True,
    "legacy_track_macro_f1": True,
    "chord_exact_acc": True,
    "conflict_rate": False,
    "span_violation_rate": False,
    "mean_hand_shift": False,
    "large_shift_rate": False,
    "invalid_rate": False,
}


def lead_sheet_id(track_id: str) -> str:
    """Remove the player prefix and solo/comp suffix from a track id."""
    parts = track_id.split("_")
    if len(parts) < 3 or parts[-1] not in {"solo", "comp"}:
        raise ValueError(f"unrecognized track id: {track_id}")
    return "_".join(parts[1:-1])


def player_id(track_id: str) -> str:
    return track_id.split("_", 1)[0]


def mode_id(track_id: str) -> str:
    return track_id.rsplit("_", 1)[-1]


def track_metrics_v2(preds: list[dict]) -> dict:
    """Calculate explicitly named legacy and v2 metrics for one track."""
    base = track_metrics(preds)
    C = confusion_strings(
        [int(p["true_string"]) for p in preds],
        [int(p["pred_string"]) for p in preds],
    )
    return {
        "string_accuracy": base["string_accuracy"],
        "supported_class_track_macro_f1": macro_f1_supported(C),
        "legacy_track_macro_f1": macro_f1_legacy(C),
        **{k: base[k] for k in V2_METRICS[3:]},
    }


def mean_metric_dicts(rows: list[dict]) -> dict:
    """Mean repeated-seed track metrics, skipping undefined values."""
    return {
        metric: (float(np.mean(values)) if (values := [r[metric] for r in rows
                                                     if r[metric] is not None]) else None)
        for metric in V2_METRICS
    }


def bootstrap_track_summary(per_track: dict[str, dict], n_boot: int = 10_000,
                            seed: int = 0) -> dict:
    """Track-balanced means and ordinary track bootstrap intervals."""
    rng = np.random.default_rng(seed)
    out = {}
    for metric in V2_METRICS:
        values = np.asarray([row[metric] for row in per_track.values()
                             if row[metric] is not None], dtype=float)
        entry = {"mean": float(values.mean()) if values.size else None,
                 "n_defined": int(values.size)}
        if values.size:
            idx = rng.integers(0, values.size, size=(n_boot, values.size))
            boot = values[idx].mean(axis=1)
            entry["ci95_track_bootstrap"] = [float(np.quantile(boot, 0.025)),
                                               float(np.quantile(boot, 0.975))]
        out[metric] = entry
    return out


def paired_cluster_bootstrap(a: dict[str, dict], b: dict[str, dict], metric: str,
                             track_ids: set[str] | None = None,
                             n_boot: int = 10_000, seed: int = 0) -> dict:
    """Paired A-minus-B comparison with lead-sheet cluster resampling.

    ``benefit_diff`` is sign-oriented so positive always favors A.  The raw
    difference retains the metric's natural A-minus-B direction.
    """
    tids = sorted(set(a) & set(b) & (track_ids if track_ids is not None else set(a) & set(b)))
    raw = {}
    for tid in tids:
        av, bv = a[tid].get(metric), b[tid].get(metric)
        if av is not None and bv is not None:
            raw[tid] = float(av - bv)
    sign = 1.0 if HIGHER_IS_BETTER[metric] else -1.0
    grouped: dict[str, list[float]] = defaultdict(list)
    for tid, diff in raw.items():
        grouped[lead_sheet_id(tid)].append(sign * diff)
    clusters = np.asarray([np.mean(grouped[k]) for k in sorted(grouped)], dtype=float)
    benefits = np.asarray([sign * raw[k] for k in sorted(raw)], dtype=float)
    if clusters.size:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, clusters.size, size=(n_boot, clusters.size))
        boot = clusters[idx].mean(axis=1)
        ci = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
        sd = float(clusters.std(ddof=1)) if clusters.size > 1 else 0.0
        dz = float(clusters.mean() / sd) if sd > 0 else None
    else:
        ci, dz = None, None
    tol = 1e-12
    return {
        "metric": metric,
        "comparison": "A_minus_B",
        "higher_is_better": HIGHER_IS_BETTER[metric],
        "n_tracks": len(raw),
        "n_lead_sheet_clusters": int(clusters.size),
        "raw_track_mean_diff": float(np.mean(list(raw.values()))) if raw else None,
        "benefit_track_mean_diff": float(benefits.mean()) if benefits.size else None,
        "benefit_cluster_mean_diff": float(clusters.mean()) if clusters.size else None,
        "benefit_cluster_bootstrap_ci95": ci,
        "cluster_effect_dz": dz,
        "a_wins_ties_b_wins": {
            "a_wins": int((benefits > tol).sum()),
            "ties": int((np.abs(benefits) <= tol).sum()),
            "b_wins": int((benefits < -tol).sum()),
        },
        "ci_excludes_zero": bool(ci and (ci[0] > 0 or ci[1] < 0)),
    }
