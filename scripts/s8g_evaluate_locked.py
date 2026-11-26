"""One-time scoped Stage 8 external oracle-note string evaluation.

No model or locked event is loaded until a release manifest and both registry
entries authorize prediction. Results are grouped by source and work, never
pooled across GOAT and EGSet12.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from baselines.chord_dp import DEFAULT_WEIGHTS
from baselines.dp_marginal import min_marginal_costs
from evaluation.evaluate_transdp import neural_log_prob_track
from evaluation.stage55_stats import track_metrics_v2
from models.adaptive_prior import centered_costs, gate_features
from models.transformer import TransformerClassifier
from scripts.s8a_scientific_audit import pred_rows
from scripts.s8c_c4_playability import metrics as play_metrics
from scripts.s8d_evaluate_validation import candidate_lambda

PROTOCOL = ROOT / "configs/stage8/protocol_v2.json"
REGISTRY = ROOT / "configs/stage8/data_registry_v3.json"
RELEASE = ROOT / "outputs/stage8/s8g_release_manifest_v2_1.json"
OUT = ROOT / "outputs/stage8/experiments/locked_external_v2"
METHODS = ("fixed_soft", "adaptive_structure_cap0.5", "pure_transformer")
SECONDARY = ("supported_class_track_macro_f1", "chord_exact_acc",
             "group_conflict_rate", "span_violation_rate")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def locked_gate() -> tuple[dict, dict]:
    if not RELEASE.exists():
        raise RuntimeError("One-time release manifest is absent")
    release = json.loads(RELEASE.read_text(encoding="utf-8"))
    if release.get("status") != "READY_FOR_ONE_TIME_EVALUATION":
        raise RuntimeError("Release manifest is not ready")
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    entries = {row["id"]: row for row in registry["datasets"]}
    if not entries["goat"]["predictions_allowed"] or not entries["egset12"]["predictions_allowed"]:
        raise RuntimeError("Locked registry prediction permissions remain false")
    for relative, expected in release["artifact_sha256"].items():
        path = ROOT / relative
        if not path.exists() or digest(path) != expected:
            raise RuntimeError(f"Frozen artifact changed: {relative}")
    if release["protocol_sha256"] != digest(PROTOCOL):
        raise RuntimeError("Protocol hash changed")
    if release["registry_sha256"] != digest(REGISTRY):
        raise RuntimeError("Registry hash changed")
    if OUT.exists() and any(OUT.glob("*.json")):
        raise RuntimeError("Locked output already exists; refusing a second release")
    return release, registry


def read_tracks(path: Path, group_key: str) -> dict[str, list[dict]]:
    tracks = defaultdict(list)
    for line in path.open(encoding="utf-8"):
        event = json.loads(line)
        if not event.get(group_key):
            raise RuntimeError(f"Missing group identity: {path}")
        tracks[event["track_id"]].append(event)
    return dict(tracks)


def paired_group_summary(rows: list[dict], group_key: str, n_boot: int = 10000,
                         seed: int = 20260928) -> dict:
    """Average models and linked takes inside groups, then resample groups."""
    grouped = defaultdict(lambda: defaultdict(list))
    players = {}
    for row in rows:
        gid = row[group_key]
        grouped[gid][row["method"]].append(row["metrics"]["string_accuracy"])
        if row.get("player"):
            players[gid] = row["player"]
    by_group = {}
    for gid, methods in sorted(grouped.items()):
        if set(methods) != set(METHODS):
            raise RuntimeError(f"Incomplete method set for {gid}")
        by_group[gid] = {method: float(np.mean(methods[method])) for method in METHODS}
    diffs = np.asarray([m["adaptive_structure_cap0.5"] - m["fixed_soft"]
                        for m in by_group.values()], dtype=float)
    if not len(diffs):
        raise RuntimeError("No source groups")
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot = diffs[samples].mean(axis=1)
    strata = {}
    for player in sorted(set(players.values())):
        ids = [gid for gid in by_group if players.get(gid) == player]
        strata[player] = {"groups": len(ids),
                          "mean_adaptive_minus_fixed": float(np.mean([
                              by_group[gid]["adaptive_structure_cap0.5"] - by_group[gid]["fixed_soft"]
                              for gid in ids]))}
    return {"groups": len(by_group), "method_group_means": {
                method: float(np.mean([row[method] for row in by_group.values()])) for method in METHODS},
            "adaptive_minus_fixed": float(diffs.mean()),
            "paired_group_bootstrap_ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
            "bootstrap_replicates": n_boot, "bootstrap_seed": seed,
            "performer_strata": strata, "per_group": by_group}


def exploratory_secondary_summary(rows: list[dict], group_key: str) -> dict:
    """Descriptive source-specific group means; undefined groups are omitted."""
    out = {}
    for metric in SECONDARY:
        grouped = defaultdict(lambda: defaultdict(list))
        for row in rows:
            value = row["metrics"][metric]
            if value is not None:
                grouped[row[group_key]][row["method"]].append(float(value))
        by_method = {}
        for method in METHODS:
            values = [float(np.mean(methods[method])) for methods in grouped.values()
                      if methods.get(method)]
            by_method[method] = {"group_mean": float(np.mean(values)) if values else None,
                                 "n_defined_groups": len(values)}
        out[metric] = by_method
    return out


def structural_signature(events):
    """DP uses only event pitch and chord-group sequence."""
    return tuple((int(e["pitch"]), int(e["chord_group"])) for e in events)


def precompute_priors(tracks, fold_weights):
    """Compute each unique score once per fixed weight and once for DEFAULT."""
    unique = {}
    for source in tracks.values():
        for events in source.values():
            unique.setdefault(structural_signature(events), events)
    cache = {}
    for index, (signature, events) in enumerate(unique.items(), start=1):
        default = min_marginal_costs(events, DEFAULT_WEIGHTS)[:2]
        by_fold = {fold: min_marginal_costs(events, fold_weights[fold])[:2]
                   for fold in range(5)}
        cache[signature] = {"default": default, "fixed": by_fold}
        if index % 10 == 0 or index == len(unique):
            print(f"Cached DP for {index}/{len(unique)} unique event sequences", flush=True)
    return cache


def score_track(model, gate_path, events, weights, fixed, device, priors=None):
    with torch.no_grad():
        neural = neural_log_prob_track(model, events, device)
    if priors is None:
        c_fixed, legal_fixed, _ = min_marginal_costs(events, weights)
        c_default, legal_default, _ = min_marginal_costs(events, DEFAULT_WEIGHTS)
    else:
        (c_fixed, legal_fixed), (c_default, legal_default) = priors
    q = gate_features(events, neural, c_default, legal_default)
    strength = candidate_lambda(gate_path, q, device)
    predictions = {
        "fixed_soft": np.where(legal_fixed,
            neural - fixed["alpha"] / fixed["tau"] * centered_costs(c_fixed, legal_fixed), -np.inf).argmax(1),
        "adaptive_structure_cap0.5": np.where(legal_default,
            neural - strength[:, None] * centered_costs(c_default, legal_default), -np.inf).argmax(1),
        "pure_transformer": neural.argmax(1),
    }
    result = {}
    for name, strings in predictions.items():
        m = track_metrics_v2(pred_rows(events, strings))
        p = play_metrics(events, strings, [e["chord_group"] for e in events])
        result[name] = {"string_accuracy": m["string_accuracy"],
                        "supported_class_track_macro_f1": m["supported_class_track_macro_f1"],
                        "chord_exact_acc": m["chord_exact_acc"],
                        "group_conflict_rate": p["group_conflict_rate"],
                        "span_violation_rate": m["span_violation_rate"]}
    return result


def main() -> None:
    release, registry = locked_gate()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol["status"] != "FROZEN_BEFORE_LOCKED_PREDICTIONS":
        raise RuntimeError("Protocol is not frozen")
    if protocol["primary_comparison"] != "adaptive_candidate minus fixed_soft on GOAT oracle note track-balanced string accuracy":
        raise RuntimeError("Primary comparison changed")
    entries = {row["id"]: row for row in registry["datasets"]}
    datasets = {
        "goat_primary": (ROOT / entries["goat"]["events"], "work_group_id"),
        "goat_sensitivity": (ROOT / entries["goat"]["sensitivity_events"], "work_group_id"),
        "egset12_secondary": (ROOT / entries["egset12"]["feature_ready_events"], "group_id"),
    }
    tracks = {name: read_tracks(path, key) for name, (path, key) in datasets.items()}
    if (len(tracks["goat_primary"]), sum(map(len, tracks["goat_primary"].values())),
        len(tracks["egset12_secondary"])) != (76, 40188, 12):
        raise RuntimeError("Locked population changed")
    fixed_rows = json.loads((ROOT / "outputs/stage5_5/song_soft_selected_params.json").read_text(encoding="utf-8"))["folds"]
    weight_rows = json.loads((ROOT / "outputs/stage5_5/song_dp_weights_by_fold.json").read_text(encoding="utf-8"))["folds"]
    fixed = {row["fold"]: row for row in fixed_rows}
    weights = {row["fold"]: row["best_weights"] for row in weight_rows}
    prior_cache = precompute_priors(tracks, weights)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = {name: [] for name in datasets}
    for fold in range(5):
        for seed in range(3):
            name = f"fold{fold}_seed{seed}"
            ckpt = torch.load(ROOT / f"checkpoints/stage5_5/song_transformer_{name}.pt",
                              map_location=device, weights_only=False)
            model = TransformerClassifier().to(device)
            model.load_state_dict(ckpt["model_state"])
            model.eval()
            gate = ROOT / f"checkpoints/stage8/adaptive_gates/{name}_adaptive_structure_cap0.5.pt"
            for source, (path, group_key) in datasets.items():
                for tid, events in sorted(tracks[source].items()):
                    cached = prior_cache[structural_signature(events)]
                    priors = (cached["fixed"][fold], cached["default"])
                    scores = score_track(model, gate, events, weights[fold], fixed[fold], device,
                                         priors=priors)
                    for method, metrics in scores.items():
                        rows[source].append({"track_id": tid, group_key: events[0][group_key],
                                             "player": events[0].get("player"),
                                             "fold": fold, "seed": seed, "events": len(events),
                                             "method": method, "metrics": metrics})
            print(f"Completed {name}", flush=True)
    OUT.mkdir(parents=True, exist_ok=False)
    for source, (_, group_key) in datasets.items():
        summary = paired_group_summary(rows[source], group_key)
        secondary = exploratory_secondary_summary(rows[source], group_key)
        doc = {"status": "ONE_TIME_LOCKED_EVALUATION", "source": source,
               "release_sha256": digest(RELEASE), "protocol_sha256": digest(PROTOCOL),
               "default_model": "fixed_soft", "candidate_only": "adaptive_structure_cap0.5",
               "group_summary": summary, "exploratory_secondary": secondary,
               "rows": rows[source],
               "scope": "oracle annotated note to string only; audio end-to-end not evaluated"}
        (OUT / f"{source}.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"{source}: {summary['adaptive_minus_fixed']:.4f} {summary['paired_group_bootstrap_ci95']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Execute the one-time released test")
    args = parser.parse_args()
    if not args.run:
        raise SystemExit("Locked evaluation requires --run and a ready release manifest")
    main()
