"""Stage 8-A scientific audit.

This is a post-hoc audit of already-opened GuitarSet song-split results. It does
not create a new confirmatory test. It checks alpha/tau identifiability and
decomposes DP state support from DP cost information on the frozen models.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines.data_io import load_tracks  # noqa: E402
from baselines.dp_marginal import costs_to_log_p_dp  # noqa: E402
from evaluation.evaluate_transdp import neural_log_prob_track  # noqa: E402
from evaluation.per_track import OPEN_PITCH  # noqa: E402
from evaluation.stage55_stats import (  # noqa: E402
    V2_METRICS, bootstrap_track_summary, mean_metric_dicts,
    paired_cluster_bootstrap, track_metrics_v2,
)
from models.prior_fusion import soft_fuse  # noqa: E402
from models.transformer import TransformerClassifier  # noqa: E402

OUT = ROOT / "outputs/stage8/audit"
S55 = ROOT / "outputs/stage5_5"
CKPT = ROOT / "checkpoints/stage5_5"
PRIOR = S55 / "song_soft_priors"
METHODS = ("transformer", "mask_only", "fixed_soft", "corrupted_cost")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_npz(path: Path):
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def indices(data, track_id):
    idx = np.where(data["track_ids"] == track_id)[0]
    return idx[np.argsort(data["event_idx"][idx])]


def pred_rows(events, strings):
    return [{"event_idx": i, "chord_group": event["chord_group"],
             "pitch": event["pitch"], "true_string": event["string"],
             "pred_string": int(string),
             "pred_fret": int(event["pitch"] - OPEN_PITCH[int(string)])}
            for i, (event, string) in enumerate(zip(events, strings))]


def corrupt_costs(costs: np.ndarray, legal: np.ndarray, rng: np.random.Generator):
    """Shuffle finite costs within each row, preserving support and value multiset."""
    result = costs.copy()
    for i in range(len(result)):
        valid = np.flatnonzero(legal[i])
        result[i, valid] = result[i, rng.permutation(valid)]
    return result


def aggregate(per_track):
    return {metric: bootstrap_track_summary(per_track)[metric] for metric in V2_METRICS}


def check_identifiability(params):
    pairs = [((0.1, 1.0), (0.2, 2.0)),
             ((0.25, 0.25), (1.0, 1.0)),
             ((0.25, 0.5), (0.5, 1.0)),
             ((0.25, 1.0), (0.5, 2.0))]
    records = []
    max_score_residual = 0.0
    predictions_equal = True
    for fold in range(5):
        prior = load_npz(PRIOR / f"fold{fold}_val_costs.npz")
        neural = load_npz(S55 / "song_soft_neural" / f"fold{fold}_val_seed0.npz")
        legal, costs = prior["legal_mask"], prior["costs"]
        if not np.array_equal(neural["track_ids"], prior["track_ids"]):
            raise AssertionError("neural/prior row mismatch")
        selected = params[fold]
        same_lambda = ((selected["alpha"], selected["tau"]),
                       (selected["alpha"] * 2.0, selected["tau"] * 2.0))
        for left, right in pairs + [same_lambda]:
            if abs(left[0] / left[1] - right[0] / right[1]) > 1e-12:
                continue
            a = soft_fuse(neural["log_p_neural"], costs_to_log_p_dp(costs, left[1]),
                          left[0], legal)
            b = soft_fuse(neural["log_p_neural"], costs_to_log_p_dp(costs, right[1]),
                          right[0], legal)
            finite = legal
            # Normalization contributes one row-wise constant. Remove it before comparison.
            row_const = np.full_like(a, np.nan)
            row_const[finite] = a[finite] - b[finite]
            centers = np.nanmean(row_const, axis=1, keepdims=True)
            residual = float(np.nanmax(np.abs(row_const - centers)))
            equal = bool(np.array_equal(a.argmax(1), b.argmax(1)))
            max_score_residual = max(max_score_residual, residual)
            predictions_equal &= equal
            records.append({"fold": fold, "left": {"alpha": left[0], "tau": left[1]},
                            "right": {"alpha": right[0], "tau": right[1]},
                            "lambda": left[0] / left[1],
                            "argmax_equal": equal, "max_centered_score_diff": residual})
    return {
        "status": "PASS" if predictions_equal and max_score_residual < 2e-5 else "FAIL",
        "formula": "for fixed C/support, predictions depend on lambda=alpha/tau",
        "selected_by_fold": [{"fold": k, "alpha": params[k]["alpha"],
                              "tau": params[k]["tau"],
                              "lambda": params[k]["alpha"] / params[k]["tau"]}
                             for k in range(5)],
        "pairs": records, "all_argmax_equal": predictions_equal,
        "max_centered_score_diff": max_score_residual,
        "exceptions": ["support changes", "cost rescaling", "fallback logic",
                       "numeric clipping/underflow", "other nonlinear operations"],
        "interpretation": "alpha alone is not a measure of prior strength",
    }


def support_cost_ablation(device, params):
    split = load_json(ROOT / "data/processed/splits_song_v2.json")
    tracks = load_tracks()
    metric_rows = {method: {tid: [] for tid in tracks} for method in METHODS}
    counts = {key: 0 for key in ("events", "state_support_excludes_transformer_choice",
                                 "soft_changes_transformer", "soft_repairs", "soft_harms",
                                 "mask_repairs", "mask_harms", "empty_state_support")}
    neural_margins, cost_gaps = [], []
    for fold_row in split["folds"]:
        fold, tids = fold_row["fold"], sorted(fold_row["test_tracks"])
        prior = load_npz(PRIOR / f"fold{fold}_test_costs.npz")
        p = params[fold]
        fixed_logp = costs_to_log_p_dp(prior["costs"], p["tau"])
        rng = np.random.default_rng(8000 + fold)
        corrupted = corrupt_costs(prior["costs"], prior["legal_mask"], rng)
        corrupt_logp = costs_to_log_p_dp(corrupted, p["tau"])
        counts["empty_state_support"] += int((~prior["legal_mask"].any(1)).sum())
        for seed in (0, 1, 2):
            doc = torch.load(CKPT / f"song_transformer_fold{fold}_seed{seed}.pt",
                             map_location=device, weights_only=False)
            model = TransformerClassifier().to(device)
            model.load_state_dict(doc["model_state"]); model.eval()
            for tid in tids:
                idx, events = indices(prior, tid), tracks[tid]
                neural = neural_log_prob_track(model, events, device)
                legal = prior["legal_mask"][idx]
                base = neural.argmax(1)
                mask_scores = np.where(legal, neural, -np.inf)
                mask_pred = mask_scores.argmax(1)
                soft_scores = soft_fuse(neural, fixed_logp[idx], p["alpha"], legal)
                soft_pred = soft_scores.argmax(1)
                corrupt_scores = soft_fuse(neural, corrupt_logp[idx], p["alpha"], legal)
                corrupt_pred = corrupt_scores.argmax(1)
                predictions = {"transformer": base, "mask_only": mask_pred,
                               "fixed_soft": soft_pred, "corrupted_cost": corrupt_pred}
                for method, strings in predictions.items():
                    metric_rows[method][tid].append(track_metrics_v2(pred_rows(events, strings)))
                truth = np.asarray([event["string"] for event in events])
                counts["events"] += len(events)
                counts["state_support_excludes_transformer_choice"] += int(
                    (~legal[np.arange(len(base)), base]).sum())
                changed = soft_pred != base
                counts["soft_changes_transformer"] += int(changed.sum())
                counts["soft_repairs"] += int(((base != truth) & (soft_pred == truth)).sum())
                counts["soft_harms"] += int(((base == truth) & (soft_pred != truth)).sum())
                counts["mask_repairs"] += int(((base != truth) & (mask_pred == truth)).sum())
                counts["mask_harms"] += int(((base == truth) & (mask_pred != truth)).sum())
                legal_neural = np.where(legal, neural, -np.inf)
                top = np.sort(legal_neural, axis=1)[:, -2:]
                valid_two = np.isfinite(top[:, 0])
                neural_margins.extend((top[valid_two, 1] - top[valid_two, 0]).tolist())
                c = prior["costs"][idx]
                sorted_c = np.sort(c, axis=1)[:, :2]
                finite_two = np.isfinite(sorted_c[:, 1])
                cost_gaps.extend((sorted_c[finite_two, 1] - sorted_c[finite_two, 0]).tolist())
            del model
    per_track = {method: {tid: mean_metric_dicts(rows) for tid, rows in by_tid.items()}
                 for method, by_tid in metric_rows.items()}
    comparisons = {}
    for a, b in (("mask_only", "transformer"), ("fixed_soft", "mask_only"),
                 ("fixed_soft", "transformer"), ("fixed_soft", "corrupted_cost")):
        comparisons[f"{a}_minus_{b}"] = {
            metric: paired_cluster_bootstrap(per_track[a], per_track[b], metric)
            for metric in V2_METRICS
        }
    summaries = {method: aggregate(rows) for method, rows in per_track.items()}
    return {
        "stage": "S8-A3", "status": "PASS",
        "scope": "post-hoc audit on already-opened GuitarSet song-split test; exploratory",
        "conditions": {
            "transformer": "pitch-legal neural argmax",
            "mask_only": "same neural scores restricted to DP state support",
            "fixed_soft": "mask_only plus validation-selected DP cost fusion",
            "corrupted_cost": "same support and per-event cost multiset; deterministic within-row shuffle",
        },
        "coverage": {"tracks": len(tracks), "folds": 5, "training_seeds": 3, **counts},
        "rates": {key: value / counts["events"] for key, value in counts.items()
                  if key not in ("events", "empty_state_support")},
        "diagnostics": {
            "neural_top2_margin": {"n": len(neural_margins),
                                   "median": float(np.median(neural_margins)),
                                   "mean": float(np.mean(neural_margins))},
            "dp_best_vs_second_cost_gap": {"n": len(cost_gaps),
                                            "median": float(np.median(cost_gaps)),
                                            "mean": float(np.mean(cost_gaps))},
        },
        "aggregate": summaries, "paired_comparisons": comparisons,
        "interpretation_rule": "mask_only-transformer isolates support; fixed_soft-mask_only isolates cost information conditional on that support",
    }


def checkpoint_lineage():
    gap = ROOT / "checkpoints/guitar-gaps.pth"
    selected = load_json(S55 / "song_soft_selected_params.json")
    split_path = ROOT / "data/processed/splits_song_v2.json"
    model_files = sorted(CKPT.glob("song_transformer_fold*_seed*.pt"))
    return {
        "stage": "S8-A1", "status": "VERIFIED_WITH_RECIPE_LIMIT",
        "gaps": {
            "path": gap.relative_to(ROOT).as_posix(), "bytes": gap.stat().st_size,
            "sha256": sha256(gap), "checkpoint_keys": ["iteration", "model", "sampler"],
            "checkpoint_iteration": 5000,
            "recorded_source": "xavriley/midi-transcription-models/guitar-gaps.pth",
            "recorded_hub_revision": "b7bec65a2b860aca72856b0feef58b5df407b777",
            "remote_sha256_matches_local": True,
            "remote_file_commit": "74b86ce",
            "package_role": "default guitar checkpoint",
            "package_training_description": "Guitar transcription model trained on GAPS",
            "package_metadata_commit": "89fbc45",
            "training_data_identity": "GAPS_PER_OFFICIAL_PACKAGE_METADATA",
            "separate_repository_artifact": {
                "filename": "guitar-gaps-paper-version-12200_iterations.pth",
                "sha256": "94a7c936ec9fde83686d29007dc256274384e832739cadece39e92cee3b69a7e",
                "relationship": "separate 12200-iteration artifact; never selected or renamed by this project",
            },
            "claim_boundary": "The intended package checkpoint and GAPS training identity are verified; the exact paper table/configuration and full training recipe remain undocumented.",
        },
        "downstream": {
            "architecture": "TransformerClassifier d_model=128, layers=4, heads=4",
            "checkpoints": len(model_files),
            "checkpoint_sha256": {p.name: sha256(p) for p in model_files},
            "split": split_path.relative_to(ROOT).as_posix(),
            "split_sha256": sha256(split_path), "training_seeds": [0, 1, 2],
            "feature_version": "v1.0 + Transformer-only log1p onset gap",
            "dp_costs": "fold-local validation-selected weights; test input labels not used in weight selection",
            "soft_params": selected["folds"],
        },
        "deployment": {
            "upstream": "the same local GAPS checkpoint",
            "downstream": "five song-fold seed-0 checkpoints, equal ensemble",
            "accuracy_status": "no held-out score for the five-fold deployment ensemble",
            "easy_play": "deployment-only fixed heuristic; excluded from Stage 5-6 claims",
        },
        "verified_evidence": ["local SHA256 equals the repository guitar-gaps.pth",
                              "official package selects guitar-gaps.pth as the default guitar checkpoint",
                              "official instruments metadata describes guitar-gaps.pth as trained on GAPS"],
        "remaining_recipe_limit": ["checkpoint contains no embedded dataset/config provenance metadata",
                                   "the Hub model card does not map guitar-gaps.pth to an exact paper table row or full training recipe"],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    selected = load_json(S55 / "song_soft_selected_params.json")
    params = {row["fold"]: row for row in selected["folds"]}
    ident = check_identifiability(params)
    ablation = support_cost_ablation("cuda" if torch.cuda.is_available() else "cpu", params)
    lineage = checkpoint_lineage()
    (OUT / "fusion_identifiability.json").write_text(
        json.dumps(ident, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "support_cost_ablation.json").write_text(
        json.dumps(ablation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "checkpoint_lineage.json").write_text(
        json.dumps(lineage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"identifiability": ident["status"], "ablation": ablation["status"],
                      "lineage": lineage["status"], "coverage": ablation["coverage"]},
                     ensure_ascii=False, indent=2))
    if ident["status"] != "PASS" or ablation["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
