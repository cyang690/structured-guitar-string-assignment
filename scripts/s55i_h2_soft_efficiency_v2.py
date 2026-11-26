"""S5.5-I-F: v2 soft-prior data-efficiency analysis using existing seed-0 checkpoints."""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines.data_io import load_player_split, load_tracks  # noqa: E402
from baselines.dp_marginal import costs_to_log_p_dp  # noqa: E402
from evaluation.evaluate_transdp import neural_log_prob_track, track_prior_rows  # noqa: E402
from evaluation.per_track import OPEN_PITCH  # noqa: E402
from evaluation.stage55_stats import (V2_METRICS, bootstrap_track_summary, lead_sheet_id,
                                      paired_cluster_bootstrap, player_id,
                                      track_metrics_v2)  # noqa: E402
from models.prior_fusion import soft_fuse  # noqa: E402
from models.transformer import TransformerClassifier  # noqa: E402

OUT = ROOT / "outputs/stage5_5"
S3 = ROOT / "outputs/stage3"
S5 = ROOT / "outputs/stage5"
LEVELS = [10, 25, 50, 100]
ALPHA, TAU = 0.25, 0.5


def checkpoint(level, fold):
    if level == 100:
        return ROOT / f"checkpoints/stage5/trans_fold{fold}_seed0.pt"
    return ROOT / f"checkpoints/stage5/e2/trans_fold{fold}_seed0_p{level}.pt"


def pred_rows(events, strings):
    return [{"event_idx": i, "chord_group": e["chord_group"], "pitch": e["pitch"],
             "true_string": e["string"], "pred_string": int(s),
             "pred_fret": int(e["pitch"] - OPEN_PITCH[int(s)])}
            for i, (e, s) in enumerate(zip(events, strings))]


def subset(rows, excluded_player=None):
    return {tid: row for tid, row in rows.items()
            if excluded_player is None or player_id(tid) != excluded_player}


def h2_contrast(per_level, metric, excluded_player=None, n_boot=10000, seed=0):
    tids = sorted(set.intersection(*(set(per_level[level]["soft"]) for level in LEVELS)))
    if excluded_player is not None:
        tids = [tid for tid in tids if player_id(tid) != excluded_player]
    per_track = {}
    for tid in tids:
        gains = {level: per_level[level]["soft"][tid][metric] -
                         per_level[level]["transformer"][tid][metric] for level in LEVELS}
        per_track[tid] = 0.5 * (gains[10] + gains[25]) - 0.5 * (gains[50] + gains[100])
    grouped = defaultdict(list)
    for tid, value in per_track.items():
        grouped[lead_sheet_id(tid)].append(value)
    clusters = np.asarray([np.mean(grouped[key]) for key in sorted(grouped)], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(clusters), size=(n_boot, len(clusters)))
    boot = clusters[idx].mean(axis=1)
    ci = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
    return {"metric": metric, "definition": "mean(gain_10,gain_25)-mean(gain_50,gain_100)",
            "n_tracks": len(tids), "n_lead_sheet_clusters": len(clusters),
            "mean": float(np.mean(list(per_track.values()))), "ci95": ci,
            "ci_excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
            "supports_larger_low_data_gain": bool(ci[0] > 0)}


def main(device):
    tracks = load_tracks()
    prior = np.load(S3 / "dp_prior.npz", allow_pickle=True)
    log_p_dp = costs_to_log_p_dp(prior["costs"], TAU)
    tids_all, eidx_all, legal_all = prior["track_ids"], prior["event_idx"], prior["legal_mask"]
    per_level, seed0_preds = {}, {}
    started = time.time()
    for level in LEVELS:
        per_level[level] = {"transformer": {}, "soft": {}}
        seed0_preds[level] = {"transformer": {}, "soft": {}}
        for fold in range(6):
            ckpt = torch.load(checkpoint(level, fold), map_location=device, weights_only=False)
            model = TransformerClassifier().to(device)
            model.load_state_dict(ckpt["model_state"]); model.eval()
            for tid in sorted(load_player_split(fold)["test"]):
                events = tracks[tid]
                neural = neural_log_prob_track(model, events, device)
                dp, legal = track_prior_rows(tids_all, eidx_all, log_p_dp, legal_all,
                                             tid, len(events))
                pure = pred_rows(events, neural.argmax(-1))
                soft = pred_rows(events, soft_fuse(neural, dp, ALPHA, legal).argmax(-1))
                per_level[level]["transformer"][tid] = track_metrics_v2(pure)
                per_level[level]["soft"][tid] = track_metrics_v2(soft)
                seed0_preds[level]["transformer"][tid] = pure
                seed0_preds[level]["soft"][tid] = soft
            print(f"level={level} fold={fold} complete", flush=True)
    results = {"stage": "S5.5-I-F", "scope": "player split; seed 0; Oracle MIDI",
               "alpha": ALPHA, "tau": TAU, "levels": {},
               "limitations": ["single training seed", "player split",
                               "alpha/tau inherited from Stage 5 validation"]}
    for level in LEVELS:
        results["levels"][str(level)] = {}
        for scope, excluded in (("all_six_players", None), ("five_player_confirmatory", "01")):
            trows = subset(per_level[level]["transformer"], excluded)
            srows = subset(per_level[level]["soft"], excluded)
            results["levels"][str(level)][scope] = {
                "transformer": bootstrap_track_summary(trows),
                "soft": bootstrap_track_summary(srows),
                "soft_minus_transformer": {metric: paired_cluster_bootstrap(
                    srows, trows, metric) for metric in V2_METRICS},
            }
    results["h2_contrast"] = {
        "all_six_players": {metric: h2_contrast(per_level, metric) for metric in
                            ("string_accuracy", "supported_class_track_macro_f1")},
        "five_player_confirmatory": {metric: h2_contrast(per_level, metric, "01") for metric in
                                     ("string_accuracy", "supported_class_track_macro_f1")},
    }
    results["coverage"] = {"levels": LEVELS, "tracks_per_level": 360,
                           "events_per_level": sum(len(x) for x in tracks.values()),
                           "model_runs": 24}
    results["elapsed_sec"] = time.time() - started
    (OUT / "h2_soft_efficiency_v2.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "h2_soft_efficiency_pred.json").write_text(
        json.dumps({"protocol": {"alpha": ALPHA, "tau": TAU, "seed": 0},
                    "levels": seed0_preds}, ensure_ascii=False), encoding="utf-8")
    summary = {str(level): {metric: results["levels"][str(level)]["all_six_players"]
                           ["soft_minus_transformer"][metric]["raw_track_mean_diff"]
                           for metric in ("string_accuracy", "supported_class_track_macro_f1")}
               for level in LEVELS}
    print(json.dumps({"pass": True, "gains": summary,
                      "h2_contrast": results["h2_contrast"]}))


if __name__ == "__main__":
    main("cuda" if torch.cuda.is_available() else "cpu")
