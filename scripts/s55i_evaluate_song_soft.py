"""S5.5-I-D/E: one-shot test evaluation of validation-selected song soft priors."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines.data_io import load_tracks  # noqa: E402
from baselines.dp_marginal import costs_to_log_p_dp  # noqa: E402
from evaluation.evaluate_transdp import neural_log_prob_track  # noqa: E402
from evaluation.per_track import OPEN_PITCH  # noqa: E402
from evaluation.stage55_stats import (V2_METRICS, bootstrap_track_summary,
                                      mean_metric_dicts, mode_id,
                                      paired_cluster_bootstrap, track_metrics_v2)  # noqa: E402
from models.prior_fusion import soft_fuse  # noqa: E402
from models.transformer import TransformerClassifier  # noqa: E402

OUT = ROOT / "outputs/stage5_5"
CKPT = ROOT / "checkpoints/stage5_5"
PRIOR = OUT / "song_soft_priors"


def pred_rows(events, strings):
    return [{"event_idx": i, "chord_group": e["chord_group"], "pitch": e["pitch"],
             "true_string": e["string"], "pred_string": int(s),
             "pred_fret": int(e["pitch"] - OPEN_PITCH[int(s)])}
            for i, (e, s) in enumerate(zip(events, strings))]


def load_prior(path):
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def indices(data, tid):
    idx = np.where(data["track_ids"] == tid)[0]
    return idx[np.argsort(data["event_idx"][idx])]


def aggregate_by_mode(per_track):
    result = {"all": bootstrap_track_summary(per_track)}
    for mode in ("solo", "comp"):
        subset = {tid: row for tid, row in per_track.items() if mode_id(tid) == mode}
        result[mode] = bootstrap_track_summary(subset)
    return result


def main(device):
    selected = json.loads((OUT / "song_soft_selected_params.json").read_text(encoding="utf-8"))
    if selected.get("status") != "frozen_before_test" or not selected.get("alpha_zero_prediction_exact"):
        raise RuntimeError("validation selection is not frozen/passing")
    params = {row["fold"]: row for row in selected["folds"]}
    split = json.loads((ROOT / "data/processed/splits_song_v2.json").read_text(encoding="utf-8"))
    tracks = load_tracks(); seeds = [0, 1, 2]
    metric_seeds = {m: {tid: [] for tid in tracks} for m in ("transformer", "soft")}
    seed0_preds = {"transformer": {}, "soft": {}}
    fold_of = {}; event_audit = {"transformer": 0, "soft": 0}
    started = time.time()
    for fold in split["folds"]:
        k, tids = fold["fold"], sorted(fold["test_tracks"])
        prior = load_prior(PRIOR / f"fold{k}_test_costs.npz")
        p = params[k]
        logp_dp = costs_to_log_p_dp(prior["costs"], p["tau"])
        for seed in seeds:
            ckpt = torch.load(CKPT / f"song_transformer_fold{k}_seed{seed}.pt",
                              map_location=device, weights_only=False)
            model = TransformerClassifier().to(device)
            model.load_state_dict(ckpt["model_state"]); model.eval()
            for tid in tids:
                idx = indices(prior, tid); events = tracks[tid]
                neural = neural_log_prob_track(model, events, device)
                pure = pred_rows(events, neural.argmax(-1))
                fused = soft_fuse(neural, logp_dp[idx], p["alpha"], prior["legal_mask"][idx])
                soft = pred_rows(events, fused.argmax(-1))
                metric_seeds["transformer"][tid].append(track_metrics_v2(pure))
                metric_seeds["soft"][tid].append(track_metrics_v2(soft))
                if seed == 0:
                    seed0_preds["transformer"][tid] = pure
                    seed0_preds["soft"][tid] = soft
                    event_audit["transformer"] += len(pure); event_audit["soft"] += len(soft)
                fold_of[tid] = k
            print(f"evaluated fold={k} seed={seed}: {len(tids)} tracks", flush=True)
    per_track = {m: {tid: mean_metric_dicts(rows) for tid, rows in by_tid.items()}
                 for m, by_tid in metric_seeds.items()}
    existing = json.loads((OUT / "song_metrics_v2.json").read_text(encoding="utf-8"))
    regression = {}
    for metric in V2_METRICS:
        new = aggregate_by_mode(per_track["transformer"])["all"][metric]["mean"]
        old = existing["methods"]["transformer"]["aggregate"][metric]["mean"]
        regression[metric] = {"new": new, "frozen": old, "abs_diff": abs(new - old),
                              "pass": abs(new - old) < 1e-12}
    if not all(row["pass"] for row in regression.values()):
        raise AssertionError("pure Transformer regression mismatch")
    pairwise = {metric: paired_cluster_bootstrap(per_track["soft"], per_track["transformer"], metric)
                for metric in V2_METRICS}
    per_fold = {m: [] for m in per_track}
    for method in per_track:
        for k in range(5):
            tids = [tid for tid in tracks if fold_of[tid] == k]
            per_fold[method].append({metric: float(np.mean([
                per_track[method][tid][metric] for tid in tids
                if per_track[method][tid][metric] is not None])) for metric in V2_METRICS})
    metrics = {
        "stage": "S5.5-I-D", "scope": "unseen lead sheets; Oracle MIDI; 360 tracks",
        "seeds": seeds, "selected_params": selected["folds"],
        "methods": {m: {"aggregate_by_mode": aggregate_by_mode(rows), "per_fold": per_fold[m]}
                    for m, rows in per_track.items()},
        "pure_transformer_regression": regression,
        "coverage": {"tracks": len(tracks), "events_seed0": event_audit,
                     "events_all_seeds_per_method": 3 * event_audit["soft"]},
        "elapsed_sec": time.time() - started,
    }
    pair = {
        "stage": "S5.5-I-E", "comparison": "soft_minus_transformer",
        "inference": "paired 10000 lead-sheet-cluster bootstrap over three-seed mean tracks, seed 0",
        "n_clusters": 30, "metrics": pairwise,
    }
    pred = {"protocol": {"stored_seed": 0, "metric_seeds": seeds, "fold_of_track": fold_of,
                          "selected_params": selected["folds"]}, "methods": seed0_preds}
    (OUT / "song_soft_metrics_v2.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "song_soft_pairwise_v2.json").write_text(
        json.dumps(pair, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "song_soft_pred.json").write_text(
        json.dumps(pred, ensure_ascii=False), encoding="utf-8")
    with (OUT / "song_soft_main_table.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f); writer.writerow(["method", *V2_METRICS])
        for method in ("transformer", "soft"):
            agg = metrics["methods"][method]["aggregate_by_mode"]["all"]
            writer.writerow([method, *[agg[m]["mean"] for m in V2_METRICS]])
    primary = {m: {"mean": metrics["methods"][m]["aggregate_by_mode"]["all"][x]["mean"]
                   for x in ("string_accuracy", "supported_class_track_macro_f1")}
               for m in ("transformer", "soft")}
    print(json.dumps({"pass": True, "primary": primary,
                      "pairwise_primary": {x: pairwise[x] for x in
                                           ("string_accuracy", "supported_class_track_macro_f1")}}))


if __name__ == "__main__":
    main("cuda" if torch.cuda.is_available() else "cpu")
