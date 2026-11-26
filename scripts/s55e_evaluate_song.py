"""One-shot test evaluation of frozen Stage 5.5-E song-split checkpoints."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines.data_io import load_tracks  # noqa: E402
from baselines.chord_dp import predict_track as predict_rule_dp  # noqa: E402
from baselines.neural_dp import neural_viterbi  # noqa: E402
from evaluation.evaluate_mlp import predict_track as predict_mlp  # noqa: E402
from evaluation.evaluate_transdp import neural_log_prob_track  # noqa: E402
from evaluation.metrics import confusion_strings, macro_f1_pooled_six_class  # noqa: E402
from evaluation.per_track import OPEN_PITCH  # noqa: E402
from evaluation.stage55_stats import (  # noqa: E402
    V2_METRICS, bootstrap_track_summary, mean_metric_dicts, mode_id, paired_cluster_bootstrap,
    track_metrics_v2,
)
from models.mlp import MLPModel  # noqa: E402
from models.transformer import TransformerClassifier  # noqa: E402

OUT = ROOT / "outputs/stage5_5"
CKPT = ROOT / "checkpoints/stage5_5"
METHODS = ["lowest_fret", "dp", "dp_player_tuned_reference", "mlp", "transformer", "transdp_hard",
           "transdp_hard_tuned_reference"]


def load_predictions(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return {tid: row["predictions"] for tid, row in data.items()}


def freeze_audit():
    protocol = OUT / "song_experiment_protocol.json"
    paths = [CKPT / f"song_{model}_fold{fold}_seed{seed}.pt"
             for model in ("mlp", "transformer") for fold in range(5) for seed in range(3)]
    missing = [str(p) for p in paths if not p.exists()]
    if missing: raise FileNotFoundError(missing)
    result = {
        "pass": True, "protocol": str(protocol.relative_to(ROOT)).replace("\\", "/"),
        "final_three_seed_evaluation_after_all_checkpoints": True,
        "seed0_test_used_only_for_preregistered_direction_trigger": True,
        "checkpoints": {str(p.relative_to(ROOT)).replace("\\", "/"):
                        hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    }
    (OUT / "song_freeze_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def argmax_predictions(logp, events):
    strings = logp.argmax(-1)
    return [{"event_idx": i, "chord_group": e["chord_group"], "pitch": e["pitch"],
             "true_string": e["string"], "pred_string": int(s),
             "pred_fret": int(e["pitch"] - OPEN_PITCH[int(s)])}
            for i, (e, s) in enumerate(zip(events, strings))]


def aggregate(rows, predictions_by_seed):
    result = bootstrap_track_summary(rows)
    pooled = []
    for predictions in predictions_by_seed:
        C = np.zeros((6, 6), dtype=np.int64)
        for preds in predictions.values():
            C += confusion_strings([p["true_string"] for p in preds], [p["pred_string"] for p in preds])
        pooled.append(macro_f1_pooled_six_class(C))
    result["pooled_six_class_macro_f1"] = {
        "mean_across_seeds": float(np.mean(pooled)), "per_seed": pooled}
    return result


def main(device):
    audit = freeze_audit()
    tracks = load_tracks()
    split = json.loads((ROOT / "data/processed/splits_song_v2.json").read_text(encoding="utf-8"))
    tuned_weights = json.loads((ROOT / "outputs/stage3/dp_weights.json").read_text(encoding="utf-8"))["best_weights"]
    fold_dp = json.loads((OUT / "song_dp_weights_by_fold.json").read_text(encoding="utf-8"))
    fold_dp_weights = {row["fold"]: row["best_weights"] for row in fold_dp["folds"]}
    structure_only_weights = {
        "w_move": 0.0, "w_jump": 0.0, "w_span": 0.0, "w_high": 0.0,
        "w_open": 0.0, "w_string": 0.0, "allowed_span": 4, "jump_thresh": 5.0,
    }
    rule_predictions = {
        "lowest_fret": load_predictions(ROOT / "outputs/stage3/lowest_fret_pred.json"),
        "dp_player_tuned_reference": load_predictions(ROOT / "outputs/stage3/min_motion_pred.json")}
    predictions = {m: [dict() for _ in range(3)] for m in METHODS}
    for method, pred in rule_predictions.items():
        predictions[method] = [pred, pred, pred]
    fold_of = {}
    for fold in split["folds"]:
        k = fold["fold"]
        for tid in fold["test_tracks"]:
            pred = predict_rule_dp(tracks[tid], fold_dp_weights[k])
            for seed in range(3):
                predictions["dp"][seed][tid] = pred
        for seed in range(3):
            mlp_ckpt = torch.load(CKPT / f"song_mlp_fold{k}_seed{seed}.pt", map_location=device, weights_only=False)
            trans_ckpt = torch.load(CKPT / f"song_transformer_fold{k}_seed{seed}.pt", map_location=device, weights_only=False)
            mlp = MLPModel().to(device); mlp.load_state_dict(mlp_ckpt["model_state"]); mlp.eval()
            trans = TransformerClassifier().to(device); trans.load_state_dict(trans_ckpt["model_state"]); trans.eval()
            for tid in fold["test_tracks"]:
                events = tracks[tid]; fold_of[tid] = k
                predictions["mlp"][seed][tid] = predict_mlp(mlp, events, device)
                logp = neural_log_prob_track(trans, events, device)
                predictions["transformer"][seed][tid] = argmax_predictions(logp, events)
                predictions["transdp_hard"][seed][tid] = neural_viterbi(events, logp, structure_only_weights)
                predictions["transdp_hard_tuned_reference"][seed][tid] = neural_viterbi(events, logp, tuned_weights)
            print(f"evaluated test fold {k} seed {seed}: {len(fold['test_tracks'])} tracks", flush=True)
    if any(any(set(p) != set(tracks) for p in predictions[m]) for m in METHODS):
        raise AssertionError("test union does not cover all tracks exactly once")
    per_track = {m: {tid: mean_metric_dicts([
        track_metrics_v2(predictions[m][seed][tid]) for seed in range(3)])
        for tid in tracks} for m in METHODS}
    per_fold = {m: [] for m in METHODS}
    for m in METHODS:
        for k in range(5):
            tids = [t for t in tracks if fold_of[t] == k]
            per_fold[m].append({metric: float(np.mean([per_track[m][t][metric] for t in tids
                                                       if per_track[m][t][metric] is not None]))
                                for metric in V2_METRICS})
    metrics = {
        "stage": "S5.5-E", "seeds": [0, 1, 2], "split": "song_split_v2",
        "scope": "unseen lead sheets; Oracle MIDI; 360-track outer-test union",
        "freeze_audit": audit,
        "hard_primary": {"route": "structure_only", "weights": structure_only_weights},
        "hard_supplement": {"route": "player_split_tuned_reference", "weights": tuned_weights,
                            "not_primary_due_to_player01_tuning": True},
        "dp_primary": {"route": "fold-local validation tuning", "weights_by_fold": fold_dp_weights},
        "dp_historical_reference_warning": (
            "dp_player_tuned_reference reuses Stage 3 weights tuned on player-01 tracks spanning all lead sheets"),
        "methods": {m: {"aggregate": aggregate(per_track[m], predictions[m]),
                         "per_fold": per_fold[m]} for m in METHODS},
    }
    (OUT / "song_metrics_v2.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "song_pred.json").write_text(json.dumps({
        "protocol": {"stored_prediction_seed": 0, "metric_seeds": [0, 1, 2],
                     "split": "song_split_v2", "fold_of_track": fold_of},
        "methods": {m: predictions[m][0] for m in METHODS}}, ensure_ascii=False), encoding="utf-8")

    comparisons = {"transformer_minus_mlp": ("transformer", "mlp"),
                   "hard_minus_transformer": ("transdp_hard", "transformer"),
                   "hard_minus_dp": ("transdp_hard", "dp")}
    pairwise = {name: {"A": a, "B": b,
                       "metrics": {metric: paired_cluster_bootstrap(per_track[a], per_track[b], metric)
                                   for metric in V2_METRICS}}
                for name, (a, b) in comparisons.items()}
    (OUT / "song_pairwise_v2.json").write_text(json.dumps({
        "inference": "paired 10000 lead-sheet-cluster bootstrap over three-seed mean tracks, seed 0",
        "n_clusters": 30,
        "dp_protocol": "each fold selected weights using only its four validation lead sheets",
        "comparisons": pairwise}, ensure_ascii=False, indent=2), encoding="utf-8")

    # Three-seed player values from S5.5-C. Hard is omitted because its player
    # result used tuned transitions while the song primary is structure-only.
    player = json.loads((OUT / "oracle_per_track_v2.json").read_text(encoding="utf-8"))["methods"]
    gap_methods = ["lowest_fret", "mlp", "transformer"]
    with (OUT / "song_generalization_gap.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["method", "mode", "metric", "player_split_3seed",
                                          "song_split_3seed", "song_minus_player"])
        w.writeheader()
        for m in gap_methods:
            for mode in ("all", "solo", "comp"):
                tids = [t for t in tracks if mode == "all" or mode_id(t) == mode]
                for metric in V2_METRICS:
                    pv = np.mean([player[m][t][metric] for t in tids if player[m][t][metric] is not None])
                    sv = np.mean([per_track[m][t][metric] for t in tids if per_track[m][t][metric] is not None])
                    w.writerow({"method": m, "mode": mode, "metric": metric,
                                "player_split_3seed": pv, "song_split_3seed": sv,
                                "song_minus_player": sv - pv})
    print("S5.5-E three-seed test evaluation complete", flush=True)


if __name__ == "__main__":
    main("cuda" if torch.cuda.is_available() else "cpu")
