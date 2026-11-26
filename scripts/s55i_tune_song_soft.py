"""S5.5-I-C: select fold-level soft-fusion alpha/tau on validation only."""
from __future__ import annotations

import json
import math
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
from evaluation.stage55_stats import mean_metric_dicts, track_metrics_v2  # noqa: E402
from models.prior_fusion import soft_fuse  # noqa: E402
from models.transformer import TransformerClassifier  # noqa: E402

OUT = ROOT / "outputs/stage5_5"
CKPT = ROOT / "checkpoints/stage5_5"
PRIOR = OUT / "song_soft_priors"
NEURAL = OUT / "song_soft_neural"


def load_rows(path):
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def rows_for_track(data, tid):
    idx = np.where(data["track_ids"] == tid)[0]
    idx = idx[np.argsort(data["event_idx"][idx])]
    return idx


def pred_rows(events, strings):
    return [{"event_idx": i, "chord_group": e["chord_group"], "pitch": e["pitch"],
             "true_string": e["string"], "pred_string": int(s),
             "pred_fret": int(e["pitch"] - OPEN_PITCH[int(s)])}
            for i, (e, s) in enumerate(zip(events, strings))]


def build_neural_cache(k, seed, tids, tracks, device):
    path = NEURAL / f"fold{k}_val_seed{seed}.npz"
    ckpt = torch.load(CKPT / f"song_transformer_fold{k}_seed{seed}.pt",
                      map_location=device, weights_only=False)
    model = TransformerClassifier().to(device)
    model.load_state_dict(ckpt["model_state"]); model.eval()
    all_tids, all_eidx, all_logp = [], [], []
    for tid in sorted(tids):
        logp = neural_log_prob_track(model, tracks[tid], device)
        all_tids.extend([tid] * len(logp)); all_eidx.extend(range(len(logp))); all_logp.append(logp)
    np.savez_compressed(path, track_ids=np.asarray(all_tids, dtype=object),
                        event_idx=np.asarray(all_eidx, dtype=np.int32),
                        log_p_neural=np.concatenate(all_logp).astype(np.float32))
    return path


def candidate_grid(protocol):
    rows = []
    for alpha in protocol["grid"]["alpha"]:
        taus = [1.0] if alpha == 0 else protocol["grid"]["tau"]
        rows.extend((float(alpha), float(tau)) for tau in taus)
    return rows


def main(device):
    protocol = json.loads((OUT / "song_soft_protocol.json").read_text(encoding="utf-8"))
    split = json.loads((ROOT / "data/processed/splits_song_v2.json").read_text(encoding="utf-8"))
    tracks = load_tracks(); NEURAL.mkdir(parents=True, exist_ok=True)
    grid_output, selected = [], []
    alpha_zero_exact = True
    started = time.time()
    for fold in split["folds"]:
        k, tids = fold["fold"], sorted(fold["val_tracks"])
        prior = load_rows(PRIOR / f"fold{k}_val_costs.npz")
        neural = []
        for seed in protocol["seeds"]:
            path = build_neural_cache(k, seed, tids, tracks, device)
            neural.append(load_rows(path))
            print(f"cached fold={k} val seed={seed}", flush=True)
        fold_rows = []
        for alpha, tau in candidate_grid(protocol):
            logp_dp = costs_to_log_p_dp(prior["costs"], tau)
            per_seed_by_track = []
            for seed_index, seed in enumerate(protocol["seeds"]):
                if not np.array_equal(neural[seed_index]["track_ids"], prior["track_ids"]):
                    raise AssertionError(f"fold {k} seed {seed}: neural/prior track order mismatch")
                if not np.array_equal(neural[seed_index]["event_idx"], prior["event_idx"]):
                    raise AssertionError(f"fold {k} seed {seed}: neural/prior event order mismatch")
                # alpha=0 is the exact pure-Transformer baseline and must bypass
                # the DP state-feasibility support as well as its numeric values.
                if alpha == 0:
                    fused = neural[seed_index]["log_p_neural"].copy()
                else:
                    fused = soft_fuse(neural[seed_index]["log_p_neural"], logp_dp, alpha,
                                      prior["legal_mask"])
                if alpha == 0:
                    alpha_zero_exact &= bool(np.array_equal(
                        fused.argmax(-1), neural[seed_index]["log_p_neural"].argmax(-1)))
                per_track = {}
                for tid in tids:
                    idx = rows_for_track(prior, tid)
                    per_track[tid] = track_metrics_v2(
                        pred_rows(tracks[tid], fused[idx].argmax(-1)))
                per_seed_by_track.append(per_track)
            three_seed = {tid: mean_metric_dicts([row[tid] for row in per_seed_by_track]) for tid in tids}
            row = {
                "fold": k, "alpha": alpha, "tau": tau,
                "validation_tracks": len(tids),
                "string_accuracy": float(np.mean([x["string_accuracy"] for x in three_seed.values()])),
                "supported_class_track_macro_f1": float(np.mean([
                    x["supported_class_track_macro_f1"] for x in three_seed.values()])),
                "chord_exact_acc": float(np.mean([x["chord_exact_acc"] for x in three_seed.values()
                                                  if x["chord_exact_acc"] is not None])),
                "conflict_rate": float(np.mean([x["conflict_rate"] for x in three_seed.values()
                                                if x["conflict_rate"] is not None])),
            }
            fold_rows.append(row); grid_output.append(row)
        winner = sorted(fold_rows, key=lambda x: (
            -x["supported_class_track_macro_f1"], -x["string_accuracy"],
            x["alpha"], abs(math.log2(x["tau"]))))[0]
        selected.append(winner)
        print(f"selected fold={k}: alpha={winner['alpha']} tau={winner['tau']} "
              f"F1={winner['supported_class_track_macro_f1']:.6f} "
              f"acc={winner['string_accuracy']:.6f}", flush=True)
    grid_json = {
        "stage": "S5.5-I-C", "selection_data": "fold-local validation only",
        "test_labels_used": False, "grid": protocol["grid"], "rows": grid_output,
        "alpha_zero_prediction_exact": alpha_zero_exact,
        "elapsed_sec": time.time() - started,
    }
    selected_json = {
        "stage": "S5.5-I-C", "status": "frozen_before_test",
        "selection_rule": protocol["selection"], "folds": selected,
        "test_labels_used": False,
        "alpha_zero_prediction_exact": alpha_zero_exact,
    }
    (OUT / "song_soft_grid.json").write_text(json.dumps(grid_json, indent=2), encoding="utf-8")
    (OUT / "song_soft_selected_params.json").write_text(
        json.dumps(selected_json, indent=2), encoding="utf-8")
    print(json.dumps({"pass": alpha_zero_exact, "selected": selected,
                      "grid_rows": len(grid_output)}))
    if not alpha_zero_exact:
        raise SystemExit(1)


if __name__ == "__main__":
    main("cuda" if torch.cuda.is_available() else "cpu")
