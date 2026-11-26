"""Score clean-only versus GAPS-augmented backbones on oracle and real GAPS input."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.s8c_c1_cost_intervention import sha256
from scripts.s8c_c3_train import gaps_track
from scripts.s8c_c4_playability import groups
from scripts.s8a_scientific_audit import pred_rows
from baselines.data_io import load_tracks
from evaluation.evaluate_transdp import neural_log_prob_track
from evaluation.stage55_stats import track_metrics_v2
from features.sequence import (EVAL_STRIDE_EVENTS, MAX_WINDOW_EVENTS, collate_windows,
                               merge_window_predictions, prepare_track_windows, split_windows)
from models.transformer import TransformerClassifier

OUT = ROOT / "outputs/stage8/experiments/noise_robustness"
METRICS = ("string_accuracy", "supported_class_track_macro_f1")


def get_model(path, device):
    doc = torch.load(path, map_location=device, weights_only=False)
    model = TransformerClassifier().to(device)
    model.load_state_dict(doc["model_state"])
    model.eval()
    return model


def log_prob_missing_beat(model, events, device):
    """Evaluation-only missingness sentinel: beat sin=cos=0, unlike phase 0."""
    windows = prepare_track_windows(events, max_events=MAX_WINDOW_EVENTS,
                                    stride=EVAL_STRIDE_EVENTS)
    probs = []
    for window in windows:
        altered = dict(window)
        altered["continuous"] = window["continuous"].copy()
        altered["continuous"][:, 1:3] = 0.0
        batch = collate_windows([altered])
        logits = model(batch["pitch_index"].to(device), batch["continuous"].to(device),
                       batch["gap"].to(device), batch["mask"].to(device))
        probs.append(torch.softmax(logits, -1)[0, :len(window["pitch_index"])].cpu().numpy())
    ranges = split_windows(len(events), [event["chord_group"] for event in events],
                           MAX_WINDOW_EVENTS, EVAL_STRIDE_EVENTS)
    merged = merge_window_predictions(probs, ranges, len(events))
    return np.log(np.maximum(merged, 1e-12))


def run(fold, seed, clean, device):
    out = OUT / f"c3_eval_fold{fold['fold']}_seed{seed}.json"
    clean_ckpt = ROOT / f"checkpoints/stage5_5/song_transformer_fold{fold['fold']}_seed{seed}.pt"
    augmented_ckpt = ROOT / f"checkpoints/stage8/noise_robustness/fold{fold['fold']}_seed{seed}.pt"
    if not augmented_ckpt.exists():
        raise RuntimeError(f"Missing augmented model {augmented_ckpt}")
    hashes = {"clean": sha256(clean_ckpt), "augmented": sha256(augmented_ckpt)}
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        if old["checkpoint_sha256"] == hashes and old.get("evaluation_protocol_version") == 2:
            print(f"verified existing {out.name}", flush=True)
            return
    models = {"clean_only": get_model(clean_ckpt, device),
              "gaps_augmented": get_model(augmented_ckpt, device)}
    rows = []
    calibration = json.loads((OUT / f"c3_train_noise_fold{fold['fold']}.json").read_text(encoding="utf-8"))
    onset_q = calibration["signed_onset_error_quantiles_sec"]
    onset_sigma = max(abs(onset_q[0]), abs(onset_q[4])) / 1.645
    with torch.no_grad():
        for tid in sorted(fold["test_tracks"]):
            truth = clean[tid]
            gaps, counts = gaps_track(tid, truth)
            if not gaps:
                raise RuntimeError(f"Empty GAPS input: {tid}")
            matched_truth_indices = sorted({event["truth_index"] for event in gaps
                                            if event["truth_index"] is not None})
            beat_zero = [{**event, "beat_phase": 0.0} for event in truth]
            local_seed = int.from_bytes(hashlib.sha256(tid.encode()).digest()[:8], "big")
            rng = np.random.default_rng(84000 + local_seed)
            order_permuted = []
            by_group = {}
            for event in truth:
                by_group.setdefault(event["chord_group"], []).append(event)
            for event_group in by_group.values():
                order_permuted.extend(event_group[i] for i in rng.permutation(len(event_group)))
            jittered = [{**event, "onset": max(0.0, event["onset"] + float(rng.normal(0, onset_sigma)))}
                        for event in truth]
            jittered.sort(key=lambda event: (event["onset"], event["pitch"]))
            jitter_groups = groups(jittered, .03)
            counts_by_group = {}
            for group in jitter_groups:
                counts_by_group[group] = counts_by_group.get(group, 0) + 1
            for i, event in enumerate(jittered):
                event["chord_group"] = jitter_groups[i]
                event["chord_size"] = counts_by_group[jitter_groups[i]]
            for input_name, events in (("oracle", truth), ("oracle_matched", truth),
                                       ("oracle_beat_zero", beat_zero),
                                       ("oracle_beat_missing_sentinel", truth),
                                       ("oracle_group_order_permuted", order_permuted),
                                       ("oracle_onset_jitter", jittered), ("real_gaps", gaps)):
                selected = (matched_truth_indices if input_name == "oracle_matched" else
                            [i for i, event in enumerate(events) if event["string"] >= 0])
                if not selected:
                    continue
                selected_events = [events[i] for i in selected]
                for method, model in models.items():
                    scores = (log_prob_missing_beat(model, events, device)
                              if input_name == "oracle_beat_missing_sentinel" else
                              neural_log_prob_track(model, events, device))
                    predictions = scores.argmax(1)[selected]
                    metric = track_metrics_v2(pred_rows(selected_events, predictions))
                    rows.append({"track_id": tid, "input": input_name, "method": method,
                                 "matched_scored": len(selected), "truth_count": len(truth),
                                 "gaps_counts": counts if input_name == "real_gaps" else None,
                                 "metrics": {m: metric[m] for m in METRICS}})
    doc = {"stage": "S8-C3", "evaluation_protocol_version": 2,
           "fold": fold["fold"], "training_seed": seed,
           "scope": "GuitarSet song test folds reused historically; real GAPS input but not independent data",
           "checkpoint_sha256": hashes, "test_labels_used_for_selection": False,
           "stress": {"beat_zero": "set beat phase 0 with original notes and order",
                      "beat_missing_sentinel": "evaluation-only sin=cos=0; distinct from zero phase, not trained as a feature",
                      "order": "deterministic random within original chord groups",
                      "onset_jitter_sigma_sec": onset_sigma,
                      "onset_jitter_source": "training-fold GAPS signed onset 5th/95th quantiles"},
           "scoring": "oracle all true notes; oracle_matched and GAPS use identical pitch/onset-matched truth notes; unmatched insertions remain context without pseudo-label; missed truth separately counted",
           "per_track": rows}
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"completed {out.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fold", type=int, choices=range(5), default=0)
    ap.add_argument("--seed", type=int, choices=range(3), default=0)
    args = ap.parse_args()
    clean = load_tracks()
    split = json.loads((ROOT / "data/processed/splits_song_v2.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    jobs = [(fold, seed) for fold in split["folds"] for seed in range(3)] if args.all else [
        (split["folds"][args.fold], args.seed)]
    for fold, seed in jobs:
        run(fold, seed, clean, device)


if __name__ == "__main__":
    main()
