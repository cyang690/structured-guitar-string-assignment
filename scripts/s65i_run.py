"""Frozen Stage 6.5 diagnostic inference; resumable by condition/fold/seed."""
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from baselines.chord_dp import enumerate_states
from baselines.dp_marginal import costs_to_log_p_dp, min_marginal_costs
from baselines.legal_strings import is_playable
from evaluation.evaluate_transdp import neural_log_prob_track
from evaluation.note_matching import match_notes
from evaluation.per_track import OPEN_PITCH
from models.prior_fusion import soft_fuse
from models.transformer import TransformerClassifier
from s6e_downstream_eval import (build_fold_of_track, convert_gaps_to_downstream,
                                 load_fold_configs, load_gaps_events,
                                 load_truth_by_track)
from s65_conditions import build_conditions

OUT = ROOT / "outputs/stage6_5_i"
CONDITIONS = ("O_full", "O_detected", "G_base", "G_no_extra",
              "G_restore_features", "G_restore_duration",
              "G_restore_beat_phase", "G_restore_onset")
SEEDS = (0, 1, 2)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def paths_to_freeze():
    base = [ROOT / p for p in (
        "data/processed/events_all.jsonl", "data/processed/splits_song_v2.json",
        "outputs/stage5_5/song_dp_weights_by_fold.json",
        "outputs/stage5_5/song_soft_selected_params.json",
        "outputs/stage6/input_manifest.json", "outputs/stage6/end_to_end_main_table.csv")]
    base += sorted((ROOT / "checkpoints/stage5_5").glob("song_transformer_fold*_seed*.pt"))
    base += sorted((ROOT / "outputs/stage6/gaps_events/comp").glob("*.json"))
    return base


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "condition_predictions").mkdir(exist_ok=True)
    truth = load_truth_by_track()
    tracks = sorted(t for t in truth if t.endswith("_comp"))
    assert len(tracks) == 180
    fixed = {}
    for tid in tracks:
        gaps = load_gaps_events(tid)
        ds = convert_gaps_to_downstream(gaps)
        assert len(ds) == len(gaps)
        assert [e["event_id"] for e in ds] == [e["event_id"] for e in gaps], tid
        match = match_notes(truth[tid], gaps, track_id=tid, onset_tolerance=.05)
        assert match.n_matched > 0
        pairs = [{"truth_index": p.truth_index, "pred_index": p.pred_index,
                  "onset_error": p.onset_error, "truth_event_id": p.truth_event_id,
                  "pred_event_id": p.pred_event_id} for p in match.matched]
        cond = build_conditions(truth[tid], ds, pairs)
        assert cond["G_base"] == [{**e, "_source_index": i, "_event_key": f"g:{i}"}
                                   for i, e in enumerate(ds)]
        fixed[tid] = {"truth_count": len(truth[tid]), "gaps_count": len(gaps),
                      "pairs": pairs, "matched_count": len(pairs)}
    (OUT / "fixed_match_pairs.json").write_text(json.dumps(fixed,
        ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    manifest = [{"path": str(p.relative_to(ROOT)).replace("\\", "/"),
                 "bytes": p.stat().st_size, "sha256": sha(p)} for p in paths_to_freeze()]
    (OUT / "input_manifest.json").write_text(json.dumps({"files": manifest},
        indent=2), encoding="utf-8")
    protocol = {"status": "diagnostic_after_stage6_test_seen", "conditions": CONDITIONS,
        "primary_condition": "comp", "n_tracks": 180, "seeds": SEEDS,
        "fixed_matching": "original GAPS pitch+onset <=50ms; never rematch",
        "sort": "onset,original_index", "chord_group_seconds": .03,
        "fold_checkpoint": "Stage 5.5 song outer-test fold",
        "alpha_tau_dp_weights": "Stage 5.5 fold-local validation frozen",
        "truth_assisted": ["O_full", "O_detected", "G_no_extra",
                           "G_restore_features", "G_restore_duration",
                           "G_restore_beat_phase", "G_restore_onset"],
        "deployable": ["G_base"], "no_test_tuning": True}
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"prepared {len(tracks)} comp tracks, {sum(x['matched_count'] for x in fixed.values())} fixed pairs")


def predict(events, model, device, dp_weights, alpha, tau):
    logp = neural_log_prob_track(model, events, device)
    trans = logp.argmax(axis=-1).astype(int).tolist()
    playable = defaultdict(list)
    for i, e in enumerate(events):
        if is_playable(e["pitch"]):
            playable[e["chord_group"]].append(i)
    dp_idx = []
    for idxs in playable.values():
        first = idxs[:6]
        if enumerate_states([events[i]["pitch"] for i in first]):
            dp_idx.extend(first)
    dp_idx.sort()
    soft = trans.copy()
    if dp_idx:
        sub = [events[i] for i in dp_idx]
        costs, legal, _ = min_marginal_costs(sub, dp_weights)
        prior = costs_to_log_p_dp(costs, tau)
        fused = soft_fuse(logp[dp_idx], prior, alpha, legal)
        for k, idx in enumerate(dp_idx):
            soft[idx] = int(fused[k].argmax())
    dp_set = set(dp_idx)
    for i, e in enumerate(events):
        if not is_playable(e["pitch"]):
            soft[i] = -1
    return {"event_keys": [e["_event_key"] for e in events],
            "transformer": trans, "soft_dp_prior": soft,
            "dp_event_count": len(dp_set)}


def run():
    fixed = json.loads((OUT / "fixed_match_pairs.json").read_text(encoding="utf-8"))
    truth = load_truth_by_track()
    fold_of = build_fold_of_track()
    weights, soft_params = load_fold_configs()
    original = {m: {s: json.loads((ROOT / "outputs/stage6/downstream_pred" /
        f"{m}_seed{s}.json").read_text(encoding="utf-8"))["predictions"]
        for s in SEEDS} for m in ("transformer", "soft_dp_prior")}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    by_fold = defaultdict(list)
    for tid in fixed:
        by_fold[fold_of[tid]].append(tid)
    for fold in sorted(by_fold):
        for seed in SEEDS:
            targets = {name: OUT / "condition_predictions" /
                       f"{name}_fold{fold}_seed{seed}.json" for name in CONDITIONS}
            if all(p.is_file() for p in targets.values()):
                print("cached", fold, seed, flush=True)
                continue
            ckpt = ROOT / "checkpoints/stage5_5" / f"song_transformer_fold{fold}_seed{seed}.pt"
            model = TransformerClassifier().to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device,
                                             weights_only=False)["model_state"])
            model.eval()
            collected = {name: {} for name in CONDITIONS}
            for tid in by_fold[fold]:
                gaps = load_gaps_events(tid)
                ds = convert_gaps_to_downstream(gaps)
                conditions = build_conditions(truth[tid], ds, fixed[tid]["pairs"])
                for name, events in conditions.items():
                    pred = predict(events, model, device, weights[fold],
                                   soft_params[fold]["alpha"], soft_params[fold]["tau"])
                    if name == "G_base":
                        assert pred["event_keys"] == [f"g:{i}" for i in range(len(ds))]
                        for method in ("transformer", "soft_dp_prior"):
                            expected = [p["pred_string"] for p in original[method][seed][tid]]
                            assert pred[method] == expected, (tid, fold, seed, method)
                    collected[name][tid] = pred
            for name, path in targets.items():
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps({"condition": name, "fold": fold,
                    "seed": seed, "predictions": collected[name]},
                    separators=(",", ":")), encoding="utf-8")
                temp.replace(path)
            print("completed", fold, seed, len(by_fold[fold]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "run"))
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    else:
        run()

