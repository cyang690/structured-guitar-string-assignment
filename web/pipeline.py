"""Reusable Stage 7 inference primitives.

S7-A exposes evaluation replay only. Fresh audio GAPS inference and the full-data
deployment registry are added in later Stage 7 steps.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from models.mlp import MLPModel  # noqa: E402
from models.transformer import TransformerClassifier  # noqa: E402
from s6e_downstream_eval import (  # noqa: E402
    build_fold_of_track,
    convert_gaps_to_downstream,
    load_fold_configs,
    load_gaps_events,
    run_methods_for_track,
)

CHECKPOINT_DIR = ROOT / "checkpoints/stage5_5"


def evaluation_replay(track_id: str, seed: int = 0,
                      device: str | None = None) -> dict:
    """Run a frozen outer-fold model for a known GuitarSet evaluation track."""
    if seed not in (0, 1, 2):
        raise ValueError("seed must be 0, 1, or 2")
    fold_of = build_fold_of_track()
    if track_id not in fold_of:
        raise ValueError(f"unknown evaluation track: {track_id}")
    fold = fold_of[track_id]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dp_weights, soft_params = load_fold_configs()

    mlp_doc = torch.load(CHECKPOINT_DIR / f"song_mlp_fold{fold}_seed{seed}.pt",
                         map_location=device, weights_only=False)
    trans_doc = torch.load(
        CHECKPOINT_DIR / f"song_transformer_fold{fold}_seed{seed}.pt",
        map_location=device, weights_only=False)
    mlp = MLPModel().to(device)
    mlp.load_state_dict(mlp_doc["model_state"])
    mlp.eval()
    trans = TransformerClassifier().to(device)
    trans.load_state_dict(trans_doc["model_state"])
    trans.eval()

    gaps = load_gaps_events(track_id)
    events = convert_gaps_to_downstream(gaps)
    with torch.inference_mode():
        predictions = run_methods_for_track(
            events, mlp, trans, device, dp_weights[fold],
            soft_params[fold]["alpha"], soft_params[fold]["tau"])
    return {
        "mode": "evaluation_replay",
        "track_id": track_id,
        "fold": fold,
        "seed": seed,
        "device": device,
        "alpha": soft_params[fold]["alpha"],
        "tau": soft_params[fold]["tau"],
        "dp_weights": dp_weights[fold],
        "event_count": len(events),
        "events": events,
        "predictions": {k: predictions[k]
                        for k in ("transformer", "soft_dp_prior", "hard")},
    }


def canonical_prediction(result: dict) -> str:
    """Stable representation used by repeatability and cache checks."""
    keep = {"track_id": result["track_id"], "fold": result["fold"],
            "seed": result["seed"], "events": result["events"],
            "predictions": result["predictions"]}
    return json.dumps(keep, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)
