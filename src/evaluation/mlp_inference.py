"""Event-wise MLP inference and seed aggregation."""

import numpy as np
import torch

from evaluation.per_track import METRICS, OPEN_PITCH
from features.event_features import featurize_events
from models.mlp import MLPModel


def predict_track(model: MLPModel, events: list[dict], device: str) -> list[dict]:
    feats = featurize_events(events)
    pitch = torch.from_numpy(feats["pitch_index"]).to(device)
    cont = torch.from_numpy(feats["continuous"]).to(device)
    pred_s = model(pitch, cont).argmax(dim=-1).cpu().tolist()
    return [{
        "event_idx": i,
        "chord_group": e["chord_group"],
        "pitch": e["pitch"],
        "true_string": e["string"],
        "pred_string": s,
        "pred_fret": e["pitch"] - OPEN_PITCH[s],
    } for i, (e, s) in enumerate(zip(events, pred_s))]


def seed_mean(per_seed: list[dict]) -> dict:
    return {m: (float(np.mean(vals)) if (vals := [sd[m] for sd in per_seed
                                                   if sd[m] is not None]) else None)
            for m in METRICS}
