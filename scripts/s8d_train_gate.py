"""Train S8-D gates from inner song-group OOF predictions only.

Outputs one candidate card per outer fold/backbone seed/lambda cap/method.
No outer validation or test labels enter the gradient updates.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from baselines.data_io import load_tracks
from evaluation.stage55_stats import lead_sheet_id
from models.adaptive_prior import (AdaptivePrior, FEATURE_NAMES, STRUCTURE_COLUMNS,
                                   centered_costs, fused_scores, gate_features)

OOF = ROOT / "outputs/stage8/experiments/adaptive_fusion/oof"
OUT = ROOT / "outputs/stage8/experiments/adaptive_fusion/gates"
CKPT = ROOT / "checkpoints/stage8/adaptive_gates"
CAPS = (.5, 1.0, 2.0)
METHODS = ("adaptive_full", "adaptive_structure", "global_lambda")


def load_oof(fold, seed, tracks):
    blocks = []
    source_graph = []
    for inner in range(3):
        manifest = json.loads((OOF / f"fold{fold}_seed{seed}_inner{inner}.json").read_text(encoding="utf-8"))
        data = np.load(OOF / f"fold{fold}_seed{seed}_inner{inner}.npz", allow_pickle=True)
        tids = data["track_ids"]
        source_graph.append(manifest)
        for tid in sorted(set(tids.tolist())):
            idx = np.flatnonzero(tids == tid)
            idx = idx[np.argsort(data["event_idx"][idx])]
            events = tracks[tid]
            if len(idx) != len(events):
                raise RuntimeError(f"OOF event alignment mismatch: {tid}")
            neural, costs, legal, labels = (data[key][idx] for key in
                                            ("neural", "costs", "legal", "labels"))
            if not np.array_equal(labels, [event["string"] for event in events]):
                raise RuntimeError(f"OOF labels misaligned: {tid}")
            blocks.append((tid, gate_features(events, neural, costs, legal), neural,
                           centered_costs(costs, legal), legal, labels))
    all_tids = [tid for tid, *_ in blocks]
    expected_groups = {group for row in source_graph for group in row["held_groups"]}
    if len(all_tids) != len(set(all_tids)) or {lead_sheet_id(t) for t in all_tids} != expected_groups:
        raise RuntimeError("OOF held-out population not disjoint/complete")
    return blocks, source_graph


def train_candidate(fold, seed, cap, method, blocks, graph, args, device):
    columns = list(range(len(FEATURE_NAMES))) if method == "adaptive_full" else list(STRUCTURE_COLUMNS)
    if method == "adaptive_structure":
        columns = [0, 1]
    features = np.concatenate([block[1][:, columns] for block in blocks])
    mean, std = features.mean(0), features.std(0)
    std = np.maximum(std, 1e-6)
    z = torch.tensor((features - mean) / std, dtype=torch.float32, device=device)
    neural = torch.tensor(np.concatenate([block[2] for block in blocks]), dtype=torch.float32, device=device)
    costs = torch.tensor(np.concatenate([block[3] for block in blocks]), dtype=torch.float32, device=device)
    legal = torch.tensor(np.concatenate([block[4] for block in blocks]), dtype=torch.bool, device=device)
    labels = torch.tensor(np.concatenate([block[5] for block in blocks]), dtype=torch.long, device=device)
    groups = np.concatenate([[lead_sheet_id(block[0])] * len(block[5]) for block in blocks])
    internal_val_groups = set(sorted(set(groups))[:3])
    internal_val = torch.tensor(np.isin(groups, list(internal_val_groups)), dtype=torch.bool, device=device)
    supported = legal.gather(1, labels[:, None]).squeeze(1)
    train_mask = ~internal_val & supported
    val_mask = internal_val & supported
    if not train_mask.any() or not val_mask.any():
        raise RuntimeError("No supported OOF labels for gate train/validation")
    torch.manual_seed(seed)
    if method == "global_lambda":
        logit = torch.nn.Parameter(torch.tensor(-1.0, device=device))
        parameters = [logit]
        model = None
    else:
        model = AdaptivePrior(in_features=len(columns), lambda_max=cap).to(device)
        parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)
    best, best_state, best_epoch, stale = float("inf"), None, 0, 0
    curve = []
    for epoch in range(1, args.epochs + 1):
        if model is not None:
            model.train()
            strength = model(z)
        else:
            strength = cap * torch.sigmoid(logit).expand(len(z))
        logits = fused_scores(neural, costs, legal, strength)
        loss = F.cross_entropy(logits[train_mask], labels[train_mask])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if model is not None:
            model.eval()
        with torch.no_grad():
            current = model(z) if model is not None else cap * torch.sigmoid(logit).expand(len(z))
            scores = fused_scores(neural, costs, legal, current)
            val_loss = float(F.cross_entropy(scores[val_mask], labels[val_mask]).item())
        curve.append({"epoch": epoch, "train_ce": float(loss.item()), "internal_val_ce": val_loss})
        if val_loss < best - 1e-6:
            best, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if model is not None else float(logit.item())
        else:
            stale += 1
        if stale >= args.patience:
            break
    if model is not None:
        model.load_state_dict(best_state)
    name = f"fold{fold}_seed{seed}_{method}_cap{cap:g}"
    checkpoint = CKPT / f"{name}.pt"
    torch.save({"method": method, "lambda_max": cap, "columns": columns,
                "feature_names": [FEATURE_NAMES[i] for i in columns],
                "mean": mean.tolist(), "std": std.tolist(),
                "state": model.state_dict() if model is not None else None,
                "global_logit": best_state if model is None else None,
                "outer_fold": fold, "backbone_seed": seed,
                "test_or_outer_val_labels_used_for_training": False}, checkpoint)
    card = {"stage": "S8-D", "fold": fold, "seed": seed, "method": method,
            "lambda_max": cap, "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
            "feature_names": [FEATURE_NAMES[i] for i in columns],
            "normalization_source": "outer training-zone OOF only",
            "oof_inner_parts": [row["inner"] for row in graph],
            "oof_held_tracks": len(blocks), "oof_events": len(labels),
            "unsupported_target_events_excluded_from_gate_ce": int((~supported).sum().item()),
            "internal_gate_val_groups": sorted(internal_val_groups),
            "best_epoch": best_epoch, "internal_val_ce": best,
            "curve": curve}
    (OUT / f"{name}.json").write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"completed {name} oof={len(labels)} best_epoch={best_epoch} val_ce={best:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fold", type=int, choices=range(5), default=0)
    ap.add_argument("--seed", type=int, choices=range(3), default=0)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    tracks = load_tracks()
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    jobs = [(fold, seed) for fold in range(5) for seed in range(3)] if args.all else [(args.fold, args.seed)]
    for fold, seed in jobs:
        blocks, graph = load_oof(fold, seed, tracks)
        for cap in CAPS:
            for method in METHODS:
                name = f"fold{fold}_seed{seed}_{method}_cap{cap:g}"
                if (OUT / f"{name}.json").exists() and (CKPT / f"{name}.pt").exists():
                    print(f"verified existing {name}", flush=True)
                    continue
                train_candidate(fold, seed, cap, method, blocks, graph, args, device)


if __name__ == "__main__":
    main()
