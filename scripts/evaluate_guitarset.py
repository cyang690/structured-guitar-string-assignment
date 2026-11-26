"""Run held-out lead-sheet evaluation from annotations and trained checkpoints."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines import chord_dp, lowest_fret
from baselines.data_io import load_tracks
from baselines.dp_marginal import costs_to_log_p_dp, min_marginal_costs
from baselines.neural_dp import neural_viterbi
from evaluation.decoders import STRUCTURE_ONLY_WEIGHTS, load_fold_configs, prediction_rows
from evaluation.statistics import track_metrics_v2
from evaluation.mlp_inference import predict_track as predict_mlp
from models.mlp import MLPModel
from models.prior_fusion import compute_neural_log_prob, soft_fuse
from models.transformer import TransformerClassifier

TERMS = {"no_span": ("w_span",), "no_high": ("w_high",), "no_open": ("w_open",),
         "no_motion": ("w_move", "w_jump", "w_string")}


def permute_costs(costs, support, rng):
    shuffled = costs.copy()
    for i, mask in enumerate(support):
        valid = np.flatnonzero(mask)
        shuffled[i, valid] = costs[i, rng.permutation(valid)]
    return shuffled


def prepare_costs(events, weights, fusion, interventions, generators):
    costs, support, _ = min_marginal_costs(events, weights)
    alpha, tau = fusion["alpha"], fusion["tau"]
    primary = costs_to_log_p_dp(costs, tau)
    variants = {"fixed_soft": (primary, alpha)}
    if interventions:
        variants.update({"cost_half": (primary, alpha / 2), "cost_double": (primary, alpha * 2)})
        for repeat, rng in enumerate(generators[:3]):
            permuted = permute_costs(costs, support, rng)
            variants[f"random_cost_{repeat}"] = (costs_to_log_p_dp(permuted, tau), alpha)
        shuffled = permute_costs(costs, support, generators[3])
        for level in (25, 50, 75):
            ratio = level / 100
            mixed = (1 - ratio) * costs + ratio * shuffled
            variants[f"noise_{level}"] = (costs_to_log_p_dp(mixed, tau), alpha)
        for method, terms in TERMS.items():
            ablated, new_support, _ = min_marginal_costs(events, {**weights, **dict.fromkeys(terms, 0.0)})
            if not np.array_equal(new_support, support):
                raise ValueError(f"Candidate support changed for {method}")
            variants[method] = (costs_to_log_p_dp(ablated, tau), alpha)
    return support, variants


def load_model(model, checkpoint, device):
    state = torch.load(checkpoint, map_location=device, weights_only=True)["model_state"]
    model.load_state_dict(state)
    return model.to(device).eval()


def checkpoint_path(model, fold, seed, percent, subset):
    stem = f"song_{model}_fold{fold}_seed{seed}"
    if percent != 100:
        stem += f"_p{percent}_subset{subset}"
    return ROOT / "checkpoints/guitarset" / f"{stem}.pt"


def evaluate_fold(fold, tracks, args):
    index = fold["fold"]
    weights_by_fold, fusions = load_fold_configs()
    weights = weights_by_fold[index]
    tids = sorted(fold["test_tracks"])
    generators = [np.random.default_rng(8100 + 100 * index + i) for i in range(3)]
    generators.append(np.random.default_rng(9100 + index))
    costs = {tid: prepare_costs(tracks[tid], weights, fusions[index], args.interventions, generators)
             for tid in tids}
    benchmark = args.percent == 100
    rules = {
        tid: {"lowest_fret": lowest_fret.predict_track(tracks[tid]),
              "cost_dp": chord_dp.predict_track(tracks[tid], weights)}
        for tid in tids
    } if benchmark else {}
    for seed in args.seed:
        transformer = load_model(TransformerClassifier(), checkpoint_path(
            "transformer", index, seed, args.percent, args.subset), args.device)
        mlp = load_model(MLPModel(), checkpoint_path("mlp", index, seed, 100, 0), args.device) if benchmark else None
        with torch.inference_mode():
            for tid in tids:
                events = tracks[tid]
                logp = compute_neural_log_prob(transformer, events, args.device)
                support, variants = costs[tid]
                predicted = {
                    "transformer": prediction_rows(events, logp.argmax(axis=1)),
                    "mask_only": prediction_rows(events, np.where(support, logp, -np.inf).argmax(axis=1)),
                    **{name: prediction_rows(events, soft_fuse(logp, prior, alpha, support).argmax(axis=1))
                       for name, (prior, alpha) in variants.items()},
                }
                if mlp is not None:
                    predicted.update(rules[tid])
                    predicted["event_mlp"] = predict_mlp(mlp, events, args.device)
                    predicted["hard_structure"] = neural_viterbi(events, logp, STRUCTURE_ONLY_WEIGHTS)
                yield {"fold": index, "seed": seed, "track": tid,
                       "metrics": {name: track_metrics_v2(rows) for name, rows in predicted.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, nargs="+", choices=range(5), default=list(range(5)))
    parser.add_argument("--seed", type=int, nargs="+", choices=range(3), default=list(range(3)))
    parser.add_argument("--percent", type=int, choices=(10, 25, 50, 100), default=100)
    parser.add_argument("--subset", type=int, choices=range(3), default=0)
    parser.add_argument("--interventions", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/guitarset.json")
    args = parser.parse_args()
    if len(set(args.fold)) != len(args.fold) or len(set(args.seed)) != len(args.seed):
        parser.error("folds and seeds must be unique")
    tracks = load_tracks()
    split = json.loads((ROOT / "configs/guitarset_splits.json").read_text())["folds"]
    rows = []
    for fold in split:
        if fold["fold"] in args.fold:
            rows.extend(evaluate_fold(fold, tracks, args))
            print(f"Completed fold {fold['fold']}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
