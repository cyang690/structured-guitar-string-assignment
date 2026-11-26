"""Frozen model registry and 5-fold seed-0 deployment ensemble."""
from __future__ import annotations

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

from baselines.chord_dp import enumerate_states  # noqa: E402
from baselines.dp_marginal import costs_to_log_p_dp, min_marginal_costs  # noqa: E402
from baselines.legal_strings import is_playable  # noqa: E402
from baselines.neural_dp import neural_viterbi  # noqa: E402
from evaluation.evaluate_transdp import neural_log_prob_track  # noqa: E402
from evaluation.per_track import OPEN_PITCH  # noqa: E402
from models.prior_fusion import soft_fuse  # noqa: E402
from models.transformer import TransformerClassifier  # noqa: E402
from s6e_downstream_eval import STRUCTURE_ONLY_WEIGHTS, load_fold_configs  # noqa: E402
from web.easy_play import predict_easy_play  # noqa: E402

CKPT_DIR = ROOT / "checkpoints/stage5_5"
FOLDS = tuple(range(5))
SEED = 0


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def registry_document() -> dict:
    dp_weights, soft_params = load_fold_configs()
    members = []
    for fold in FOLDS:
        path = CKPT_DIR / f"song_transformer_fold{fold}_seed{SEED}.pt"
        members.append({
            "fold": fold, "seed": SEED, "weight": 0.2,
            "checkpoint": path.relative_to(ROOT).as_posix(),
            "sha256": file_sha256(path),
            "dp_weights": dp_weights[fold],
            "alpha": soft_params[fold]["alpha"],
            "tau": soft_params[fold]["tau"],
        })
    return {
        "name": "song-fold-seed0-deployment-ensemble",
        "role": "deployment only; no held-out score claimed",
        "aggregation": {
            "transformer": "arithmetic mean of five neural probability arrays",
            "soft": "per-fold frozen soft fusion, then arithmetic probability mean",
            "hard": "one structure-only decode from mean neural log-probability",
        },
        "members": members,
    }


class DeploymentEnsemble:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.registry = registry_document()
        self.models: dict[int, TransformerClassifier] = {}
        for member in self.registry["members"]:
            doc = torch.load(ROOT / member["checkpoint"], map_location=self.device,
                             weights_only=False)
            model = TransformerClassifier().to(self.device)
            model.load_state_dict(doc["model_state"])
            model.eval()
            self.models[member["fold"]] = model

    @staticmethod
    def _dp_partition(events: list[dict]) -> tuple[list[int], list[int], list[int]]:
        groups: dict[int, list[int]] = defaultdict(list)
        unplayable = []
        for i, event in enumerate(events):
            if is_playable(event["pitch"]):
                groups[event["chord_group"]].append(i)
            else:
                unplayable.append(i)
        dp_idx, fallback_idx = [], []
        for idxs in groups.values():
            first = idxs[:6]
            if enumerate_states([events[i]["pitch"] for i in first]):
                dp_idx.extend(first)
            else:
                fallback_idx.extend(first)
            fallback_idx.extend(idxs[6:])
        return sorted(dp_idx), sorted(fallback_idx), sorted(unplayable)

    @staticmethod
    def _normalise_log_scores(scores: np.ndarray) -> np.ndarray:
        maximum = np.max(scores, axis=1, keepdims=True)
        exp = np.where(np.isfinite(scores), np.exp(scores - maximum), 0.0)
        denom = exp.sum(axis=1, keepdims=True)
        return np.divide(exp, denom, out=np.zeros_like(exp), where=denom > 0)

    @staticmethod
    def _prediction(events: list[dict], strings: np.ndarray,
                    invalid: set[int] | None = None) -> list[dict]:
        invalid = invalid or set()
        rows = []
        for i, (event, string) in enumerate(zip(events, strings)):
            s = -1 if i in invalid else int(string)
            rows.append({"event_idx": i, "chord_group": event["chord_group"],
                         "pitch": event["pitch"], "true_string": event.get("string", -1),
                         "pred_string": s,
                         "pred_fret": int(event["pitch"] - OPEN_PITCH[s]) if s >= 0 else -1})
        return rows

    @torch.inference_mode()
    def predict(self, events: list[dict]) -> dict:
        if not events:
            return {"transformer": [], "soft_dp_prior": [], "hard": [], "easy_play": [],
                    "metadata": {"members": 5, "fallback_count": 0,
                                 "unplayable_count": 0},
                    "probabilities": {"transformer": [], "soft_dp_prior": [],
                                      "dp_prior": [], "dp_applied": []}}
        dp_idx, fallback_idx, unplayable_idx = self._dp_partition(events)
        neural_probs, soft_probs, prior_probs = [], [], []
        for member in self.registry["members"]:
            fold = member["fold"]
            logp = neural_log_prob_track(self.models[fold], events, self.device)
            probs = np.exp(logp)
            neural_probs.append(probs)
            fold_soft = probs.copy()
            fold_prior = np.zeros_like(probs)
            if dp_idx:
                sub = [events[i] for i in dp_idx]
                costs, legal, _ = min_marginal_costs(sub, member["dp_weights"])
                prior = costs_to_log_p_dp(costs, member["tau"])
                fold_prior[dp_idx] = self._normalise_log_scores(prior)
                fused = soft_fuse(logp[dp_idx], prior, member["alpha"], legal)
                fold_soft[dp_idx] = self._normalise_log_scores(fused)
            soft_probs.append(fold_soft)
            prior_probs.append(fold_prior)
        mean_neural = np.mean(neural_probs, axis=0)
        mean_soft = np.mean(soft_probs, axis=0)
        mean_prior = np.mean(prior_probs, axis=0)
        transformer_strings = mean_neural.argmax(axis=1)
        soft_strings = mean_soft.argmax(axis=1)
        invalid = set(unplayable_idx)

        hard_strings = transformer_strings.copy()
        if dp_idx:
            sub = [events[i] for i in dp_idx]
            mean_logp = np.log(np.maximum(mean_neural[dp_idx], 1e-10))
            hard_sub = neural_viterbi(sub, mean_logp, STRUCTURE_ONLY_WEIGHTS)
            for local, original in enumerate(dp_idx):
                hard_strings[original] = hard_sub[local]["pred_string"]
        transformer_prediction = self._prediction(events, transformer_strings)
        soft_prediction = self._prediction(events, soft_strings, invalid)
        hard_prediction = self._prediction(events, hard_strings, invalid)
        easy_prediction, easy_metadata = predict_easy_play(events, soft_prediction)
        return {
            "transformer": transformer_prediction,
            "soft_dp_prior": soft_prediction,
            "hard": hard_prediction,
            "easy_play": easy_prediction,
            "metadata": {
                "registry": self.registry["name"], "members": len(self.models),
                "member_weights": [0.2] * 5, "seed": SEED,
                "dp_event_count": len(dp_idx), "fallback_count": len(fallback_idx),
                "unplayable_count": len(unplayable_idx),
                "easy_play": easy_metadata,
            },
            "probabilities": {
                "transformer": mean_neural.tolist(),
                "soft_dp_prior": mean_soft.tolist(),
                "dp_prior": mean_prior.tolist(),
                "dp_applied": [i in set(dp_idx) for i in range(len(events))],
            },
        }
