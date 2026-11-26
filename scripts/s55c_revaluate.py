"""Re-evaluate the frozen player-split experiment under Stage 5.5 v2.

This script performs inference only.  It never trains or overwrites Stage 3--5
artifacts.  Neural per-track metrics are averaged across seeds 0/1/2.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines.data_io import load_player_split, load_tracks  # noqa: E402
from evaluation.evaluate_mlp import load_model as load_mlp, predict_track as predict_mlp  # noqa: E402
from evaluation.evaluate_transdp import (  # noqa: E402
    load_dp_prior_logp, load_dp_weights, load_model as load_trans,
    load_s55_decision, neural_log_prob_track, predict_hard, predict_soft,
    track_prior_rows,
)
from evaluation.metrics import confusion_strings, macro_f1_pooled_six_class  # noqa: E402
from evaluation.per_track import OPEN_PITCH  # noqa: E402
from evaluation.stage55_stats import (  # noqa: E402
    V2_METRICS, bootstrap_track_summary, lead_sheet_id, mean_metric_dicts,
    mode_id, paired_cluster_bootstrap, player_id, track_metrics_v2,
)

METHODS = ["lowest_fret", "dp", "mlp", "transformer", "transdp_hard", "transdp_soft"]
SEEDS = (0, 1, 2)
FOLDS = range(6)
OUT = ROOT / "outputs" / "stage5_5"


def load_pred(path: Path) -> dict[str, list[dict]]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return {tid: row["predictions"] for tid, row in data.items()}


def argmax_predictions(logp: np.ndarray, events: list[dict]) -> list[dict]:
    strings = logp.argmax(axis=-1)
    return [{
        "event_idx": i, "chord_group": e["chord_group"], "pitch": e["pitch"],
        "true_string": e["string"], "pred_string": int(s),
        "pred_fret": int(e["pitch"] - OPEN_PITCH[int(s)]),
    } for i, (e, s) in enumerate(zip(events, strings))]


def add_confusion(target: np.ndarray, preds: list[dict]) -> None:
    target += confusion_strings([p["true_string"] for p in preds],
                                [p["pred_string"] for p in preds])


def assert_matches_frozen(name: str, generated: dict, frozen: dict) -> dict:
    mismatch = 0
    n = 0
    for tid in sorted(frozen):
        gp, fp = generated[tid], frozen[tid]
        if len(gp) != len(fp):
            raise AssertionError(f"{name} {tid}: event count mismatch")
        for g, f in zip(gp, fp):
            n += 1
            mismatch += int(g["pred_string"] != f["pred_string"])
    if mismatch:
        raise AssertionError(f"{name}: {mismatch}/{n} predictions differ from frozen seed0")
    return {"n_events": n, "n_mismatches": mismatch, "pass": True}


def aggregate_method(per_track: dict, pooled_by_seed: list[np.ndarray]) -> dict:
    result = bootstrap_track_summary(per_track)
    pooled = [macro_f1_pooled_six_class(C) for C in pooled_by_seed]
    result["pooled_six_class_macro_f1"] = {
        "mean_across_seeds": float(np.mean(pooled)),
        "std_across_seeds": float(np.std(pooled)),
        "per_seed": pooled,
        "definition": "pool events over all 360 tracks within seed, then fixed-six-class macro-F1",
    }
    return result


def main(device: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tracks = load_tracks()
    if len(tracks) != 360:
        raise AssertionError(f"expected 360 tracks, got {len(tracks)}")
    if len({lead_sheet_id(t) for t in tracks}) != 30:
        raise AssertionError("expected 30 lead-sheet clusters")

    frozen = {
        "lowest_fret": load_pred(ROOT / "outputs/stage3/lowest_fret_pred.json"),
        "dp": load_pred(ROOT / "outputs/stage3/min_motion_pred.json"),
        "mlp": load_pred(ROOT / "outputs/stage4/mlp_pred.json"),
        "transformer": load_pred(ROOT / "outputs/stage5/trans_pred.json"),
        "transdp_hard": load_pred(ROOT / "outputs/stage5/transdp_pred.json"),
    }
    per_seed: dict[str, dict[str, list[dict]]] = {
        m: defaultdict(list) for m in METHODS
    }
    confusions = {m: [np.zeros((6, 6), dtype=np.int64) for _ in SEEDS] for m in METHODS}
    generated_seed0 = {m: {} for m in ("mlp", "transformer", "transdp_hard")}

    # Deterministic rules have a single prediction, copied conceptually to all seeds.
    for method in ("lowest_fret", "dp"):
        for tid, preds in frozen[method].items():
            metric = track_metrics_v2(preds)
            per_seed[method][tid] = [metric]
            for C in confusions[method]:
                add_confusion(C, preds)

    decision = load_s55_decision()
    weights = load_dp_weights()
    alpha, tau = decision["soft_best"]["alpha"], decision["soft_best"]["tau"]
    tid_arr, eidx_arr, logp_dp_all, legal_all = load_dp_prior_logp(tau)

    for fold in FOLDS:
        tids = sorted(load_player_split(fold)["test"])
        if len(tids) != 60:
            raise AssertionError(f"fold {fold}: expected 60 test tracks")
        for seed in SEEDS:
            print(f"fold={fold} seed={seed}: loading frozen MLP and Transformer", flush=True)
            mlp, _ = load_mlp(fold, seed, device)
            trans = load_trans(fold, seed, device)
            for tid in tids:
                events = tracks[tid]
                pm = predict_mlp(mlp, events, device)
                neural = neural_log_prob_track(trans, events, device)
                pt = argmax_predictions(neural, events)
                prior, legal = track_prior_rows(tid_arr, eidx_arr, logp_dp_all,
                                                legal_all, tid, len(events))
                ph = predict_hard(neural, events, weights)
                ps = predict_soft(neural, prior, legal, alpha, events)
                for method, preds in (("mlp", pm), ("transformer", pt),
                                      ("transdp_hard", ph), ("transdp_soft", ps)):
                    per_seed[method][tid].append(track_metrics_v2(preds))
                    add_confusion(confusions[method][seed], preds)
                if seed == 0:
                    generated_seed0["mlp"][tid] = pm
                    generated_seed0["transformer"][tid] = pt
                    generated_seed0["transdp_hard"][tid] = ph
            del mlp, trans
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

    alignment = {
        method: assert_matches_frozen(method, generated_seed0[method], frozen[method])
        for method in generated_seed0
    }
    averaged = {m: {tid: mean_metric_dicts(rows) for tid, rows in by_tid.items()}
                for m, by_tid in per_seed.items()}
    if any(set(rows) != set(tracks) for rows in averaged.values()):
        raise AssertionError("method track coverage mismatch")

    metrics = {
        "stage": "S5.5-C",
        "data_scope": "Oracle MIDI, player-held-out test union, 360 tracks / 30 lead sheets / 6 players",
        "protocol": {
            "neural_track_value": "mean of independently evaluated seeds 0, 1, 2",
            "rule_track_value": "deterministic single evaluation",
            "track_weighting": "equal",
            "ordinary_ci": "10000-track bootstrap, seed 0",
            "paired_ci": "10000 paired lead-sheet-cluster bootstrap, seed 0",
            "soft_fusion": {"alpha": alpha, "tau": tau},
        },
        "frozen_seed0_alignment": alignment,
        "methods": {m: aggregate_method(averaged[m], confusions[m]) for m in METHODS},
    }
    with (OUT / "oracle_metrics_v2.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with (OUT / "oracle_per_track_v2.json").open("w", encoding="utf-8") as f:
        json.dump({"protocol": metrics["protocol"], "methods": averaged}, f,
                  ensure_ascii=False, indent=2)

    with (OUT / "oracle_main_table_v2.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["method"] + V2_METRICS + ["pooled_six_class_macro_f1"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for method in METHODS:
            row = {"method": method, **{m: metrics["methods"][method][m]["mean"] for m in V2_METRICS}}
            row["pooled_six_class_macro_f1"] = metrics["methods"][method]["pooled_six_class_macro_f1"]["mean_across_seeds"]
            w.writerow(row)

    comparisons = {
        "transformer_minus_mlp": ("transformer", "mlp"),
        "hard_minus_transformer": ("transdp_hard", "transformer"),
        "hard_minus_dp": ("transdp_hard", "dp"),
        "soft_minus_transformer": ("transdp_soft", "transformer"),
    }
    pairwise = {}
    all_tids = set(tracks)
    five_tids = {t for t in tracks if player_id(t) != "01"}
    for label, (a, b) in comparisons.items():
        pairwise[label] = {
            "A": a, "B": b,
            "metrics": {m: paired_cluster_bootstrap(averaged[a], averaged[b], m, all_tids)
                        for m in V2_METRICS},
        }
    # Explicitly compare the supported-class and legacy F1 conclusions.
    stability = {}
    for label, row in pairwise.items():
        v2 = row["metrics"]["supported_class_track_macro_f1"]["benefit_cluster_mean_diff"]
        old = row["metrics"]["legacy_track_macro_f1"]["benefit_cluster_mean_diff"]
        stability[label] = {
            "legacy_benefit_diff": old, "v2_benefit_diff": v2,
            "status": "preserved" if np.sign(old) == np.sign(v2) else "reversed",
        }
    pair_out = {"cluster_unit": "lead_sheet_id", "n_clusters": 30,
                "comparisons": pairwise, "conclusion_stability": stability}
    with (OUT / "clustered_pairwise_v2.json").open("w", encoding="utf-8") as f:
        json.dump(pair_out, f, ensure_ascii=False, indent=2)

    five = {"excluded_player": "01", "n_tracks": len(five_tids),
            "n_lead_sheet_clusters": len({lead_sheet_id(t) for t in five_tids}),
            "methods": {}, "comparisons": {}}
    for method in METHODS:
        sub = {t: averaged[method][t] for t in five_tids}
        five["methods"][method] = bootstrap_track_summary(sub)
    for label, (a, b) in comparisons.items():
        five["comparisons"][label] = {
            m: paired_cluster_bootstrap(averaged[a], averaged[b], m, five_tids)
            for m in V2_METRICS
        }
    with (OUT / "five_player_confirmatory.json").open("w", encoding="utf-8") as f:
        json.dump(five, f, ensure_ascii=False, indent=2)

    with (OUT / "per_player_effects_v2.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["player", "method", "mode", "metric", "mean", "n_defined"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for player in sorted({player_id(t) for t in tracks}):
            for method in METHODS:
                for mode in ("all", "solo", "comp"):
                    tids = [t for t in tracks if player_id(t) == player and
                            (mode == "all" or mode_id(t) == mode)]
                    for metric in V2_METRICS:
                        vals = [averaged[method][t][metric] for t in tids
                                if averaged[method][t][metric] is not None]
                        w.writerow({"player": player, "method": method, "mode": mode,
                                    "metric": metric,
                                    "mean": float(np.mean(vals)) if vals else None,
                                    "n_defined": len(vals)})
    print("S5.5-C outputs written; all frozen seed0 predictions match.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(parser.parse_args().device)
