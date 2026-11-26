import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from evaluation.stage55_stats import (
    lead_sheet_id,
    paired_cluster_bootstrap,
    track_metrics_v2,
)


def _row(acc):
    return {"string_accuracy": acc}


def test_lead_sheet_id_keeps_full_song_name():
    assert lead_sheet_id("05_BN1-129-Eb_comp") == "BN1-129-Eb"


def test_track_metrics_v2_uses_supported_classes():
    preds = [
        {"chord_group": 0, "pitch": 64, "true_string": 0,
         "pred_string": 0, "pred_fret": 0},
        {"chord_group": 1, "pitch": 65, "true_string": 0,
         "pred_string": 0, "pred_fret": 1},
    ]
    got = track_metrics_v2(preds)
    assert got["string_accuracy"] == 1.0
    assert got["supported_class_track_macro_f1"] == 1.0
    assert got["legacy_track_macro_f1"] == 1.0


def test_cluster_bootstrap_is_paired_deterministic_and_directional():
    tids = ["00_A_solo", "01_A_solo", "00_B_solo", "01_B_solo"]
    a = {tid: _row(x) for tid, x in zip(tids, [0.9, 0.7, 0.6, 0.4])}
    b = {tid: _row(x) for tid, x in zip(tids, [0.7, 0.6, 0.7, 0.2])}
    x = paired_cluster_bootstrap(a, b, "string_accuracy", n_boot=1000)
    y = paired_cluster_bootstrap(a, b, "string_accuracy", n_boot=1000)
    assert x == y
    assert x["n_tracks"] == 4
    assert x["n_lead_sheet_clusters"] == 2
    assert np.isclose(x["raw_track_mean_diff"], 0.1)
    assert x["a_wins_ties_b_wins"] == {"a_wins": 3, "ties": 0, "b_wins": 1}
