"""Tune the rule DP independently on each song fold's validation songs."""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from baselines.chord_dp import DEFAULT_WEIGHTS  # noqa: E402
from baselines.data_io import load_tracks  # noqa: E402
from run_weight_search import GRID, build_val_cache, eval_config  # noqa: E402

FIXED = {"jump_thresh": 5.0, "w_string": DEFAULT_WEIGHTS["w_string"]}


def main():
    split = json.loads((ROOT / "data/processed/splits_song_v2.json").read_text(encoding="utf-8"))
    tracks = load_tracks()
    keys = list(GRID)
    configs = [dict(zip(keys, values)) for values in itertools.product(*(GRID[k] for k in keys))]
    output = {
        "stage": "S5.5-E", "selection_data": "fold-local validation only",
        "test_labels_used": False, "grid": GRID, "fixed": FIXED, "folds": [],
    }
    for fold in split["folds"]:
        started = time.time()
        cache = build_val_cache(tracks, sorted(fold["val_tracks"]))
        scored = []
        best = (-1.0, -1.0, None)
        for cfg in configs:
            weights = dict(cfg, **FIXED)
            acc, f1, _ = eval_config(cache, weights)
            scored.append({"config": cfg, "val_string_accuracy": acc,
                           "val_legacy_macro_f1": f1})
            if (acc, f1) > best[:2]:
                best = (acc, f1, weights)
        scored.sort(key=lambda row: (row["val_string_accuracy"],
                                     row["val_legacy_macro_f1"]), reverse=True)
        row = {
            "fold": fold["fold"], "n_val_tracks": len(fold["val_tracks"]),
            "n_val_lead_sheets": len(fold["val_lead_sheets"]),
            "best_weights": best[2], "best_val_string_accuracy": best[0],
            "best_val_legacy_macro_f1": best[1], "top10": scored[:10],
            "elapsed_sec": time.time() - started,
        }
        output["folds"].append(row)
        print(f"fold {fold['fold']}: acc={best[0]:.4f} f1={best[1]:.4f} "
              f"weights={best[2]} ({row['elapsed_sec']:.1f}s)", flush=True)
    path = ROOT / "outputs/stage5_5/song_dp_weights_by_fold.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
