"""Estimate GAPS input errors from each song fold's training tracks only."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from baselines.data_io import load_tracks
from evaluation.note_matching import match_notes

OUT = ROOT / "outputs/stage8/experiments/noise_robustness"


def main():
    tracks = load_tracks()
    split = json.loads((ROOT / "data/processed/splits_song_v2.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    for fold in split["folds"]:
        matched = missed = extra = 0
        onset_errors = []
        duration_errors = []
        track_rows = []
        for tid in fold["train_tracks"]:
            mode = tid.rsplit("_", 1)[1]
            path = ROOT / "outputs/stage6/gaps_events" / mode / f"{tid}.json"
            if not path.exists():
                raise RuntimeError(f"Missing GAPS output: {path}")
            pred = json.loads(path.read_text(encoding="utf-8"))["events"]
            truth = tracks[tid]
            result = match_notes(truth, pred, track_id=tid, onset_tolerance=.05)
            matched += len(result.matched)
            missed += len(result.unmatched_truth)
            extra += len(result.unmatched_pred)
            onset_errors.extend(float(pred[p.pred_index]["onset_sec"] - truth[p.truth_index]["onset"])
                                for p in result.matched)
            duration_errors.extend(float(pred[p.pred_index]["offset_sec"] - pred[p.pred_index]["onset_sec"]
                                         - truth[p.truth_index]["duration"])
                                   for p in result.matched)
            track_rows.append({"track_id": tid, "truth": len(truth), "gaps": len(pred),
                               "matched": len(result.matched), "missed": len(result.unmatched_truth),
                               "extra": len(result.unmatched_pred)})
        q = lambda values: [float(x) for x in np.quantile(values, [.05, .25, .5, .75, .95])]
        doc = {"stage": "S8-C3-CALIBRATION", "fold": fold["fold"],
               "scope": "GuitarSet song-fold training tracks only; GAPS inference is historical",
               "onset_matching_tolerance_sec": .05,
               "totals": {"matched": matched, "missed": missed, "extra": extra,
                          "truth": matched + missed, "gaps": matched + extra},
               "rates": {"miss_fraction_of_truth": missed / (matched + missed),
                         "extra_fraction_of_gaps": extra / (matched + extra)},
               "signed_onset_error_quantiles_sec": q(onset_errors),
               "signed_duration_error_quantiles_sec": q(duration_errors),
               "track_rows": track_rows}
        path = OUT / f"c3_train_noise_fold{fold['fold']}.json"
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"fold={fold['fold']} tracks={len(track_rows)} miss={doc['rates']['miss_fraction_of_truth']:.3f} extra={doc['rates']['extra_fraction_of_gaps']:.3f}", flush=True)


if __name__ == "__main__":
    main()
