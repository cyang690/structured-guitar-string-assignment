"""Prepare frozen, traceable Stage 7 GuitarSet demonstration cases."""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from s6e_downstream_eval import build_fold_of_track, convert_gaps_to_downstream, load_gaps_events, load_truth_by_track  # noqa: E402
from web.export import export_tab_png  # noqa: E402

ASSET_DIR = ROOT / "web/assets/demo_audio"
OUT = ROOT / "outputs/stage7/demo_cases"
METHODS = ("transformer", "soft_dp_prior", "hard")

CASES = (
    {"slug": "solo_success", "track_id": "01_BN2-131-B_solo", "start": 0.0, "end": 25.0,
     "role": "Stable solo success", "badge": "Solo",
     "source_evidence": "outputs/stage6/cases/success_01_BN2-131-B_solo.json",
     "observation": "Complete Audio-to-Tab flow on a high-scoring solo track."},
    {"slug": "comp_success", "track_id": "05_SS3-98-C_comp", "start": 0.0, "end": 25.0,
     "role": "Chordal accompaniment success", "badge": "Experimental comp",
     "source_evidence": "outputs/stage6/cases/success_05_SS3-98-C_comp.json",
     "observation": "Dense chord input with a strong full-track Stage 6 result."},
    {"slug": "prior_repair", "track_id": "00_BN2-131-B_comp", "start": 20.0, "end": 35.0,
     "role": "Soft DP repair", "badge": "Experimental comp",
     "source_evidence": "outputs/stage6_5_i/cases/prior_repair_00_BN2-131-B_comp.json",
     "key_pred_index": 194, "key_time": 26.134337,
     "observation": "Compare the Transformer error with the soft-prior repair near 26.13 s."},
    {"slug": "honest_failure", "track_id": "02_Jazz1-130-D_solo", "start": 0.0, "end": 25.0,
     "role": "Honest failure", "badge": "Solo limitation",
     "source_evidence": "outputs/stage6/cases/failure_02_Jazz1-130-D_solo.json",
     "observation": "Shows the boundary of upstream transcription and string assignment."},
    {"slug": "prior_harm", "track_id": "00_BN1-129-Eb_comp", "start": 10.0, "end": 23.0,
     "role": "Soft DP harm", "badge": "Experimental comp",
     "source_evidence": "outputs/stage6_5_i/cases/prior_harm_00_BN1-129-Eb_comp.json",
     "key_pred_index": 91, "key_time": 16.037909,
     "observation": "Shows that soft fusion can also change a correct Transformer choice."},
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audio_rows() -> dict[str, bytes]:
    wanted = {c["track_id"] for c in CASES}
    found = {}
    for shard in sorted((ROOT / "data/raw/guitarset_parquet").glob("*.parquet")):
        table = pq.ParquetFile(shard).read(columns=["track_id", "audio_mic"])
        for row in table.to_pylist():
            if row["track_id"] in wanted:
                found[row["track_id"]] = row["audio_mic"]["bytes"]
    if set(found) != wanted:
        raise RuntimeError(f"missing audio tracks: {sorted(wanted - set(found))}")
    return found


def load_predictions() -> dict[str, dict[int, dict]]:
    return {method: {seed: json.loads((ROOT / "outputs/stage6/downstream_pred" /
        f"{method}_seed{seed}.json").read_text(encoding="utf-8"))["predictions"]
        for seed in (0, 1, 2)} for method in METHODS}


def shift_event(event: dict, start: float) -> dict:
    row = dict(event)
    row["onset"] = float(row["onset"]) - start
    return row


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    audio = audio_rows()
    truth = load_truth_by_track()
    fold_of = build_fold_of_track()
    predictions = load_predictions()
    manifest = []

    for case in CASES:
        tid, start, requested_end = case["track_id"], case["start"], case["end"]
        samples, sr = sf.read(io.BytesIO(audio[tid]), dtype="float32", always_2d=True)
        duration = len(samples) / sr
        end = min(float(requested_end), duration)
        if not start < end:
            raise RuntimeError(f"invalid clip for {tid}: {start}, {end}, duration={duration}")
        clip = samples[round(start * sr):round(end * sr)]
        audio_path = ASSET_DIR / f"{case['slug']}.wav"
        sf.write(audio_path, clip, sr, subtype="PCM_16")

        gaps = load_gaps_events(tid)
        downstream = convert_gaps_to_downstream(gaps)
        indices = [i for i, event in enumerate(downstream)
                   if start <= float(event["onset"]) < end]
        clip_events = [shift_event(downstream[i], start) for i in indices]
        truth_events = [shift_event(event, start) for event in truth[tid]
                        if start <= float(event["onset"]) < end]
        case_dir = OUT / case["slug"]
        case_dir.mkdir(exist_ok=True)
        (case_dir / "events.json").write_text(json.dumps(clip_events, indent=2) + "\n",
                                                encoding="utf-8")
        (case_dir / "truth.json").write_text(json.dumps(truth_events, indent=2) + "\n",
                                               encoding="utf-8")

        pred_docs = {}
        for method in METHODS:
            seed_predictions = {}
            for seed in (0, 1, 2):
                full = predictions[method][seed][tid]
                seed_predictions[str(seed)] = [dict(full[i], event_idx=j)
                                                for j, i in enumerate(indices)]
            pred_docs[method] = seed_predictions
            pred_path = case_dir / f"{method}.json"
            pred_path.write_text(json.dumps({"method": method,
                "track_id": tid, "outer_fold": fold_of[tid],
                "original_event_indices": indices,
                "predictions_by_seed": seed_predictions}, indent=2) + "\n",
                encoding="utf-8")
            export_tab_png(case_dir / f"tab_{method}.png", clip_events,
                           seed_predictions["0"], method)

        truth_predictions = [{"event_idx": i, "chord_group": e["chord_group"],
                              "pitch": e["pitch"], "true_string": e["string"],
                              "pred_string": e["string"], "pred_fret": e["fret"]}
                             for i, e in enumerate(truth_events)]
        export_tab_png(case_dir / "tab_truth.png", truth_events, truth_predictions, "truth")

        source = json.loads((ROOT / case["source_evidence"]).read_text(encoding="utf-8"))
        key_check = None
        if "key_pred_index" in case:
            key_check = {"original_pred_index": case["key_pred_index"],
                         "inside_clip": case["key_pred_index"] in indices,
                         "clip_event_index": (indices.index(case["key_pred_index"])
                                              if case["key_pred_index"] in indices else None),
                         "expected_time_sec": case["key_time"]}
            if not key_check["inside_clip"]:
                raise RuntimeError(f"key event missing from {case['slug']}")

        card = {**case, "actual_end": end, "duration_sec": end - start,
                "outer_fold": fold_of[tid], "audio_path": audio_path.relative_to(ROOT).as_posix(),
                "audio_sha256": sha(audio_path), "gaps_events_in_clip": len(clip_events),
                "truth_events_in_clip": len(truth_events), "evaluation_seed_displayed": 0,
                "all_prediction_seeds_packaged": [0, 1, 2], "key_event_check": key_check,
                "full_track_stage6_score": source.get("score"),
                "truth_overlay": True,
                "disclaimer": "Frozen evaluation replay; selection used truth and is descriptive only."}
        (case_dir / "case.json").write_text(json.dumps(card, indent=2) + "\n",
                                              encoding="utf-8")
        manifest.append(card)

    checks = {
        "five_cases": len(manifest) == 5,
        "all_audio_exists": all((ROOT / c["audio_path"]).is_file() for c in manifest),
        "all_three_methods_and_truth": all(all((OUT / c["slug"] / f).is_file() for f in
            ("transformer.json", "soft_dp_prior.json", "hard.json", "truth.json",
             "tab_transformer.png", "tab_soft_dp_prior.png", "tab_hard.png", "tab_truth.png"))
            for c in manifest),
        "key_events_inside_clips": all(c["key_event_check"] is None or
                                       c["key_event_check"]["inside_clip"] for c in manifest),
        "folds_resolved": all(isinstance(c["outer_fold"], int) for c in manifest),
    }
    doc = {"stage": "S7-D", "status": "PASS" if all(checks.values()) else "FAIL",
           "checks": checks, "cases": manifest}
    (OUT / "manifest.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": doc["status"], "checks": checks,
                      "cases": [{"slug": c["slug"], "track_id": c["track_id"],
                                 "duration": c["duration_sec"],
                                 "gaps_events": c["gaps_events_in_clip"],
                                 "truth_events": c["truth_events_in_clip"]} for c in manifest]},
                     indent=2))
    if doc["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
