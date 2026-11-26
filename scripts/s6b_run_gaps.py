"""S6-B full GuitarSet microphone inference with atomic per-track caching."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/stage6"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "tmp/numba_stage6"))
sys.path.insert(0, str(ROOT))

from scripts.s6a_smoke_audit import digest, peak_working_set, validate_events, write_json


def atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def valid_cache(raw_path: Path, event_path: Path, audio_hash: str, protocol_hash: str) -> bool:
    try:
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        events_doc = json.loads(event_path.read_text(encoding="utf-8"))
        return (raw["status"] in {"success", "empty"}
                and raw["audio_sha256"] == audio_hash
                and raw["protocol_sha256"] == protocol_hash
                and events_doc["audio_sha256"] == audio_hash
                and events_doc["protocol_sha256"] == protocol_hash
                and validate_events(events_doc["events"])["pass"]
                and len(events_doc["events"]) == raw["event_count"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def trim_and_reprocess(trans, result, audio_samples: int, sample_rate: int):
    """Remove padded frame predictions before event post-processing.

    The upstream library mistakenly slices frame arrays with a sample count. We
    retain its single forward pass, trim all frame arrays at the correct unit,
    then deterministically repeat only the event post-processing.
    """
    from piano_transcription_inference.utilities import RegressionPostProcessor

    import numpy as np

    valid_frames = max(1, int(audio_samples * trans.frames_per_second // sample_rate) + 1)
    trimmed = {}
    for key, value in result["output_dict"].items():
        if getattr(value, "ndim", 0) < 1:
            continue
        real = value[:valid_frames].copy()
        # The detector only emits an event after an active note closes. One zero
        # sentinel frame closes notes sustained through the final real frame.
        trimmed[key] = np.concatenate([real, np.zeros_like(real[:1])], axis=0)
    processor = RegressionPostProcessor(
        trans.frames_per_second, classes_num=trans.classes_num,
        onset_threshold=trans.onset_threshold, offset_threshold=trans.offset_threshod,
        frame_threshold=trans.frame_threshold,
        pedal_offset_threshold=trans.pedal_offset_threshold)
    note_events, pedal_events = processor.output_dict_to_midi_events(trimmed)
    return {"output_dict": trimmed, "est_note_events": note_events,
            "est_pedal_events": pedal_events, "valid_frames": valid_frames}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=["solo", "comp", "all"], default="all")
    parser.add_argument("--retry-failures", action="store_true")
    args = parser.parse_args()

    import librosa
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from hf_midi_transcription import MidiTranscriptionModel

    smoke = json.loads((OUT / "smoke_test.json").read_text(encoding="utf-8"))
    if not smoke.get("full_gate_pass"):
        raise RuntimeError("S6-A full gate has not passed")
    protocol_path = OUT / "gaps_inference_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol_hash = digest(protocol_path)
    input_manifest = json.loads((OUT / "input_manifest.json").read_text(encoding="utf-8"))
    frozen = {e["path"]: e for e in input_manifest["files"]}
    for rel in ["checkpoints/guitar-gaps.pth"] + [
            f"data/raw/guitarset_parquet/train-{i:05d}-of-00005.parquet" for i in range(5)]:
        current = ROOT / rel
        if current.stat().st_size != frozen[rel]["bytes"] or digest(current) != frozen[rel]["sha256"]:
            raise RuntimeError(f"Frozen input drift: {rel}")

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MidiTranscriptionModel(instrument="guitar",
        checkpoint_path=str(ROOT / protocol["checkpoint"]), device=device,
        batch_size=protocol["batch_size"])
    trans = model.transcriptor

    conditions = ["solo", "comp"] if args.condition == "all" else [args.condition]
    records = []
    for condition in conditions:
        for shard in sorted((ROOT / "data/raw/guitarset_parquet").glob("*.parquet")):
            table = pq.ParquetFile(shard).read(columns=["track_id", "mode", "audio_mic"])
            for row_index, row in enumerate(table.to_pylist()):
                if row["mode"] != condition:
                    continue
                tid = row["track_id"]
                blob = row["audio_mic"]["bytes"]
                audio_hash = hashlib.sha256(blob).hexdigest()
                raw_path = OUT / "gaps_raw" / condition / f"{tid}.json"
                event_path = OUT / "gaps_events" / condition / f"{tid}.json"
                if valid_cache(raw_path, event_path, audio_hash, protocol_hash):
                    cached = json.loads(raw_path.read_text(encoding="utf-8"))
                    records.append({**cached["runtime"], "track_id": tid, "condition": condition,
                                    "status": cached["status"], "event_count": cached["event_count"],
                                    "cache_action": "reused"})
                    print(f"[{condition}] {tid}: cached ({cached['event_count']} events)", flush=True)
                    continue
                if raw_path.exists() and not args.retry_failures:
                    try:
                        old = json.loads(raw_path.read_text(encoding="utf-8"))
                        if old.get("status") == "failed":
                            records.append({"track_id": tid, "condition": condition, "status": "failed",
                                            "event_count": 0, "cache_action": "failure_preserved",
                                            **old.get("runtime", {})})
                            continue
                    except (OSError, ValueError):
                        pass
                start = time.perf_counter()
                runtime = {"shard": shard.relative_to(ROOT).as_posix(), "row_index": row_index}
                try:
                    y, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
                    duration = len(y) / sr
                    audio = librosa.resample(y.mean(axis=1), orig_sr=sr, target_sr=16000,
                                             res_type="soxr_hq")
                    if not np.isfinite(audio).all() or not len(audio):
                        raise ValueError("nonfinite or empty decoded audio")
                    if device == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                    infer_start = time.perf_counter()
                    with torch.inference_mode():
                        result = trans.transcribe(audio, None)
                    result = trim_and_reprocess(trans, result, len(audio), 16000)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    infer_seconds = time.perf_counter() - infer_start
                    raw_events = result["est_note_events"]
                    events = []
                    onset_output = result["output_dict"]["reg_onset_output"]
                    for raw_index, event in enumerate(raw_events):
                        pitch = int(event["midi_note"])
                        frame = int(np.clip(round(float(event["onset_time"])
                                                  * trans.frames_per_second), 0,
                                            len(onset_output) - 1))
                        confidence = float(onset_output[frame, pitch - 21])
                        raw_offset = float(event["offset_time"])
                        bounded_offset = min(raw_offset, duration)
                        # A valid onset is guaranteed to be inside the audio. Preserve a
                        # strictly positive duration against sub-frame rounding at the end.
                        bounded_offset = max(bounded_offset, min(duration, float(event["onset_time"]) + 1e-6))
                        events.append({"track_id": tid,
                            "event_id": f"{tid}:gaps:{raw_index:06d}", "raw_index": raw_index,
                            "pitch": pitch, "onset_sec": float(event["onset_time"]),
                            "offset_sec": bounded_offset, "raw_offset_sec": raw_offset,
                            "offset_was_clipped": raw_offset > duration,
                            "confidence": confidence})
                    events.sort(key=lambda e: (e["onset_sec"], e["pitch"], e["offset_sec"], e["raw_index"]))
                    check = validate_events(events)
                    if not check["pass"]:
                        raise ValueError(f"normalized event validation failed: {check}")
                    status = "empty" if not events else "success"
                    runtime.update({"audio_duration_sec": duration, "original_sr": sr,
                        "channels": y.shape[1], "inference_seconds": infer_seconds,
                        "total_seconds": time.perf_counter() - start,
                        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else 0,
                        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else 0,
                        "process_peak_working_set_bytes": peak_working_set()})
                    raw_doc = {"track_id": tid, "condition": condition, "status": status,
                        "audio_field": "audio_mic", "audio_sha256": audio_hash,
                        "protocol_sha256": protocol_hash, "event_count": len(events),
                        "audio_duration_sec": duration,
                        "raw_note_events_after_frame_trim": raw_events,
                        "raw_pedal_events": result["est_pedal_events"],
                        "frame_trim": {"valid_frames": result["valid_frames"],
                                       "implementation": "trimmed_frames_v2"},
                        "audit": {"onsets_outside_audio": sum(e["onset_sec"] >= duration for e in events),
                                  "offsets_beyond_audio": sum(e["offset_sec"] > duration for e in events),
                                  "offsets_clipped_after_frame_trim": sum(e["offset_was_clipped"] for e in events),
                                  "validation": check}, "runtime": runtime}
                    event_doc = {"track_id": tid, "condition": condition, "status": status,
                        "audio_sha256": audio_hash, "protocol_sha256": protocol_hash,
                        "normalization": protocol["normalization"], "events": events}
                    write_json(raw_path, raw_doc)
                    write_json(event_path, event_doc)
                    records.append({**runtime, "track_id": tid, "condition": condition,
                                    "status": status, "event_count": len(events),
                                    "cache_action": "computed"})
                    print(f"[{condition}] {tid}: {status}, {len(events)} events, {infer_seconds:.2f}s", flush=True)
                except Exception:
                    runtime["total_seconds"] = time.perf_counter() - start
                    fail = {"track_id": tid, "condition": condition, "status": "failed",
                            "audio_field": "audio_mic", "audio_sha256": audio_hash,
                            "protocol_sha256": protocol_hash, "event_count": 0,
                            "error": traceback.format_exc(), "runtime": runtime}
                    write_json(raw_path, fail)
                    records.append({**runtime, "track_id": tid, "condition": condition,
                                    "status": "failed", "event_count": 0,
                                    "cache_action": "computed"})
                    print(f"[{condition}] {tid}: FAILED", flush=True)

    # Re-audit all expected tracks, including the other condition after two-phase execution.
    expected = []
    for shard in sorted((ROOT / "data/raw/guitarset_parquet").glob("*.parquet")):
        for row in pq.ParquetFile(shard).read(columns=["track_id", "mode", "audio_mic.bytes"]).to_pylist():
            expected.append((row["track_id"], row["mode"], hashlib.sha256(row["audio_mic"]["bytes"]).hexdigest()))
    coverage_rows = []
    for tid, condition, audio_hash in expected:
        raw_path = OUT / "gaps_raw" / condition / f"{tid}.json"
        event_path = OUT / "gaps_events" / condition / f"{tid}.json"
        if not raw_path.exists():
            coverage_rows.append({"track_id": tid, "condition": condition, "status": "not_run"})
            continue
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        status = raw.get("status", "invalid_cache")
        if status in {"success", "empty"} and not valid_cache(raw_path, event_path, audio_hash, protocol_hash):
            status = "invalid_cache"
        coverage_rows.append({"track_id": tid, "condition": condition, "status": status,
                              "event_count": raw.get("event_count", 0),
                              "onsets_outside_audio": raw.get("audit", {}).get("onsets_outside_audio"),
                              "offsets_beyond_audio": raw.get("audit", {}).get("offsets_beyond_audio"),
                              **raw.get("runtime", {})})
    summary = {}
    for condition in ["solo", "comp"]:
        subset = [r for r in coverage_rows if r["condition"] == condition]
        counts = {s: sum(r["status"] == s for r in subset)
                  for s in ["success", "empty", "failed", "invalid_cache", "not_run"]}
        summary[condition] = {"target": len(subset), **counts,
            "events": sum(r.get("event_count", 0) for r in subset),
            "offsets_beyond_audio": sum(r.get("offsets_beyond_audio") or 0 for r in subset),
            "complete": counts["success"] + counts["empty"] + counts["failed"] == len(subset)
                        and counts["invalid_cache"] == counts["not_run"] == 0}
    write_json(OUT / "gaps_coverage.json", {"stage": "S6-B", "protocol_sha256": protocol_hash,
        "summary": summary, "tracks": coverage_rows})
    fields = sorted({k for row in coverage_rows for k in row})
    runtime_path = OUT / "gaps_runtime.csv"
    runtime_path.parent.mkdir(parents=True, exist_ok=True)
    temp = runtime_path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(coverage_rows)
    temp.replace(runtime_path)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
