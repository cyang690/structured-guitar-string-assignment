"""Model-blind, source-level quality screen for all GOAT core candidates."""
from __future__ import annotations

from collections import defaultdict
import csv
import io
import json
from pathlib import Path
import wave
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/processed/stage8/goat"
ARCHIVE = ROOT / "data/raw/stage8/GOAT.zip"
OUT = BASE / "quality_screening.json"
LEDGER = BASE / "quality_exclusion_ledger.csv"

# Frozen before inspecting full-corpus results. Calibration items are excluded
# regardless of their score because they informed this protocol.
RULES = {
    "min_core_events": 30,
    "min_metadata_alignment_f_measure": 0.70,
    "min_gp_midi_match_coverage": 0.70,
    "sample_events_per_item": 12,
    "onset_tolerance_seconds": 0.150,
    "min_onset_support_rate": 0.80,
    "fft_peak_tolerance_hz": 18.0,
    "min_pitch_support_rate": 0.80,
    "require_all_sampled_string_fret_physical": True,
}
OPEN_PITCH = (64, 59, 55, 50, 45, 40)


def choose_events(events: list[dict], count: int) -> list[dict]:
    """Deterministic time-stratified sample, preferring distinct chord groups."""
    ordered = sorted(events, key=lambda e: (e["onset"], e["pitch"], e["string"]))
    distinct = []
    seen = set()
    for event in ordered:
        if event["chord_group"] not in seen:
            distinct.append(event); seen.add(event["chord_group"])
    pool = distinct if len(distinct) >= count else ordered
    if len(pool) <= count:
        return pool
    indices = np.linspace(0, len(pool) - 1, count).round().astype(int)
    return [pool[i] for i in indices]


def decode_wav(data: bytes) -> tuple[int, np.ndarray]:
    with wave.open(io.BytesIO(data), "rb") as source:
        sr, width, channels = source.getframerate(), source.getsampwidth(), source.getnchannels()
        frames = source.readframes(source.getnframes())
    dtype = {1: np.uint8, 2: np.dtype("<i2"), 3: None, 4: np.dtype("<i4")}.get(width)
    if width == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        values = raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8) | (raw[:, 2].astype(np.int32) << 16)
        values = (values ^ 0x800000) - 0x800000
        y = values.astype(np.float64) / 8388608.0
    elif width == 1:
        y = (np.frombuffer(frames, dtype=dtype).astype(np.float64) - 128.0) / 128.0
    else:
        values = np.frombuffer(frames, dtype=dtype)
        y = values.astype(np.float64) / float(np.iinfo(dtype).max)
    if channels > 1: y = y.reshape(-1, channels).mean(axis=1)
    return sr, y


def analyze_item(y: np.ndarray, sr: int, events: list[dict]) -> dict:
    frame_length, hop = 2048, 256
    starts = np.arange(0, max(1, len(y) - frame_length + 1), hop)
    rms = np.array([np.sqrt(np.mean(y[s:s + frame_length] ** 2)) for s in starts])
    rises = np.diff(rms, prepend=rms[0])
    threshold = max(float(np.percentile(rises, 85)), float(np.max(rms)) * 0.015)
    peaks = np.asarray([i * hop / sr for i in range(1, len(rises) - 1)
                        if rises[i] >= threshold and rises[i] >= rises[i - 1] and rises[i] >= rises[i + 1]])
    rows = []
    for event in events:
        nearest = float(np.min(np.abs(peaks - event["onset"]))) if len(peaks) else None
        onset_ok = nearest is not None and nearest <= RULES["onset_tolerance_seconds"]
        center = int((event["onset"] + 0.08) * sr)
        half = 4096
        segment = y[max(0, center - half):min(len(y), center + half)]
        distance = None; pitch_ok = False
        if len(segment) >= 1024:
            spectrum = np.abs(np.fft.rfft(segment * np.hanning(len(segment))))
            frequencies = np.fft.rfftfreq(len(segment), 1 / sr)
            expected = 440.0 * 2 ** ((event["pitch"] - 69) / 12)
            band = np.where((frequencies >= expected - 35) & (frequencies <= expected + 35))[0]
            if len(band):
                peak = float(frequencies[band[np.argmax(spectrum[band])]])
                distance = abs(peak - expected)
                pitch_ok = (distance <= RULES["fft_peak_tolerance_hz"] and
                            float(np.max(spectrum[band])) >= float(np.percentile(spectrum, 85)))
        physical = OPEN_PITCH[event["string"]] + event["fret"] == event["pitch"]
        rows.append({"event_idx": event["event_idx"], "pitch": event["pitch"],
                     "nearest_onset_seconds": nearest, "onset_supported": onset_ok,
                     "fft_peak_distance_hz": distance, "pitch_supported": pitch_ok,
                     "string_fret_physical": physical})
    return {"sampled_events": len(rows),
            "onset_support_rate": sum(r["onset_supported"] for r in rows) / max(1, len(rows)),
            "pitch_support_rate": sum(r["pitch_supported"] for r in rows) / max(1, len(rows)),
            "all_string_fret_physical": all(r["string_fret_physical"] for r in rows),
            "event_results": rows}


def main() -> None:
    adapter = json.loads((BASE / "adapter_audit.json").read_text(encoding="utf-8"))
    grouping = json.loads((BASE / "grouping_draft.json").read_text(encoding="utf-8"))
    calibration_items = {r["selected_item"] for r in grouping["calibration_selection"]}
    audit_by_item = {r["item"]: r for r in adapter["items"]}
    events_by_item = defaultdict(list)
    for line in (BASE / "events_candidates.jsonl").read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["core_eligible"]: events_by_item[event["item"]].append(event)

    results = []
    with zipfile.ZipFile(ARCHIVE) as z:
        metadata = {r["item"]: r for r in csv.DictReader(io.StringIO(z.read("GOAT/metadata.csv").decode("utf-8-sig")))}
        for number, item in enumerate(sorted(audit_by_item, key=lambda x: int(x.split("_")[-1])), 1):
            source = audit_by_item[item]
            selected = choose_events(events_by_item[item], RULES["sample_events_per_item"])
            audio_path = metadata[item]["di_audio_path"].replace("GOAT/", "GOAT/data/", 1)
            sr, y = decode_wav(z.read(audio_path))
            signal = analyze_item(y, sr, selected) if selected else {
                "sampled_events": 0, "onset_support_rate": 0.0, "pitch_support_rate": 0.0,
                "all_string_fret_physical": False, "event_results": []}
            coverage = source["alignment"]["matched_count"] / max(1, source["alignment"]["midi_count"])
            reasons = []
            if item in calibration_items: reasons.append("calibration_item")
            if source["matched_core_events"] < RULES["min_core_events"]: reasons.append("too_few_core_events")
            if source["metadata_alignment_f_measure"] < RULES["min_metadata_alignment_f_measure"]: reasons.append("metadata_alignment_below_threshold")
            if coverage < RULES["min_gp_midi_match_coverage"]: reasons.append("gp_midi_coverage_below_threshold")
            if signal["onset_support_rate"] < RULES["min_onset_support_rate"]: reasons.append("onset_support_below_threshold")
            if signal["pitch_support_rate"] < RULES["min_pitch_support_rate"]: reasons.append("pitch_support_below_threshold")
            if not signal["all_string_fret_physical"]: reasons.append("string_fret_inconsistent")
            results.append({"item": item, "player": source["player"], "official_split": source["official_split"],
                            "metadata_alignment_f_measure": source["metadata_alignment_f_measure"],
                            "gp_midi_match_coverage": coverage, "core_events": source["matched_core_events"],
                            **signal, "quality_eligible": not reasons, "exclusion_reasons": reasons})
            print(f"[{number:03d}/{len(audit_by_item)}] {item}: {'PASS' if not reasons else ','.join(reasons)}", flush=True)

    eligible = [r["item"] for r in results if r["quality_eligible"]]
    reason_counts = defaultdict(int)
    for row in results:
        for reason in row["exclusion_reasons"]: reason_counts[reason] += 1
    payload = {"status": "QUALITY_SCREEN_COMPLETE_GROUP_REVIEW_PENDING", "model_predictions_run": False,
               "rules_frozen_before_full_run": RULES, "candidate_items": len(results),
               "quality_eligible_items": len(eligible), "eligible_items": eligible,
               "exclusion_reason_counts": dict(reason_counts), "items": results}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with LEDGER.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["item", "player", "official_split", "quality_eligible",
                                                       "exclusion_reasons", "metadata_alignment_f_measure",
                                                       "gp_midi_match_coverage", "core_events",
                                                       "onset_support_rate", "pitch_support_rate"])
        writer.writeheader()
        for row in results:
            writer.writerow({**{k: row[k] for k in writer.fieldnames if k != "exclusion_reasons"},
                             "exclusion_reasons": ";".join(row["exclusion_reasons"])})
    print(json.dumps({k: v for k, v in payload.items() if k != "items"}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
