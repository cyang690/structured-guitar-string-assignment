"""Extract only short DI WAV windows for the frozen GOAT calibration sample."""
from __future__ import annotations

import csv
from array import array
import io
import json
import math
from pathlib import Path
import wave
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/raw/stage8/GOAT.zip"
BASE = ROOT / "data/processed/stage8/goat"
OUT = BASE / "calibration_audio"


def reference_wav(path: Path, events: list[dict], clip_start: float, clip_end: float) -> None:
    rate = 16_000
    samples = array("h", [0]) * max(1, int((clip_end - clip_start) * rate))
    for event in events:
        frequency = 440.0 * 2 ** ((event["pitch"] - 69) / 12)
        start = max(0, int((event["onset"] - clip_start) * rate))
        end = min(len(samples), int((event["onset"] + min(event["duration"], 1.5) - clip_start) * rate))
        for i in range(start, end):
            envelope = min(1.0, (i - start) / (0.01 * rate + 1), (end - i) / (0.03 * rate + 1))
            samples[i] += int(7000 * envelope * math.sin(2 * math.pi * frequency * i / rate) / max(1, len(events)))
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1); target.setsampwidth(2); target.setframerate(rate); target.writeframes(samples.tobytes())


def main() -> None:
    sample = json.loads((BASE / "calibration_sample.json").read_text(encoding="utf-8"))
    context_by_item = {}
    for line in (BASE / "events_candidates.jsonl").read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["core_eligible"]:
            context_by_item.setdefault(event["item"], []).append(event)
    requests = []
    for category in ("single_note", "polyphonic_group"):
        for index, row in enumerate(sample[category]):
            start = min(e["onset"] for e in row["events"])
            end = max(e["onset"] + e["duration"] for e in row["events"])
            requests.append((category, index, row["item"], start, end, row["events"]))
    for index, row in enumerate(sample["cross_group_sustain"]):
        event = row["event"]
        requests.append(("cross_group_sustain", index, row["item"], event["onset"],
                         max(event["onset"] + event["duration"], row["next_group_onset"] + 0.2), [event]))
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    with zipfile.ZipFile(ARCHIVE) as z:
        metadata = {r["item"]: r for r in csv.DictReader(io.StringIO(z.read("GOAT/metadata.csv").decode("utf-8-sig")))}
        cache = {}
        for category, index, item, start, end, events in requests:
            if item not in cache:
                path = metadata[item]["di_audio_path"].replace("GOAT/", "GOAT/data/", 1)
                cache[item] = z.read(path)
            with wave.open(io.BytesIO(cache[item]), "rb") as source:
                rate, channels, width = source.getframerate(), source.getnchannels(), source.getsampwidth()
                clip_start, clip_end = max(0.0, start - 1.0), end + 1.0
                source.setpos(min(source.getnframes(), int(clip_start * rate)))
                frames = source.readframes(max(0, int((clip_end - clip_start) * rate)))
            name = f"{category}_{index:02d}_{item}.wav"
            with wave.open(str(OUT / name), "wb") as target:
                target.setnchannels(channels); target.setsampwidth(width); target.setframerate(rate)
                target.writeframes(frames)
            reference_name = f"reference_{category}_{index:02d}_{item}.wav"
            context_events = [e for e in context_by_item[item]
                              if clip_start <= e["onset"] < clip_end]
            reference_wav(OUT / reference_name, context_events, clip_start, clip_end)
            manifest.append({"category": category, "sample_index": index, "item": item,
                             "source_onset": start, "source_end": end,
                             "clip_start": clip_start, "clip_end": clip_end,
                             "file": f"data/processed/stage8/goat/calibration_audio/{name}",
                             "reference_file": f"data/processed/stage8/goat/calibration_audio/{reference_name}",
                             "target_event_count": len(events),
                             "context_reference_event_count": len(context_events),
                             "review": {"reviewer_note": ""}})
    (BASE / "calibration_review_manifest.json").write_text(
        json.dumps({"status": "PENDING_HUMAN_REVIEW", "clips": manifest}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({"clips": len(manifest), "items": sorted({r["item"] for r in manifest}),
                      "output": str(OUT.relative_to(ROOT)).replace("\\", "/")}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
