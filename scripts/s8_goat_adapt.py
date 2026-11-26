"""Adapt GOAT candidate annotations without extracting audio or running models."""
from __future__ import annotations

import csv
from collections import Counter
import io
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.goat_adapter import adapt_item

ARCHIVE = ROOT / "data/raw/stage8/GOAT.zip"
OUT = ROOT / "data/processed/stage8/goat"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    item_audits, all_events = [], []
    with zipfile.ZipFile(ARCHIVE) as z:
        rows = list(csv.DictReader(io.StringIO(z.read("GOAT/metadata.csv").decode("utf-8-sig"))))
        for row in rows:
            item = row["item"]
            base = f"GOAT/data/{item}/{item}"
            midi_path = row.get("finealigned_midi_path", "").replace("GOAT/", "GOAT/data/", 1)
            if not midi_path or midi_path not in z.namelist():
                continue
            result = adapt_item(z.read(base + ".gp"), z.read(midi_path), item)
            standard = result["tunings"] == [[40, 45, 50, 55, 59, 64]] and all(c == 0 for c in result["capos"])
            if not standard:
                continue
            events = result.pop("events")
            reasons = Counter(r for e in events for r in e["exclusion_reasons"])
            result.update({"official_split": row["split"], "player": row["player"],
                           "metadata_alignment_f_measure": float(row["alignment_f_measure_fine"]),
                           "matched_core_events": sum(e["core_eligible"] for e in events),
                           "event_exclusion_reasons": dict(reasons)})
            item_audits.append(result)
            for event in events:
                event.update({"official_split": row["split"], "player": row["player"]})
            all_events.extend(events)
    with (OUT / "events_candidates.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for event in all_events: fh.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
    coverage = {
        "status": "ADAPTED_PENDING_CALIBRATION_GROUPING_AND_THRESHOLDS",
        "candidate_items": len(item_audits), "matched_events": len(all_events),
        "core_eligible_events": sum(e["core_eligible"] for e in all_events),
        "excluded_event_reasons": dict(Counter(r for e in all_events for r in e["exclusion_reasons"])),
        "midi_channels_are_labels": False,
        "model_predictions_run": False,
        "items": item_audits,
    }
    (OUT / "adapter_audit.json").write_text(json.dumps(coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in coverage.items() if k != "items"}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
