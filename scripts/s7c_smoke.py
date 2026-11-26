"""S7-C fresh-audio, cache and export smoke test."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mido
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from web.audio_pipeline import Stage7AudioPipeline  # noqa: E402


def main() -> None:
    pipeline = Stage7AudioPipeline()
    records = []
    checks = {}
    for mode in ("solo", "comp"):
        path = ROOT / "outputs/stage6/smoke_audio" / f"00_BN1-129-Eb_{mode}_mic.wav"
        first = pipeline.process(path, use_cache=False)
        second = pipeline.process(path, use_cache=True)
        events = first["events"]
        length_ok = all(len(first["predictions"][m]) == len(events) for m in
                        ("transformer", "soft_dp_prior", "hard"))
        cache_ok = second["runtime"]["cache_hit"] is True
        paths = [Path(x) for x in first["exports"].values()]
        export_ok = all(p.is_file() and p.stat().st_size > 0 for p in paths)
        mido.MidiFile(first["exports"]["midi"])
        for key, value in first["exports"].items():
            if key.startswith("tab_"):
                with Image.open(value) as image:
                    image.verify()
        frozen_path = ROOT / "outputs/stage6/gaps_events" / mode / f"00_BN1-129-Eb_{mode}.json"
        frozen_count = len(json.loads(frozen_path.read_text(encoding="utf-8"))["events"])
        frozen_count_ok = len(events) == frozen_count
        records.append({"mode": mode, "events": len(events),
                        "stage6_event_count": frozen_count,
                        "stage6_event_count_ok": frozen_count_ok, "length_ok": length_ok,
                        "cache_ok": cache_ok, "exports_ok": export_ok,
                        "runtime": first["runtime"], "exports": first["exports"]})
    checks = {
        "fresh_wav_pipeline": all(r["events"] > 0 for r in records),
        "stage6_event_counts_reproduced": all(r["stage6_event_count_ok"] for r in records),
        "three_methods_preserve_length": all(r["length_ok"] for r in records),
        "second_run_cache_hit": all(r["cache_ok"] for r in records),
        "json_midi_png_exports_readable": all(r["exports_ok"] for r in records),
    }
    doc = {"stage": "S7-C", "status": "PASS" if all(checks.values()) else "FAIL",
           "checks": checks, "records": records}
    out = ROOT / "outputs/stage7/s7c_smoke.json"
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(doc, indent=2))
    if doc["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
