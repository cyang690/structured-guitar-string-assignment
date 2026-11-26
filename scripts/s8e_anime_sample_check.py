"""Independent source-XML checks on 30/20/10 stratified AnimeTAB examples."""
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.s8e_anime_candidate_audit import SOURCE, midi_pitch
from scripts.s8_goat_cross_corpus_audit import load_jsonl

AUDIT = ROOT / "outputs/stage8/S8E_ANIMETAB_FINAL_DATA_GATE.json"
OUT = ROOT / "outputs/stage8/S8E_ANIMETAB_SAMPLE_CHECK.json"


def source_tab_notes(path):
    score = ET.parse(path).getroot()
    values = Counter()
    for node in score.iter("note"):
        if node.findtext("staff") != "2" or node.find("rest") is not None:
            continue
        string = node.findtext("notations/technical/string")
        fret = node.findtext("notations/technical/fret")
        pitch = midi_pitch(node.find("pitch"))
        if string and fret and pitch is not None:
            values[(pitch, int(string) - 1, int(fret))] += 1
    return values


def main():
    data = json.loads(AUDIT.read_text(encoding="utf-8"))
    adapter = json.loads((ROOT / "outputs/stage8/S8E_ANIMETAB_ADAPTER_AUDIT.json").read_text(encoding="utf-8"))
    filename = {row["track_id"]: row["file"] for row in adapter["tracks"]}
    events = defaultdict(list)
    for row in load_jsonl(ROOT / data["events"]):
        events[row["track_id"]].append(row)
    checked = []
    for category, cases in data["samples_30_20_10"].items():
        for case in cases:
            tid = case["track_id"]
            group = [e for e in events[tid] if e["chord_group"] == case["group"]]
            source = source_tab_notes(SOURCE / filename[tid])
            if not group:
                raise RuntimeError(f"No final group {tid} {case['group']}")
            if category == "single_notes" and len(group) != 1:
                raise RuntimeError("Single sample became polyphonic")
            if category == "poly_groups" and len(group) < 2:
                raise RuntimeError("Poly sample became monophonic")
            if category == "cross_group_sustains" and not any(
                    e["onset"] + e["duration"] > case["next_onset"] + .001 for e in group):
                raise RuntimeError("Cross-group sustain not present")
            for e in group:
                if source[(e["pitch"], e["string"], e["fret"])] < 1:
                    raise RuntimeError(f"Missing source TAB tuple: {tid} {e}")
            checked.append({"category": category, "track_id": tid, "group": case["group"],
                            "source_xml": filename[tid], "events": len(group),
                            "source_tuple_match": True})
    counts = Counter(row["category"] for row in checked)
    if counts != Counter({"single_notes": 30, "poly_groups": 20, "cross_group_sustains": 10}):
        raise RuntimeError("30/20/10 sample quotas not met")
    result = {"status": "PASS_AUTOMATED_SOURCE_SPOT_CHECK", "counts": dict(counts),
              "distinct_tracks_checked": len({row["track_id"] for row in checked}),
              "method": "independent XML source TAB tuple lookup plus output structure/time invariants",
              "limitations": "Not a human performance review or independent full MusicXML engine; synthetic known-answer parser test is separate.",
              "samples": checked}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
