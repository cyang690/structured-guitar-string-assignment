"""Read-only full-song AnimeTAB eligibility audit for S8-E; no training."""
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/stage8/animetab_audit/AnimeTAB/Entire songs"
OUT = ROOT / "outputs/stage8/S8E_ANIMETAB_CANDIDATE_AUDIT.json"
PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
STANDARD = [40, 45, 50, 55, 59, 64]


def midi_pitch(node):
    if node is None:
        return None
    step = node.findtext("step")
    octave = node.findtext("octave")
    if step not in PC or octave is None:
        return None
    return 12 * (int(octave) + 1) + PC[step] + int(node.findtext("alter", "0"))


def audit(path):
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, ValueError) as exc:
        return {"file": path.name, "status": "parse_error", "reason": str(exc)}
    tunings = []
    for details in root.iter("staff-details"):
        values = {}
        for node in details.findall("staff-tuning"):
            line = node.attrib.get("line")
            step = node.findtext("tuning-step")
            octave = node.findtext("tuning-octave")
            values[int(line)] = (12 * (int(octave) + 1) + PC[step] +
                                 int(node.findtext("tuning-alter", "0"))) if step in PC and octave else None
        if values:
            tunings.append([values.get(i) for i in range(1, 7)])
    distinct = sorted(set(tuple(t) for t in tunings), key=str)
    counts = Counter()
    for note in root.iter("note"):
        if note.findtext("staff") != "2" or note.find("rest") is not None:
            continue
        counts["tab_notes"] += 1
        technical = note.find("notations/technical")
        if technical is None:
            counts["missing_fingering"] += 1
            continue
        string = technical.findtext("string")
        fret = technical.findtext("fret")
        if string is None or fret is None:
            counts["missing_fingering"] += 1
            continue
        counts["has_string_fret"] += 1
        string, fret = int(string), int(fret)
        pitch = midi_pitch(note.find("pitch"))
        if 1 <= string <= 6 and 0 <= fret <= 24 and pitch is not None:
            counts["in_core_range"] += 1
            if pitch == STANDARD[6 - string] + fret:
                counts["standard_pitch_consistent"] += 1
            if len(distinct) == 1 and all(x is not None for x in distinct[0]):
                if pitch == distinct[0][6 - string] + fret:
                    counts["source_tuning_pitch_consistent"] += 1
        if note.find("tie") is not None:
            counts["tie_notes"] += 1
        if note.find("notations/technical/harmonic") is not None or note.find("notations/technical/bend") is not None:
            counts["harmonic_or_bend"] += 1
    return {"file": path.name, "status": "parsed", "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "tuning_variants": distinct, "standard_tuning": distinct == [tuple(STANDARD)],
            "counts": dict(counts)}


def main():
    rows = [audit(p) for p in sorted(SOURCE.glob("*.xml"))]
    standard = [r for r in rows if r.get("standard_tuning")]
    eligible = [r for r in standard if r["counts"].get("in_core_range", 0) >= 30
                and r["counts"].get("standard_pitch_consistent", 0) / max(1, r["counts"].get("in_core_range", 0)) >= .99]
    def title_key(row):
        stem = Path(row["file"]).stem.casefold()
        stem = re.sub(r"(?:[\s._-]+(?:tv[\s._-]*side|ver\.?\s*\d+|\d+))+$", "", stem)
        return re.sub(r"\s+", "", stem)
    result = {"source": "AnimeTAB official GitHub local checkout", "full_song_xml": len(rows),
              "parsed": sum(r["status"] == "parsed" for r in rows),
              "standard_tuning_songs": len(standard), "eligible_provisional_songs": len(eligible),
              "eligible_distinct_sha256": len({r["sha256"] for r in eligible}),
              "eligible_conservative_title_groups": len({title_key(r) for r in eligible}),
              "eligible_provisional_events": sum(r["counts"]["standard_pitch_consistent"] for r in eligible),
              "policy": "standard tuning, >=30 in-range notes, >=99% source MIDI pitch/string/fret agreement",
              "not_yet_verified": ["tempo/voice/tie mapping", "30/20/10 manual or independent sample checks",
                                   "cross-source work-level overlap", "score-level rights/attribution"],
              "files": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "files"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
