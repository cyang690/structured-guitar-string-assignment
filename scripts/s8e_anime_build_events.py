"""Convert eligible AnimeTAB full songs to auditable note events; no training."""
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.s8e_anime_candidate_audit import SOURCE, STANDARD, midi_pitch

OUT = ROOT / "data/processed/stage8/animetab"
REPORT = ROOT / "outputs/stage8/S8E_ANIMETAB_ADAPTER_AUDIT.json"


def title_key(filename):
    stem = Path(filename).stem.casefold()
    stem = re.sub(r"(?:[\s._-]+(?:tv[\s._-]*side|ver\.?\s*\d+|\d+))+$", "", stem)
    return re.sub(r"\s+", "", stem)


def get_tempo(direction):
    sound = direction.find("sound")
    if sound is not None and sound.get("tempo"):
        return float(sound.get("tempo"))
    value = direction.findtext("direction-type/metronome/per-minute")
    return float(value) if value else None


def parse_score(path):
    root = ET.parse(path).getroot()
    raw, tempos, issues = [], [(0.0, 120.0)], Counter()
    for part in root.findall("part"):
        absolute = 0.0
        div = 1.0
        for measure in part.findall("measure"):
            cursor = 0.0
            maximum = 0.0
            previous_note = 0.0
            for node in measure:
                tag = node.tag
                if tag == "attributes":
                    value = node.findtext("divisions")
                    if value:
                        div = float(value)
                    if div <= 0:
                        raise ValueError(f"bad divisions {path.name}")
                elif tag == "backup":
                    cursor -= float(node.findtext("duration", "0")) / div
                elif tag == "forward":
                    cursor += float(node.findtext("duration", "0")) / div
                    maximum = max(maximum, cursor)
                elif tag == "direction":
                    tempo = get_tempo(node)
                    if tempo is not None:
                        tempos.append((absolute + cursor, tempo))
                elif tag == "note":
                    chord = node.find("chord") is not None
                    onset = previous_note if chord else cursor
                    if not chord:
                        previous_note = onset
                    duration = float(node.findtext("duration", "0")) / div
                    if node.findtext("staff") == "2" and node.find("rest") is None:
                        technical = node.find("notations/technical")
                        string = technical.findtext("string") if technical is not None else None
                        fret = technical.findtext("fret") if technical is not None else None
                        pitch = midi_pitch(node.find("pitch"))
                        tie_types = {x.get("type") for x in node.findall("tie")}
                        excluded = []
                        if not string or not fret or pitch is None:
                            excluded.append("missing_string_fret_or_pitch")
                        else:
                            string, fret = int(string), int(fret)
                            if not 1 <= string <= 6 or not 0 <= fret <= 24:
                                excluded.append("outside_core_string_fret")
                            elif pitch != STANDARD[6 - string] + fret:
                                excluded.append("pitch_string_fret_mismatch")
                        if duration <= 0 or onset < -1e-6:
                            excluded.append("invalid_time")
                        if node.find("grace") is not None or node.findtext("notehead") == "x":
                            excluded.append("grace_or_dead_note")
                        if technical is not None and (technical.find("bend") is not None or
                                                      technical.find("harmonic") is not None):
                            excluded.append("bend_or_harmonic")
                        raw.append({"q_onset": absolute + onset, "q_duration": duration,
                                    "pitch": pitch, "string": string if isinstance(string, int) else None,
                                    "fret": fret if isinstance(fret, int) else None,
                                    "voice": node.findtext("voice", ""), "part": part.get("id", ""),
                                    "tie_types": sorted(tie_types), "exclusions": excluded})
                        issues.update(excluded)
                    if not chord:
                        cursor += duration
                        maximum = max(maximum, cursor)
            if maximum < -1e-6:
                raise ValueError(f"negative measure {path.name}")
            absolute += maximum
    tempo_map = []
    for q, bpm in sorted(tempos, key=lambda x: x[0]):
        if bpm <= 0:
            raise ValueError(f"bad tempo {path.name}")
        if tempo_map and abs(tempo_map[-1][0] - q) < 1e-8:
            tempo_map[-1] = (q, bpm)
        else:
            tempo_map.append((q, bpm))
    def seconds(q):
        elapsed = 0.0
        previous_q, bpm = tempo_map[0]
        for next_q, next_bpm in tempo_map[1:]:
            if q <= next_q:
                break
            elapsed += (next_q - previous_q) * 60 / bpm
            previous_q, bpm = next_q, next_bpm
        return elapsed + (q - previous_q) * 60 / bpm
    # Merge tied notes within the same part/voice/string/pitch. A tie stop is
    # continuation, not a second onset; unmatched stops are excluded.
    merged = []
    active = {}
    for row in sorted(raw, key=lambda e: (e["q_onset"], e["part"], e["voice"], e["string"] or 0)):
        if row["exclusions"]:
            continue
        key = (row["part"], row["voice"], row["string"], row["pitch"])
        types = set(row["tie_types"])
        if "stop" in types:
            previous = active.get(key)
            if previous is None:
                issues["unmatched_tie_stop"] += 1
                continue
            previous["q_end"] = max(previous["q_end"], row["q_onset"] + row["q_duration"])
            if "start" not in types:
                active.pop(key, None)
            issues["merged_tie_segment"] += 1
            continue
        event = {k: row[k] for k in ("q_onset", "pitch", "string", "fret")}
        event["q_end"] = row["q_onset"] + row["q_duration"]
        merged.append(event)
        if "start" in types:
            active[key] = event
    issues["unclosed_tie_start"] += len(active)
    final = []
    for event in merged:
        onset = seconds(event["q_onset"])
        end = seconds(event["q_end"])
        if end <= onset:
            issues["nonpositive_converted_duration"] += 1
            continue
        final.append({"source": "animetab", "onset": round(onset, 7),
                      "duration": round(end - onset, 7), "pitch": event["pitch"],
                      "string": event["string"] - 1, "fret": event["fret"],
                      "beat_phase": event["q_onset"] % 1})
    final.sort(key=lambda e: (e["onset"], e["pitch"], e["string"]))
    group, start = -1, None
    for event in final:
        if start is None or event["onset"] - start > .030000001:
            group += 1
            start = event["onset"]
        event["chord_group"] = group
    counts = Counter(e["chord_group"] for e in final)
    for event in final:
        event["chord_size"] = counts[event["chord_group"]]
    return final, dict(issues), len(raw), len(tempo_map)


def main():
    candidate = json.loads((ROOT / "outputs/stage8/S8E_ANIMETAB_CANDIDATE_AUDIT.json").read_text(encoding="utf-8"))
    qualified = [r for r in candidate["files"] if r.get("standard_tuning") and
                 r["counts"].get("in_core_range", 0) >= 30 and
                 r["counts"].get("standard_pitch_consistent", 0) / r["counts"]["in_core_range"] >= .99]
    by_title = defaultdict(list)
    for row in qualified:
        by_title[title_key(row["file"])].append(row)
    chosen = [max(rows, key=lambda r: (r["counts"]["standard_pitch_consistent"], r["file"]))
              for rows in by_title.values()]
    chosen.sort(key=lambda r: r["file"])
    OUT.mkdir(parents=True, exist_ok=True)
    event_path = OUT / "events_candidate_v1.jsonl"
    manifest, totals = [], Counter()
    with event_path.open("w", encoding="utf-8", newline="\n") as fh:
        for index, row in enumerate(chosen):
            events, issues, raw_count, tempo_changes = parse_score(SOURCE / row["file"])
            track_id = f"anime_{index:03d}"
            for e in events:
                e["track_id"] = track_id
                e["group_id"] = f"animetab:{title_key(row['file'])}"
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
            manifest.append({"track_id": track_id, "file": row["file"], "sha256": row["sha256"],
                             "work_group": title_key(row["file"]), "events": len(events),
                             "raw_tab_notes": raw_count, "tempo_changes": tempo_changes,
                             "exclusions": issues})
            totals["events"] += len(events)
            totals["raw_tab_notes"] += raw_count
            totals.update({f"excluded_{k}": v for k, v in issues.items()})
    if any(row["events"] < 30 for row in manifest):
        raise RuntimeError("A selected song fell below 30 training events after filtering")
    result = {"status": "ADAPTER_CANDIDATE_NOT_TRAINING_APPROVED", "source_files": len(chosen),
              "work_groups": len(by_title), "totals": dict(totals), "tracks": manifest,
              "event_file": event_path.relative_to(ROOT).as_posix(),
              "event_sha256": hashlib.sha256(event_path.read_bytes()).hexdigest(),
              "limitations": ["repeats not unfolded", "source rights and cross-corpus overlap pending"]}
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "tracks"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
