"""GOAT annotation adapter.

The GPIF score owns string/fret labels while the fine-aligned MIDI owns audio
time.  MIDI channels are deliberately ignored.  The two event sequences are
matched monotonically by pitch and ambiguous/unmatched events are retained in
the audit rather than force-labelled.
"""

from __future__ import annotations

from collections import defaultdict
import io
import struct
import xml.etree.ElementTree as ET
import zipfile


OPEN_PITCH = (64, 59, 55, 50, 45, 40)  # project strings: high E=0 ... low E=5
TECHNIQUE_KEYS = {
    "Bend", "Harmonic", "Tapped", "LeftHandTapped", "PalmMuted", "Muted",
    "Slide", "HopoOrigin", "HopoDestination", "Trill", "TremoloPicking",
}


def _ints(text: str | None) -> list[int]:
    return [int(v) for v in (text or "").split() if v != "-1"]


def _property_map(node: ET.Element) -> dict[str, ET.Element]:
    return {p.get("name", ""): p for p in node.findall("./Properties/Property")}


def parse_gpif(gp_bytes: bytes) -> dict:
    """Parse a Guitar Pro 7 archive into score-order labelled note events."""
    with zipfile.ZipFile(io.BytesIO(gp_bytes)) as gp:
        root = ET.fromstring(gp.read("Content/score.gpif"))

    tuning_nodes = [
        p for p in root.findall("./Tracks/Track/Staves/Staff/Properties/Property")
        if p.get("name") == "Tuning"
    ]
    tunings = [_ints(p.findtext("Pitches")) for p in tuning_nodes]
    capo_nodes = [
        p for p in root.findall("./Tracks/Track/Staves/Staff/Properties/Property")
        if p.get("name") == "CapoFret"
    ]
    capos = [int(p.findtext("Fret", "0")) for p in capo_nodes]

    notes = {n.get("id"): n for n in root.findall("./Notes/Note")}
    beats = {b.get("id"): b for b in root.findall("./Beats/Beat")}
    voices = {v.get("id"): v for v in root.findall("./Voices/Voice")}
    bars = {b.get("id"): b for b in root.findall("./Bars/Bar")}

    ordered: list[dict] = []
    for master_index, master in enumerate(root.findall("./MasterBars/MasterBar")):
        for bar_id in _ints(master.findtext("Bars")):
            bar = bars.get(str(bar_id))
            if bar is None:
                continue
            for voice_id in _ints(bar.findtext("Voices")):
                voice = voices.get(str(voice_id))
                if voice is None:
                    continue
                for beat_index, beat_id in enumerate(_ints(voice.findtext("Beats"))):
                    beat = beats.get(str(beat_id))
                    if beat is None:
                        continue
                    for note_id in _ints(beat.findtext("Notes")):
                        note = notes.get(str(note_id))
                        if note is None:
                            continue
                        props = _property_map(note)
                        if not {"String", "Fret", "Midi"} <= props.keys():
                            continue
                        raw_string = int(props["String"].findtext("String"))
                        fret = int(props["Fret"].findtext("Fret"))
                        pitch = int(props["Midi"].findtext("Number"))
                        project_string = 5 - raw_string
                        techniques = sorted(set(props) & TECHNIQUE_KEYS)
                        tie = note.find("Tie") is not None or "Tie" in props
                        ordered.append({
                            "gp_event_index": len(ordered), "gp_note_id": int(note_id),
                            "master_bar": master_index, "beat_index": beat_index,
                            "pitch": pitch, "gp_string": raw_string,
                            "string": project_string, "fret": fret, "tie": tie,
                            "techniques": techniques,
                        })
    return {"events": ordered, "tunings": tunings, "capos": capos}


def _vlq(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    while True:
        byte = data[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if byte < 0x80:
            return value, pos


def parse_midi(midi_bytes: bytes) -> list[dict]:
    """Return note events in seconds; channels are recorded only for audit."""
    if midi_bytes[:4] != b"MThd":
        raise ValueError("not a MIDI file")
    header_len = struct.unpack(">I", midi_bytes[4:8])[0]
    _fmt, ntracks, division = struct.unpack(">HHH", midi_bytes[8:14])
    if division & 0x8000:
        raise ValueError("SMPTE MIDI timing unsupported")
    pos = 8 + header_len
    raw_events = []
    tempos: list[tuple[int, int]] = [(0, 500_000)]
    for track_index in range(ntracks):
        if midi_bytes[pos:pos + 4] != b"MTrk":
            raise ValueError("missing MTrk")
        size = struct.unpack(">I", midi_bytes[pos + 4:pos + 8])[0]
        track = midi_bytes[pos + 8:pos + 8 + size]
        pos += 8 + size
        p = tick = 0
        running = None
        while p < len(track):
            delta, p = _vlq(track, p)
            tick += delta
            status = track[p]
            if status >= 0x80:
                p += 1
                if status < 0xF0:
                    running = status
            elif running is None:
                raise ValueError("running status without prior status")
            else:
                status = running
            if status == 0xFF:
                typ = track[p]; p += 1
                length, p = _vlq(track, p)
                payload = track[p:p + length]; p += length
                if typ == 0x51 and length == 3:
                    tempos.append((tick, int.from_bytes(payload, "big")))
                continue
            if status in (0xF0, 0xF7):
                length, p = _vlq(track, p); p += length
                continue
            kind, channel = status & 0xF0, status & 0x0F
            length = 1 if kind in (0xC0, 0xD0) else 2
            payload = track[p:p + length]; p += length
            if kind in (0x80, 0x90):
                pitch, velocity = payload
                is_on = kind == 0x90 and velocity > 0
                raw_events.append((tick, pitch, channel, velocity if is_on else 0, track_index))

    tempo_map = []
    # Stable tick-only ordering: a real tick-zero tempo must override the
    # default even when it is numerically smaller (i.e. faster than 120 BPM).
    for tick, tempo in sorted(tempos, key=lambda event: event[0]):
        if tempo_map and tempo_map[-1][0] == tick:
            tempo_map[-1] = (tick, tempo)
        else:
            tempo_map.append((tick, tempo))

    def seconds(tick: int) -> float:
        total = 0.0
        last_tick, tempo = tempo_map[0]
        for next_tick, next_tempo in tempo_map[1:]:
            if tick <= next_tick:
                break
            total += (next_tick - last_tick) * tempo / division / 1_000_000
            last_tick, tempo = next_tick, next_tempo
        return total + (tick - last_tick) * tempo / division / 1_000_000

    active: dict[tuple[int, int], list[int]] = defaultdict(list)
    notes = []
    for tick, pitch, channel, velocity, track_index in sorted(raw_events, key=lambda x: x[0]):
        key = (track_index, channel, pitch)
        if velocity:
            active[key].append(tick)
        elif active[key]:
            start = active[key].pop(0)
            notes.append({"midi_event_index": len(notes), "pitch": pitch,
                          "onset": seconds(start), "duration": seconds(tick) - seconds(start),
                          "beat_phase": (start / division) % 1.0,
                          "onset_quarters": start / division,
                          "duration_quarters": (tick - start) / division,
                          "track": track_index,
                          "channel": channel})
        else:
            raise ValueError(f"Orphan MIDI note-off: track={track_index}, pitch={pitch}, tick={tick}")
    if any(active.values()):
        raise ValueError("Unclosed MIDI notes")
    return sorted(notes, key=lambda n: (n["onset"], n["pitch"], n["midi_event_index"]))


def align_pitch_sequences(gp_events: list[dict], midi_events: list[dict]) -> dict:
    """Needleman-Wunsch alignment; only equal-pitch pairs become labelled events."""
    n, m = len(gp_events), len(midi_events)
    score = [[0] * (m + 1) for _ in range(n + 1)]
    trace = [[0] * (m + 1) for _ in range(n + 1)]  # 1 diagonal, 2 up, 3 left
    for i in range(1, n + 1): score[i][0], trace[i][0] = -i, 2
    for j in range(1, m + 1): score[0][j], trace[0][j] = -j, 3
    for i in range(1, n + 1):
        gp_pitch = gp_events[i - 1]["pitch"]
        for j in range(1, m + 1):
            diag = score[i - 1][j - 1] + (3 if gp_pitch == midi_events[j - 1]["pitch"] else -3)
            up, left = score[i - 1][j] - 1, score[i][j - 1] - 1
            best = max(diag, up, left)
            score[i][j] = best
            trace[i][j] = 1 if diag == best else (2 if up == best else 3)
    pairs, i, j = [], n, m
    while i or j:
        step = trace[i][j]
        if step == 1:
            if gp_events[i - 1]["pitch"] == midi_events[j - 1]["pitch"]:
                pairs.append((i - 1, j - 1))
            i -= 1; j -= 1
        elif step == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return {"pairs": pairs, "gp_count": n, "midi_count": m,
            "matched_count": len(pairs), "score": score[n][m]}


def adapt_item(gp_bytes: bytes, midi_bytes: bytes, item: str) -> dict:
    gp = parse_gpif(gp_bytes)
    midi = parse_midi(midi_bytes)
    alignment = align_pitch_sequences(gp["events"], midi)
    events = []
    for event_index, (gi, mi) in enumerate(alignment["pairs"]):
        ge, me = gp["events"][gi], midi[mi]
        reasons = []
        if not 0 <= ge["string"] < 6: reasons.append("invalid_string")
        if not 0 <= ge["fret"] <= 24: reasons.append("fret_outside_0_24")
        if 0 <= ge["string"] < 6 and OPEN_PITCH[ge["string"]] + ge["fret"] != ge["pitch"]:
            reasons.append("pitch_string_fret_inconsistent")
        if ge["tie"]: reasons.append("tie")
        if ge["techniques"]: reasons.append("technique:" + ",".join(ge["techniques"]))
        if me["duration"] <= 0: reasons.append("nonpositive_duration")
        events.append({"source": "goat", "item": item, "track_id": item,
                       "event_idx": event_index, "pitch": me["pitch"],
                       "onset": me["onset"], "duration": me["duration"],
                       "beat_phase": me["beat_phase"],
                       "string": ge["string"], "fret": ge["fret"],
                       "gp_event_index": gi, "midi_event_index": mi,
                       "midi_channel_audit_only": me["channel"],
                       "techniques": ge["techniques"], "tie": ge["tie"],
                       "core_eligible": not reasons, "exclusion_reasons": reasons})
    events.sort(key=lambda e: (e["onset"], e["pitch"], e["gp_event_index"]))
    group = -1
    group_start = None
    for index, event in enumerate(events):
        if group_start is None or event["onset"] - group_start > 0.030:
            group += 1
            group_start = event["onset"]
        event["event_idx"] = index
        event["chord_group"] = group
    sizes = defaultdict(int)
    for event in events: sizes[event["chord_group"]] += 1
    for event in events: event["chord_size"] = sizes[event["chord_group"]]
    return {"item": item, "tunings": gp["tunings"], "capos": gp["capos"],
            "alignment": alignment, "events": events}
