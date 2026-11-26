"""Stage 7 MIDI, JSON and tablature image exports."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mido

from web.tab_layout import tab_cells

STRING_LABELS = ("e", "B", "G", "D", "A", "E")


def export_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    return path


def export_midi(path: Path, events: list[dict], tempo: int = 500_000) -> Path:
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    messages = []
    for event in events:
        onset = float(event["onset"])
        offset = onset + float(event["duration"])
        pitch = int(event["pitch"])
        messages.append((onset, 1, mido.Message("note_on", note=pitch, velocity=80)))
        messages.append((offset, 0, mido.Message("note_off", note=pitch, velocity=0)))
    messages.sort(key=lambda x: (x[0], x[1], x[2].note))
    last_tick = 0
    for seconds, _, message in messages:
        tick = round(mido.second2tick(seconds, midi.ticks_per_beat, tempo))
        message.time = max(0, tick - last_tick)
        track.append(message)
        last_tick = tick
    midi.save(path)
    return path


def export_tab_png(path: Path, events: list[dict], predictions: list[dict],
                   method: str) -> Path:
    group_keys = []
    for i, event in enumerate(events):
        key = int(event.get("chord_group", i))
        if key not in group_keys:
            group_keys.append(key)
    group_x = {key: i for i, key in enumerate(group_keys)}
    group_onsets = {}
    for i, event in enumerate(events):
        key = int(event.get("chord_group", i))
        group_onsets[key] = min(group_onsets.get(key, float("inf")), float(event["onset"]))
    n_groups = max(1, len(group_keys))
    width = min(28, max(10, n_groups * 0.38))
    fig, ax = plt.subplots(figsize=(width, 4.5))
    for x in range(n_groups):
        if x % 2 == 0:
            ax.axvspan(x - .46, x + .46, color="#F4F1FF", alpha=.55, zorder=0)
        ax.axvline(x, color="#D9DCE5", linewidth=.45, zorder=1)
    for string in range(6):
        y = 5 - string
        ax.hlines(y, -.5, n_groups - .5, color="#667085", linewidth=1, zorder=2)
        ax.text(-.62, y, str(string + 1), ha="right", va="center",
                fontsize=10, fontweight="bold")
    for cell in tab_cells(events, predictions):
        x = group_x[cell["group"]]
        ax.text(x, 5 - cell["string"], cell["label"], ha="center", va="center", fontsize=8,
                color="white", bbox={"boxstyle": "round,pad=0.15",
                                      "fc": "#9E3D50" if cell["conflict"] else "#7F56D9",
                                      "ec": "#FF9F9F" if cell["conflict"] else "none", "alpha": .95}, zorder=3)
    tick_step = max(1, (n_groups + 11) // 12)
    ticks = list(range(0, n_groups, tick_step))
    ax.set_xticks(ticks, [f'{group_onsets[group_keys[x]]:.2f}' for x in ticks])
    ax.set_xlim(-.72, n_groups - .5)
    ax.set_ylim(-.7, 5.7)
    ax.set_xlabel("Chord/event groups in chronological order (labels: seconds)\n"
                  "Red cells with / preserve multiple notes assigned to one string (a conflict).")
    ax.set_yticks([])
    display_method = {"soft_dp_prior": "Soft DP", "transformer": "Transformer",
                      "hard": "Hard constraint", "easy_play": "Easy Play"}.get(method, method)
    ax.set_title(f"Guitar tablature · {display_method}")
    ax.spines[["left", "right", "top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def export_ascii_tab(path: Path, events: list[dict], predictions: list[dict],
                     columns_per_line: int = 24) -> Path:
    """Write a compact chronological ASCII TAB; simultaneous events share a column."""
    groups: dict[int, list[tuple[dict, dict]]] = {}
    for event, pred in zip(events, predictions):
        groups.setdefault(int(event.get("chord_group", len(groups))), []).append((event, pred))
    ordered = sorted(groups.values(), key=lambda rows: min(float(x[0]["onset"]) for x in rows))
    blocks = []
    for start in range(0, len(ordered), columns_per_line):
        chunk = ordered[start:start + columns_per_line]
        lines = [[] for _ in range(6)]
        for rows in chunk:
            cell = {}
            for _, pred in rows:
                string = int(pred["pred_string"])
                if string in range(6):
                    cell.setdefault(string, []).append(str(int(pred["pred_fret"])))
            cell = {string: "/".join(frets) for string, frets in cell.items()}
            width = max(3, max((len(x) for x in cell.values()), default=1) + 1)
            for string in range(6):
                lines[string].append(cell.get(string, "-").center(width, "-"))
        blocks.append("\n".join(f"{STRING_LABELS[s]}|{''.join(lines[s])}|" for s in range(6)))
    note = "\n# / marks multiple simultaneous notes predicted on one string (a conflict).\n" if any(
        cell["conflict"] for cell in tab_cells(events, predictions)) else "\n"
    path.write_text("\n\n".join(blocks) + note, encoding="utf-8")
    return path
