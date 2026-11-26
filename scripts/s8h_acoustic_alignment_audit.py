"""Prediction-independent waveform audit of EGSet12 annotation onsets.

This is an acoustic screening aid, not a human certification of note identity.
Selection and signal settings are fixed in code and do not use model outputs.
"""
from __future__ import annotations

from collections import defaultdict
from io import BytesIO
from pathlib import Path
import hashlib
import json
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
TRUTH = ROOT / "data/processed/stage8/egset12_events_feature_ready_v3.jsonl"
AUDIO = ROOT / "data/raw/stage8/egset12"
OUT = ROOT / "outputs/stage8/experiments/acoustic_alignment_audit_v1"
GOAT_MANIFEST = ROOT / "data/processed/stage8/goat/test_population_v4_frozen.json"
GOAT_EVENTS = ROOT / "data/processed/stage8/goat/events_primary_v4_locked.jsonl"
GOAT_ARCHIVE = ROOT / "data/raw/stage8/GOAT.zip"
WINDOW_MS = 20
HOP_MS = 5
SEARCH_MS = 80
SAMPLES_PER_TRACK = 3


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def choose_onsets(events: list[dict], duration: float) -> list[float]:
    unique = sorted({round(float(e["onset"]), 6) for e in events
                     if 0.25 <= float(e["onset"]) <= duration - 0.25})
    isolated = []
    for i, onset in enumerate(unique):
        prev = onset - unique[i - 1] if i else 1.0
        nxt = unique[i + 1] - onset if i + 1 < len(unique) else 1.0
        if prev >= 0.14 and nxt >= 0.14:
            isolated.append(onset)
    pool = isolated if len(isolated) >= SAMPLES_PER_TRACK else unique
    if not pool:
        return []
    indices = np.linspace(0, len(pool) - 1, min(SAMPLES_PER_TRACK, len(pool)))
    return [pool[int(round(i))] for i in indices]


def local_envelope(audio: np.ndarray, sr: int, onset: float):
    start = max(0, int((onset - 0.16) * sr))
    stop = min(len(audio), int((onset + 0.16) * sr))
    segment = audio[start:stop]
    win = max(1, round(sr * WINDOW_MS / 1000))
    hop = max(1, round(sr * HOP_MS / 1000))
    centers = np.arange(win // 2, len(segment) - win // 2, hop)
    if len(centers) < 3:
        return np.array([]), np.array([]), None
    rms = np.array([np.sqrt(np.mean(segment[c - win // 2:c + win // 2] ** 2))
                    for c in centers])
    times = (start + centers) / sr - onset
    rise = np.diff(rms, prepend=rms[0])
    local = np.where((times >= -SEARCH_MS / 1000) &
                     (times <= SEARCH_MS / 1000))[0]
    peak = int(local[np.argmax(rise[local])]) if len(local) else None
    return times, rms, peak


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    events_by_track = defaultdict(list)
    for line in TRUTH.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        events_by_track[event["track_id"]].append(event)
    assert sorted(events_by_track) == [f"{i:02d}" for i in range(1, 13)]

    fig, axes = plt.subplots(12, 3, figsize=(11, 20), sharex=True)
    rows = []
    audio_hashes = {}
    for row_index, track in enumerate(sorted(events_by_track)):
        path = AUDIO / f"{track}.wav"
        audio_hashes[track] = sha256(path)
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        duration = len(mono) / sr
        selected = choose_onsets(events_by_track[track], duration)
        assert len(selected) == SAMPLES_PER_TRACK, track
        for col_index, onset in enumerate(selected):
            times, rms, peak = local_envelope(mono, sr, onset)
            assert peak is not None
            offset_ms = float(times[peak] * 1000)
            pre = rms[(times >= -0.10) & (times <= -0.02)]
            post = rms[(times >= 0.02) & (times <= 0.10)]
            energy_ratio = float((post.mean() + 1e-8) / (pre.mean() + 1e-8))
            rows.append({"track": track, "annotated_onset_sec": onset,
                         "strongest_local_rms_rise_offset_ms": round(offset_ms, 2),
                         "post_to_pre_rms_ratio": round(energy_ratio, 4),
                         "screen_only": True})
            ax = axes[row_index, col_index]
            ax.plot(times * 1000, rms, lw=0.9, color="#263B59")
            ax.axvline(0, color="#B91C1C", lw=0.8)
            ax.axvline(offset_ms, color="#0F766E", lw=0.8, ls="--")
            ax.set_title(f"{track}  t={onset:.2f}s  rise={offset_ms:+.0f}ms", fontsize=8)
            ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("ms from annotated onset", fontsize=8)
    fig.suptitle("EGSet12 onset waveform screening  red annotation  green local RMS rise",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(OUT / "onset_contact_sheet.png", dpi=180)
    plt.close(fig)

    abs_offsets = np.abs([r["strongest_local_rms_rise_offset_ms"] for r in rows])
    result = {
        "status": "SCREENING_ONLY_NOT_ACOUSTIC_CERTIFICATION",
        "selection": "Three deterministic, preferably isolated onsets at beginning/middle/end of each track",
        "tracks": 12, "sampled_onsets": len(rows),
        "signal": f"mono mean; {WINDOW_MS} ms RMS window; {HOP_MS} ms hop; strongest rise within +/-{SEARCH_MS} ms",
        "median_absolute_rise_offset_ms": round(float(np.median(abs_offsets)), 2),
        "within_50ms_count": int(np.count_nonzero(abs_offsets <= 50)),
        "caveat": "The strongest energy rise need not be the target note onset, especially under overlap; human pitch-aware review is still required.",
        "model_outputs_used": False, "time_shift_applied": False,
        "truth_sha256": sha256(TRUTH), "audio_sha256": audio_hashes,
        "samples": rows,
    }
    (OUT / "screening.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"screened {len(rows)} annotated onsets; median |RMS rise offset| {result['median_absolute_rise_offset_ms']} ms")

    manifest = json.loads(GOAT_MANIFEST.read_text(encoding="utf-8"))
    by_player = defaultdict(list)
    for item in manifest["items"]:
        if item["primary_included"]:
            by_player[item["player"]].append(item["item"])
    selected_items = {player: sorted(items)[len(items) // 2]
                      for player, items in sorted(by_player.items())}
    goat_events = defaultdict(list)
    for line in GOAT_EVENTS.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["track_id"] in selected_items.values():
            goat_events[event["track_id"]].append(event)
    fig, axes = plt.subplots(len(selected_items), 3, figsize=(11, 6))
    goat_rows = []
    goat_audio_hashes = {}
    with zipfile.ZipFile(GOAT_ARCHIVE) as archive:
        for row_index, (player, item) in enumerate(selected_items.items()):
            member = f"GOAT/data/{item}/{item}.wav"
            data = archive.read(member)
            goat_audio_hashes[item] = hashlib.sha256(data).hexdigest()
            audio, sr = sf.read(BytesIO(data), dtype="float32", always_2d=True)
            mono = audio.mean(axis=1)
            onsets = choose_onsets(goat_events[item], len(mono) / sr)
            assert len(onsets) == SAMPLES_PER_TRACK, item
            for col_index, onset in enumerate(onsets):
                times, rms, peak = local_envelope(mono, sr, onset)
                assert peak is not None
                offset_ms = float(times[peak] * 1000)
                goat_rows.append({"player": player, "track": item,
                                  "annotated_onset_sec": onset,
                                  "strongest_local_rms_rise_offset_ms": round(offset_ms, 2),
                                  "screen_only": True})
                ax = axes[row_index, col_index]
                ax.plot(times * 1000, rms, lw=0.9, color="#263B59")
                ax.axvline(0, color="#B91C1C", lw=0.8)
                ax.axvline(offset_ms, color="#0F766E", lw=0.8, ls="--")
                ax.set_title(f"{player} {item} t={onset:.2f}s rise={offset_ms:+.0f}ms", fontsize=8)
                ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("ms from annotated onset", fontsize=8)
    fig.suptitle("GOAT onset waveform screening  red annotation  green local RMS rise", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "goat_onset_contact_sheet.png", dpi=180)
    plt.close(fig)
    goat_offsets = np.abs([r["strongest_local_rms_rise_offset_ms"] for r in goat_rows])
    goat_result = {
        "status": "SCREENING_ONLY_NOT_ACOUSTIC_CERTIFICATION",
        "selection": "Lexicographic middle primary item for each performer; three deterministic isolated onsets per item",
        "selected_items": selected_items, "sampled_onsets": len(goat_rows),
        "median_absolute_rise_offset_ms": round(float(np.median(goat_offsets)), 2),
        "within_50ms_count": int(np.count_nonzero(goat_offsets <= 50)),
        "model_outputs_used": False, "time_shift_applied": False,
        "manifest_sha256": sha256(GOAT_MANIFEST), "events_sha256": sha256(GOAT_EVENTS),
        "archive_member_audio_sha256": goat_audio_hashes,
        "caveat": "Three tracks cannot certify 76 works; local energy rise cannot validate each pitch or polyphonic onset.",
        "samples": goat_rows,
    }
    (OUT / "goat_screening.json").write_text(json.dumps(goat_result, indent=2) + "\n", encoding="utf-8")
    print(f"screened {len(goat_rows)} GOAT onsets across {len(selected_items)} players; median |RMS rise offset| {goat_result['median_absolute_rise_offset_ms']} ms")


if __name__ == "__main__":
    main()
