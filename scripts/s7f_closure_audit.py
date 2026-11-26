"""Stage 7-F end-to-end validation and closure audit.

This script does not tune or modify any model. It checks the frozen replay,
fresh WAV/MP3/M4A inference, input gates, exports, and UI render contracts.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import imageio_ffmpeg
import mido
import numpy as np
from PIL import Image
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from web import app  # noqa: E402
from web.audio_pipeline import Stage7AudioPipeline  # noqa: E402

OUT = ROOT / "outputs/stage7"
METHODS = ("transformer", "soft_dp_prior", "hard", "easy_play")
FROZEN_METHODS = METHODS[:3]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def export_readable(payload: dict) -> tuple[bool, dict]:
    details = {}
    for name, raw_path in payload["exports"].items():
        path = Path(raw_path)
        ok = path.is_file() and path.stat().st_size > 0
        try:
            if name == "json":
                load(path)
            elif name == "midi":
                mido.MidiFile(path)
            elif name.startswith("tab_"):
                with Image.open(path) as image:
                    image.verify()
            elif name.startswith("ascii_"):
                ok = ok and all(label + "|" in path.read_text(encoding="utf-8")
                                for label in ("e", "B", "G", "D", "A", "E"))
        except Exception:
            ok = False
        details[name] = ok
    return all(details.values()), details


def frozen_replay_checks() -> tuple[bool, list[dict]]:
    manifest = load(OUT / "demo_cases/manifest.json")
    full = {method: {seed: load(ROOT / "outputs/stage6/downstream_pred" /
            f"{method}_seed{seed}.json")["predictions"]
            for seed in (0, 1, 2)} for method in FROZEN_METHODS}
    records = []
    for case in manifest["cases"]:
        slug, track_id = case["slug"], case["track_id"]
        case_ok = True
        method_checks = {}
        for method in FROZEN_METHODS:
            packed = load(OUT / "demo_cases" / slug / f"{method}.json")
            indices = packed["original_event_indices"]
            seed_checks = {}
            for seed in (0, 1, 2):
                expected = [dict(full[method][seed][track_id][source_i], event_idx=clip_i)
                            for clip_i, source_i in enumerate(indices)]
                seed_checks[str(seed)] = packed["predictions_by_seed"][str(seed)] == expected
            method_checks[method] = all(seed_checks.values())
            case_ok = case_ok and method_checks[method]
        records.append({"slug": slug, "exact": case_ok, "methods": method_checks})
    return all(r["exact"] for r in records), records


def expect_decode_error(pipeline: Stage7AudioPipeline, path: Path,
                        needle: str | None = None) -> bool:
    try:
        pipeline._decode(path)
    except Exception as exc:
        return needle is None or needle.lower() in str(exc).lower()
    return False


def transcode(source: Path, destination: Path) -> None:
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-i",
               str(source), str(destination)]
    subprocess.run(command, check=True, capture_output=True, timeout=90)


def main() -> None:
    pipeline = Stage7AudioPipeline()
    audio_records = []
    gate_checks = {}
    with tempfile.TemporaryDirectory(prefix="stage7f_") as temporary:
        temp = Path(temporary)
        source = ROOT / "web/assets/demo_audio/prior_repair.wav"
        mp3, m4a = temp / "closure.mp3", temp / "closure.m4a"
        transcode(source, mp3)
        transcode(source, m4a)

        for kind, path in (("wav", source), ("mp3", mp3), ("m4a", m4a)):
            payload = pipeline.process(path, use_cache=False)
            export_ok, export_details = export_readable(payload)
            events = payload["events"]
            length_ok = all(len(payload["predictions"][m]) == len(events) for m in METHODS)
            legal = all(0 <= int(row["pred_string"]) < 6 and
                        0 <= int(row["pred_fret"]) <= 24
                        for method in METHODS for row in payload["predictions"][method])
            audio_records.append({"format": kind, "events": len(events),
                                  "all_four_lengths_match": length_ok,
                                  "all_positions_legal": legal,
                                  "exports_readable": export_ok,
                                  "export_checks": export_details,
                                  "runtime": payload["runtime"]})

        empty = temp / "empty.wav"
        empty.write_bytes(b"")
        corrupt = temp / "corrupt.mp3"
        corrupt.write_bytes(b"this is not an audio stream")
        overlong = temp / "overlong.wav"
        sf.write(overlong, np.zeros(61 * 8000, dtype=np.float32), 8000)
        unsupported = temp / "audio.flac"
        unsupported.write_bytes(b"not used")
        gate_checks = {
            "empty_rejected": expect_decode_error(pipeline, empty),
            "corrupt_rejected": expect_decode_error(pipeline, corrupt),
            "over_60_seconds_rejected": expect_decode_error(pipeline, overlong, "60s limit"),
            "unsupported_extension_rejected": expect_decode_error(pipeline, unsupported, "only wav"),
        }

    replay_ok, replay_records = frozen_replay_checks()
    tests = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"],
                           cwd=ROOT, capture_output=True, text=True, timeout=180)
    test_summary = (tests.stdout + tests.stderr).strip().splitlines()
    test_ok = tests.returncode == 0 and any("305 passed" in line for line in test_summary)
    ui_records = []
    for slug in ("solo_success", "prior_repair", "honest_failure"):
        audio_path, payload = app.load_case(slug)
        methods = {}
        for label, method in app.METHODS.items():
            rendered = app.render(payload, label)
            playback = rendered[6]
            methods[method] = (len(rendered[3]) == len(payload["events"]) and
                               "<audio" in playback and "<svg" in playback and
                               "data-notes=" in playback)
        ui_records.append({"slug": slug, "audio_readable": sf.info(audio_path).frames > 0,
                           "four_method_render": all(methods.values()), "methods": methods})

    inherited = {
        "s7a": load(OUT / "s7a_gate.json").get("status") == "PASS",
        "s7b": load(OUT / "deployment_ensemble/validation.json").get("status") == "PASS",
        "s7c": load(OUT / "s7c_smoke.json").get("status") == "PASS",
        "s7d": load(OUT / "demo_cases/manifest.json").get("status") == "PASS",
        "s7e": load(OUT / "s7e_ui_smoke.json").get("status") == "PASS",
        "easy_play": load(OUT / "easy_play_validation.json").get("status") == "PASS",
        "real_browser": load(OUT / "browser_validation.json").get("status") == "PASS",
    }
    checks = {
        "prior_stages_pass": all(inherited.values()),
        "wav_mp3_m4a_end_to_end": len(audio_records) == 3 and
            all(r["events"] > 0 and r["all_four_lengths_match"] and
                r["all_positions_legal"] and r["exports_readable"] for r in audio_records),
        "invalid_inputs_rejected": all(gate_checks.values()),
        "frozen_replay_exact": replay_ok,
        "three_formal_cases_render_all_methods": all(r["audio_readable"] and
                                                     r["four_method_render"] for r in ui_records),
        "playback_contract_present": "currentTime" in app.PLAYBACK_JS and
                                     "requestAnimationFrame" in app.PLAYBACK_JS and
                                     "seeking" in app.PLAYBACK_JS,
        "project_test_suite_305_passed": test_ok,
        "existing_visual_evidence_present": all((OUT / name).is_file() for name in
            ("ui_home.png", "ui_visual_fix.png", "playback_new.png", "playback_fixture.html")),
        "real_browser_validation_passed": inherited["real_browser"],
    }
    audit = {
        "stage": "S7-F", "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks, "inherited_gates": inherited,
        "audio_formats": audio_records, "invalid_inputs": gate_checks,
        "frozen_replay": replay_records, "formal_case_replay": ui_records,
        "test_suite": {"command": "python -m pytest tests -q",
                       "returncode": tests.returncode,
                       "summary": test_summary[-2:]},
        "scope": {
            "deployment_uploads": "fixed five-fold seed-0 ensemble; no held-out score claimed",
            "evaluation_replay": "exactly traced to Stage 6 frozen outer-fold predictions",
            "easy_play": "deployment-only heuristic; no claim of globally easiest fingering",
        },
    }
    (OUT / "closure_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if audit["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
