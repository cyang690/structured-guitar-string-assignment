"""Stage 7-A dependency, provenance and frozen replay gate."""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from web.pipeline import canonical_prediction, evaluation_replay  # noqa: E402

OUT = ROOT / "outputs/stage7"
REQUIRED_MODULES = ("torch", "gradio", "librosa", "soundfile", "mido",
                    "matplotlib", "PIL", "pandas", "pyarrow")
TRACKS = ("00_BN1-129-Eb_solo", "00_BN1-129-Eb_comp")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def frozen_paths() -> list[Path]:
    paths = [ROOT / p for p in (
        "checkpoints/guitar-gaps.pth",
        "data/processed/splits_song_v2.json",
        "outputs/stage5_5/song_dp_weights_by_fold.json",
        "outputs/stage5_5/song_soft_selected_params.json",
        "outputs/stage6/smoke_test.json",
        "outputs/stage6/gaps_inference_protocol.json",
        "outputs/stage6/closure_audit.json",
        "outputs/stage6_5/closure_audit.json",
        "outputs/stage6_5_i/closure_audit.json",
        "outputs/stage6/cases/case_manifest.json",
        "outputs/stage6_5_i/cases/case_manifest.json",
    )]
    paths += sorted((ROOT / "checkpoints/stage5_5").glob("song_*_fold*_seed*.pt"))
    paths += sorted((ROOT / "outputs/stage6/smoke_audio").glob("*.wav"))
    return paths


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    created = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    deps = {}
    for name in REQUIRED_MODULES:
        available = importlib.util.find_spec(name) is not None
        version = None
        if available:
            distribution = "Pillow" if name == "PIL" else name
            try:
                version = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                pass
        deps[name] = {"available": available, "version": version}

    files = frozen_paths()
    missing = [str(p.relative_to(ROOT)) for p in files if not p.is_file()]
    manifest = [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size,
                 "sha256": sha(p)} for p in files if p.is_file()]
    write_json(OUT / "input_manifest.json", {"created": created, "files": manifest})

    audio_checks = []
    for track in TRACKS:
        path = ROOT / "outputs/stage6/smoke_audio" / f"{track}_mic.wav"
        info = sf.info(path)
        audio_checks.append({"track_id": track, "path": path.relative_to(ROOT).as_posix(),
                             "samplerate": info.samplerate, "channels": info.channels,
                             "duration_sec": info.duration, "readable": info.frames > 0})

    replay = []
    replay_ok = True
    for track in TRACKS:
        first = evaluation_replay(track, seed=0)
        second = evaluation_replay(track, seed=0)
        repeat_exact = canonical_prediction(first) == canonical_prediction(second)
        stage6_exact = True
        for method in ("transformer", "soft_dp_prior", "hard"):
            frozen = json.loads((ROOT / "outputs/stage6/downstream_pred" /
                                 f"{method}_seed0.json").read_text(encoding="utf-8"))
            expected = frozen["predictions"][track]
            stage6_exact &= first["predictions"][method] == expected
        legal = all(all(-1 <= p["pred_string"] <= 5 and p["pred_fret"] >= -1
                        for p in first["predictions"][method])
                    for method in ("transformer", "soft_dp_prior", "hard"))
        replay_ok &= repeat_exact and stage6_exact and legal
        replay.append({"track_id": track, "fold": first["fold"],
                       "event_count": first["event_count"],
                       "repeat_exact": repeat_exact,
                       "stage6_exact": stage6_exact,
                       "legal_schema": legal,
                       "canonical_sha256": hashlib.sha256(
                           canonical_prediction(first).encode("utf-8")).hexdigest()})

    smoke = json.loads((ROOT / "outputs/stage6/smoke_test.json").read_text(encoding="utf-8"))
    drift = [row["path"] for row in manifest
             if sha(ROOT / row["path"]) != row["sha256"]]
    checks = {
        "frozen_inputs_present": not missing,
        "frozen_inputs_unchanged_after_replay": not drift,
        "dependencies_available": all(v["available"] for v in deps.values()),
        "smoke_audio_readable": all(x["readable"] for x in audio_checks),
        "stage6_gaps_repeatability_inherited": smoke.get("full_gate_pass") is True,
        "downstream_repeat_exact": all(x["repeat_exact"] for x in replay),
        "stage6_replay_exact": all(x["stage6_exact"] for x in replay),
        "prediction_schema_legal": all(x["legal_schema"] for x in replay),
    }
    status = "PASS" if all(checks.values()) else "BLOCKED"
    protocol = {
        "stage": "S7-A", "created": created,
        "status": status,
        "scope": "input/dependency gate and frozen evaluation replay; no deployment training",
        "audio": {"accepted": ["wav", "mp3"], "recommended_seconds": [5, 30],
                  "hard_limit_seconds": 60, "gaps_sample_rate": 16000,
                  "mono": "mean channels", "resampler": "soxr_hq"},
        "model_routes": {
            "evaluation_replay": "outer-test fold checkpoint and fold-local frozen DP config",
            "deployment_upload": "disabled until S7-B frozen 5-fold seed-0 ensemble exists",
        },
        "default_method": "soft_dp_prior",
        "alternatives": ["transformer", "hard"],
        "truth_assisted_stage65_conditions_allowed": False,
        "test_tuning_allowed": False,
    }
    write_json(OUT / "protocol.json", protocol)
    result = {"stage": "S7-A", "status": status, "checks": checks,
              "missing_inputs": missing, "input_drift": drift, "dependencies": deps,
              "environment": {"python": sys.version, "executable": sys.executable,
                              "platform": platform.platform()},
              "audio_checks": audio_checks, "replay": replay,
              "next_step": "S7-B" if status == "PASS" else "resolve failed gates"}
    write_json(OUT / "s7a_gate.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
