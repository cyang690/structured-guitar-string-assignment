"""Fresh-audio Stage 7 pipeline with deterministic cache and exports."""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "tmp/numba_stage7"))

import librosa
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from hf_midi_transcription import MidiTranscriptionModel  # noqa: E402
from scripts.s6a_smoke_audit import validate_events  # noqa: E402
from scripts.s6b_run_gaps import trim_and_reprocess  # noqa: E402
from s6e_downstream_eval import convert_gaps_to_downstream  # noqa: E402
from web.export import export_ascii_tab, export_json, export_midi, export_tab_png  # noqa: E402
from web.model_registry import DeploymentEnsemble, file_sha256  # noqa: E402

CACHE_ROOT = ROOT / "outputs/stage7/cache"
MAX_SECONDS = 60.0
TARGET_SR = 16_000


class Stage7AudioPipeline:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.ensemble: DeploymentEnsemble | None = None
        self.gaps = None
        self.protocol_hash = self._protocol_hash()

    def _protocol_hash(self) -> str:
        parts = [file_sha256(ROOT / "checkpoints/guitar-gaps.pth")]
        parts += [file_sha256(ROOT / "checkpoints/stage5_5" /
                             f"song_transformer_fold{k}_seed0.pt") for k in range(5)]
        for path in (ROOT / "outputs/stage5_5/song_dp_weights_by_fold.json",
                     ROOT / "outputs/stage5_5/song_soft_selected_params.json",
                     ROOT / "web/audio_pipeline.py", ROOT / "web/model_registry.py",
                     ROOT / "web/easy_play.py", ROOT / "web/export.py",
                     ROOT / "scripts/s6b_run_gaps.py"):
            parts.append(file_sha256(path))
        return hashlib.sha256("|".join(parts).encode()).hexdigest()

    def _load_models(self) -> None:
        if self.gaps is None:
            self.gaps = MidiTranscriptionModel(
                instrument="guitar", checkpoint_path=str(ROOT / "checkpoints/guitar-gaps.pth"),
                device=self.device, batch_size=8)
        if self.ensemble is None:
            self.ensemble = DeploymentEnsemble(self.device)

    @staticmethod
    def _decode(path: Path) -> tuple[np.ndarray, int, int, float]:
        if path.suffix.lower() not in {".wav", ".mp3", ".m4a"}:
            raise ValueError("Only WAV, MP3 and M4A files are supported")
        decode_path = path
        converted_path = None
        if path.suffix.lower() == ".m4a":
            try:
                import imageio_ffmpeg
            except ImportError as exc:
                raise ValueError("M4A decoding support is unavailable") from exc
            handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            handle.close()
            converted_path = Path(handle.name)
            command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y",
                       "-i", str(path), "-vn", "-acodec", "pcm_f32le", str(converted_path)]
            try:
                subprocess.run(command, check=True, capture_output=True, timeout=90)
                decode_path = converted_path
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                converted_path.unlink(missing_ok=True)
                raise ValueError("M4A file could not be decoded") from exc
        try:
            audio, sr = sf.read(decode_path, dtype="float32", always_2d=True)
            channels = audio.shape[1]
            mono = audio.mean(axis=1)
        except Exception:
            mono, sr = librosa.load(decode_path, sr=None, mono=True)
            channels = 1
        finally:
            if converted_path is not None:
                converted_path.unlink(missing_ok=True)
        if not len(mono) or not np.isfinite(mono).all():
            raise ValueError("Audio is empty or contains invalid samples")
        duration = len(mono) / sr
        if duration > MAX_SECONDS + 1e-6:
            raise ValueError(f"Audio duration {duration:.2f}s exceeds the 60s limit")
        if duration < .1:
            raise ValueError("Audio is too short")
        return mono.astype(np.float32), int(sr), int(channels), float(duration)

    def _gaps_events(self, audio: np.ndarray, original_sr: int,
                     duration: float, audio_id: str) -> tuple[list[dict], float]:
        resampled = librosa.resample(audio, orig_sr=original_sr, target_sr=TARGET_SR,
                                     res_type="soxr_hq")
        trans = self.gaps.transcriptor
        if self.device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            result = trans.transcribe(resampled, None)
        result = trim_and_reprocess(trans, result, len(resampled), TARGET_SR)
        if self.device == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        onset_output = result["output_dict"]["reg_onset_output"]
        events = []
        for raw_index, event in enumerate(result["est_note_events"]):
            pitch = int(event["midi_note"])
            onset = float(event["onset_time"])
            frame = int(np.clip(round(onset * trans.frames_per_second),
                                0, len(onset_output) - 1))
            offset = min(float(event["offset_time"]), duration)
            offset = max(offset, min(duration, onset + 1e-6))
            events.append({"track_id": audio_id,
                           "event_id": f"{audio_id}:gaps:{raw_index:06d}",
                           "raw_index": raw_index, "pitch": pitch,
                           "onset_sec": onset, "offset_sec": offset,
                           "confidence": float(onset_output[frame, pitch - 21])})
        events.sort(key=lambda e: (e["onset_sec"], e["pitch"], e["offset_sec"],
                                   e["raw_index"]))
        check = validate_events(events)
        if not check["pass"]:
            raise RuntimeError(f"GAPS event validation failed: {check}")
        return events, seconds

    def process(self, audio_path: str | Path, use_cache: bool = True) -> dict:
        path = Path(audio_path)
        blob = path.read_bytes()
        audio_hash = hashlib.sha256(blob).hexdigest()
        cache_key = hashlib.sha256(f"{audio_hash}|{self.protocol_hash}".encode()).hexdigest()
        out = CACHE_ROOT / cache_key
        result_path = out / "result.json"
        if use_cache and result_path.is_file():
            cached = json.loads(result_path.read_text(encoding="utf-8"))
            cached["runtime"]["cache_hit"] = True
            return cached

        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        audio, sr, channels, duration = self._decode(path)
        self._load_models()
        out.mkdir(parents=True, exist_ok=True)
        gaps, gaps_seconds = self._gaps_events(audio, sr, duration, cache_key[:12])
        downstream = convert_gaps_to_downstream(gaps)
        started = time.perf_counter()
        predictions = self.ensemble.predict(downstream)
        downstream_seconds = time.perf_counter() - started
        payload = {
            "schema_version": "stage7-v1", "audio_sha256": audio_hash,
            "protocol_sha256": self.protocol_hash, "source_name": path.name,
            "audio": {"duration_sec": duration, "original_sr": sr,
                      "channels": channels, "gaps_sample_rate": TARGET_SR},
            "events": downstream,
            "predictions": {m: predictions[m] for m in
                            ("transformer", "soft_dp_prior", "hard", "easy_play")},
            "probabilities": predictions["probabilities"],
            "ensemble": predictions["metadata"],
            "runtime": {"cache_hit": False, "gaps_seconds": gaps_seconds,
                        "downstream_seconds": downstream_seconds},
            "limitations": ["standard tuning assumed", "no held-out score for this upload",
                            "accuracy depends on upstream note detection and recording domain"],
        }
        export_json(result_path, payload)
        export_midi(out / "detected.mid", downstream)
        for method in ("transformer", "soft_dp_prior", "hard", "easy_play"):
            export_tab_png(out / f"tab_{method}.png", downstream,
                           payload["predictions"][method], method)
            export_ascii_tab(out / f"tab_{method}.txt", downstream,
                             payload["predictions"][method])
        payload["exports"] = {"json": str(result_path),
                              "midi": str(out / "detected.mid"),
                              **{f"tab_{m}": str(out / f"tab_{m}.png") for m in
                                 ("transformer", "soft_dp_prior", "hard", "easy_play")},
                              **{f"ascii_{m}": str(out / f"tab_{m}.txt") for m in
                                 ("transformer", "soft_dp_prior", "hard", "easy_play")}}
        export_json(result_path, payload)
        return payload
