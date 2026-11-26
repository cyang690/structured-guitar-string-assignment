"""Stage 6A: read-only input snapshot and repeated local GAPS smoke inference."""
from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import traceback
import ctypes
from ctypes import wintypes
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/stage6'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('NUMBA_CACHE_DIR', str(ROOT / 'tmp/numba_stage6'))
sys.path.insert(0, str(ROOT))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                               default=lambda x: x.item()) + '\n', encoding='utf-8')
    temp.replace(path)


def validate_events(events):
    """Empty is a valid full-run prediction, but cannot pass the smoke gate."""
    import math
    keys = []
    errors = []
    for i, e in enumerate(events):
        values = [e['pitch'], e['onset_sec'], e['offset_sec'], e['confidence']]
        if not all(math.isfinite(v) for v in values):
            errors.append([i, 'nonfinite'])
        if not (isinstance(e['pitch'], int) and 0 <= e['pitch'] <= 127):
            errors.append([i, 'invalid_pitch'])
        if not (0 <= e['onset_sec'] < e['offset_sec']):
            errors.append([i, 'invalid_time'])
        if not 0 <= e['confidence'] <= 1:
            errors.append([i, 'invalid_confidence'])
        keys.append((e['onset_sec'], e['pitch'], e['offset_sec']))
    return {'pass': not errors and len(keys) == len(set(keys)) and keys == sorted(keys),
            'empty': not events, 'errors': errors,
            'duplicates': len(keys) - len(set(keys)), 'sorted': keys == sorted(keys)}


def peak_working_set():
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ['PeakWorkingSetSize', 'WorkingSetSize',
            'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
            'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage']]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    api = ctypes.WinDLL('psapi', use_last_error=True)
    api.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not api.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.PeakWorkingSetSize


def main():
    import numpy as np
    import torch
    import librosa
    import soundfile as sf
    import pyarrow.parquet as pq
    import piano_transcription_inference as pti
    from hf_midi_transcription import MidiTranscriptionModel

    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    shards = sorted((ROOT / 'data/raw/guitarset_parquet').glob('*.parquet'))
    paths = list(shards) + [ROOT / 'checkpoints/guitar-gaps.pth']
    for scope in ['data/processed', 'outputs/stage3', 'outputs/stage4', 'outputs/stage5',
                  'outputs/stage5_5', 'checkpoints/stage4', 'checkpoints/stage5',
                  'checkpoints/stage5_5']:
        paths.extend(p for p in (ROOT / scope).rglob('*') if p.is_file())
    paths.extend((ROOT / 'external/hf_midi_transcription/hf_midi_transcription').glob('*.py'))
    paths += [ROOT / 'external/hf_midi_transcription/instruments.json',
              ROOT / 'external/hf_midi_transcription/pyproject.toml']
    paths.extend(Path(pti.__file__).parent.glob('*.py'))
    paths.extend((ROOT / 'src').rglob('*.py'))
    paths += [Path(__file__)]
    entries = []
    for p in sorted(set(paths)):
        name = p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)
        entries.append({'path': name, 'bytes': p.stat().st_size, 'sha256': digest(p)})
    write_json(OUT / 'input_manifest.json', {'created': stamp, 'files': entries})
    print(f'Hashed {len(entries)} inputs', flush=True)

    packages = {d.metadata['Name']: d.version for d in importlib.metadata.distributions()
                if d.metadata.get('Name')}
    gpu = torch.cuda.is_available()
    env = {'created': stamp, 'executable': sys.executable, 'python': sys.version,
           'platform': platform.platform(), 'packages': packages, 'torch_cuda': torch.version.cuda,
           'cudnn': torch.backends.cudnn.version(), 'cuda_available': gpu,
           'device': torch.cuda.get_device_name(0) if gpu else 'cpu',
           'gpu_total_bytes': torch.cuda.get_device_properties(0).total_memory if gpu else None,
           'nvidia_smi': subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout}
    write_json(OUT / 'environment.json', env)
    rows = []
    for shard in shards:
        for row in pq.ParquetFile(shard).read(columns=['track_id', 'mode', 'audio_mic.path',
                                                'audio_mix.path']).to_pylist():
            row['shard'] = shard.relative_to(ROOT).as_posix()
            rows.append(row)
    truth_counts = Counter(json.loads(line)['track_id'] for line in
                           (ROOT / 'data/processed/events_all.jsonl').read_text().splitlines())
    split = json.loads((ROOT / 'data/processed/splits_song_v2.json').read_text())
    fold_by_track = {}
    for fold in split['folds']:
        for tid in fold['test_tracks']:
            assert tid not in fold_by_track
            fold_by_track[tid] = fold['fold']
    assert len(rows) == len({r['track_id'] for r in rows}) == 360
    assert set(truth_counts) == set(fold_by_track) == {r['track_id'] for r in rows}
    assert all(r['track_id'].endswith('_' + r['mode']) for r in rows)
    assert all(r[field]['path'] == r['track_id'] + suffix for r in rows
               for field, suffix in [('audio_mic', '_mic.wav'), ('audio_mix', '_mix.wav')])
    chosen = [min((r for r in rows if r['mode'] == m), key=lambda r: r['track_id'])
              for m in ['solo', 'comp']]
    protocol = {
        'created_before_inference': stamp, 'stage': 'S6-A', 'seed': 0,
        'checkpoint': 'checkpoints/guitar-gaps.pth', 'device': 'cuda' if gpu else 'cpu',
        'audio_field': 'audio_mic', 'condition_field': 'mode',
        'condition_counts': dict(Counter(r['mode'] for r in rows)),
        'audio_semantics': {'audio_mic': 'reference microphone',
                            'audio_mix': 'mono downmix of hexaphonic pickup; not comp condition'},
        'sources': ['https://guitarset.weebly.com/',
                    'https://mirdata.readthedocs.io/en/stable/_modules/mirdata/datasets/guitarset.html'],
        'manual_listening': {'status': 'pending_human_review', 'samples': [r['track_id'] for r in chosen]},
        'selection': 'lexicographically first track per mode; no label or quality-based selection',
        'sample_rate': 16000, 'mono': 'arithmetic mean channels before resampling',
        'resampler': 'librosa.resample res_type=soxr_hq', 'segment_seconds': 10,
        'overlap_seconds': 5, 'batch_size': 8,
        'thresholds': {'onset': .3, 'offset': .3, 'frame': .1, 'pedal_offset': .2},
        'determinism': 'seed 0; deterministic algorithms; cudnn benchmark false; TF32 false',
        'raw_output': 'unmodified est_note_events and est_pedal_events plus output_dict NPZ and MIDI',
        'normalization': 'stable sort onset,pitch,offset,raw_index; no clipping, deletion or deduplication',
        'confidence': 'reg_onset_output at nearest onset frame and pitch index; uncalibrated activation, not velocity',
        'known_upstream_issue': 'deframed activations sliced by audio samples rather than frames; padding-tail events retained and counted',
        'retries': [{'attempt': 1, 'phase': 'environment_import',
                     'error': 'psutil unavailable; replaced optional resource measurement with Windows API; no model run occurred'},
                    {'attempt': 2, 'phase': 'metadata_audit',
                     'error': 'read_table flattened nested path columns; changed to ParquetFile.read to preserve parents; no model run occurred'}],
        'test_labels_used_for_tuning': False,
        'scope': 'S6-A only, per user request; do not launch S6-B automatically',
    }
    write_json(OUT / 'gaps_inference_protocol.json', protocol)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = MidiTranscriptionModel(instrument='guitar', checkpoint_path=str(ROOT / protocol['checkpoint']),
                                   device=protocol['device'], batch_size=8)
    trans = model.transcriptor
    assert (trans.onset_threshold, trans.offset_threshod, trans.frame_threshold,
            trans.pedal_offset_threshold) == (.3, .3, .1, .2)
    records = []
    for selected in chosen:
        tid = selected['track_id']
        table = pq.read_table(ROOT / selected['shard'], columns=['track_id', 'audio_mic'])
        index = table['track_id'].to_pylist().index(tid)
        blob = table.slice(index, 1).to_pylist()[0]['audio_mic']['bytes']
        sample_path = OUT / 'smoke_audio' / f'{tid}_mic.wav'
        sample_path.parent.mkdir(exist_ok=True)
        sample_path.write_bytes(blob)
        y, sr = sf.read(io.BytesIO(blob), dtype='float32', always_2d=True)
        duration = len(y) / sr
        audio = librosa.resample(y.mean(axis=1), orig_sr=sr, target_sr=16000, res_type='soxr_hq')
        assert np.isfinite(audio).all() and len(audio) > 0
        record = {'track_id': tid, 'mode': selected['mode'], 'shard': selected['shard'],
                  'parquet_row': index, 'audio_sha256': hashlib.sha256(blob).hexdigest(),
                  'original_sr': sr, 'channels': y.shape[1], 'duration_sec': duration,
                  'truth_event_count': truth_counts[tid], 'outer_test_fold': fold_by_track[tid], 'runs': []}
        previous = None
        previous_outputs = None
        for repeat in range(2):
            base = OUT / 'smoke_raw' / tid / f'run{repeat}'
            base.parent.mkdir(parents=True, exist_ok=True)
            if gpu:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                result = trans.transcribe(audio, str(base.with_suffix('.mid')))
            if gpu:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            raw = {k: result[k] for k in ['est_note_events', 'est_pedal_events']}
            write_json(base.with_suffix('.json'), raw)
            np.savez_compressed(base.with_suffix('.npz'), **result['output_dict'])
            events = []
            for j, e in enumerate(raw['est_note_events']):
                pitch = int(e['midi_note'])
                frame = int(np.clip(round(float(e['onset_time']) * trans.frames_per_second),
                                    0, len(result['output_dict']['reg_onset_output']) - 1))
                events.append({'track_id': tid, 'event_id': f'{tid}:gaps:{j:06d}',
                               'raw_index': j, 'pitch': pitch, 'onset_sec': float(e['onset_time']),
                               'offset_sec': float(e['offset_time']),
                               'confidence': float(result['output_dict']['reg_onset_output'][frame, pitch - 21])})
            events.sort(key=lambda e: (e['onset_sec'], e['pitch'], e['offset_sec'], e['raw_index']))
            write_json(base.with_name(base.name + '_events.json'), events)
            checks = validate_events(events)
            beyond = sum(e['offset_sec'] > duration for e in events)
            run = {'repeat': repeat, 'seconds': elapsed, 'events': len(events), 'validation': checks,
                   'onsets_outside_audio': sum(e['onset_sec'] >= duration for e in events),
                   'offsets_beyond_audio': beyond,
                   'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated() if gpu else 0,
                   'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved() if gpu else 0,
                   'process_peak_working_set_bytes': peak_working_set(),
                   'raw_sha256': digest(base.with_suffix('.json')),
                   'midi_sha256': digest(base.with_suffix('.mid')),
                   'events_sha256': digest(base.with_name(base.name + '_events.json'))}
            if repeat:
                record['repeat_events_exact'] = events == previous
                record['repeat_activations_exact'] = all(np.array_equal(v, previous_outputs[k])
                                                         for k, v in result['output_dict'].items())
            previous, previous_outputs = events, result['output_dict']
            record['runs'].append(run)
            print(f'{tid} repeat={repeat}: {len(events)} events, {elapsed:.2f}s, tail offsets={beyond}', flush=True)
        records.append(record)
    technical_pass = all(r['repeat_events_exact'] and all(x['validation']['pass'] and x['events'] > 0
                         for x in r['runs']) for r in records)
    # Verify frozen sources after inference; never rewrite historical artifacts.
    drift = [e['path'] for e in entries if digest(ROOT / e['path']) != e['sha256']]
    technical_pass = technical_pass and not drift
    estimates = {r['mode']: {'tracks': protocol['condition_counts'][r['mode']],
                            'warm_seconds_per_track': r['runs'][1]['seconds'],
                            'estimated_seconds': r['runs'][1]['seconds'] * protocol['condition_counts'][r['mode']]}
                 for r in records}
    report = {'stage': 'S6-A', 'technical_pass': technical_pass,
              'status': 'TECHNICAL_PASS_LISTENING_PENDING' if technical_pass else 'BLOCKED_AT_S6A',
              'full_gate_pass': False, 'manual_listening': protocol['manual_listening'],
              'records': records, 'input_drift': drift, 'runtime_estimate': estimates,
              'estimate_limitation': 'one track per mode; warm model; excludes I/O, startup and length variation',
              'next_stage_started': False}
    write_json(OUT / 'smoke_test.json', report)
    print(json.dumps({'technical_pass': technical_pass, 'runtime_estimate': estimates}), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        write_json(OUT / 'smoke_failure.json', {'status': 'BLOCKED_AT_S6A', 'traceback': traceback.format_exc()})
        raise
