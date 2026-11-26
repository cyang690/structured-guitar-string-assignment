"""Versioned exploratory EGSet12 audio evaluation; alignment remains unverified."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))

from web.audio_pipeline import Stage7AudioPipeline
from web.model_registry import DeploymentEnsemble, file_sha256
from hf_midi_transcription import MidiTranscriptionModel
from s6e_downstream_eval import convert_gaps_to_downstream
from evaluation.note_matching import match_notes
from evaluation.end_to_end_metrics import (
    annotate_matched_with_strings, end_to_end_metrics,
    matched_string_metrics, aggregate_tracks,
)
import numpy as np
import soundfile as sf

OUT = ROOT / 'outputs/stage8/experiments/audio_diagnostic_v1'
TRUTH = ROOT / 'data/processed/stage8/egset12_events_feature_ready_v3.jsonl'


def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(doc, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline = Stage7AudioPipeline()
    audio_paths = sorted((ROOT / 'data/raw/stage8/egset12').glob('*.wav'))
    assert [p.stem for p in audio_paths] == [f'{i:02d}' for i in range(1, 13)]
    dependencies = [TRUTH, ROOT / 'checkpoints/guitar-gaps.pth', Path(__file__),
                    ROOT / 'web/audio_pipeline.py', ROOT / 'web/model_registry.py',
                    ROOT / 'web/easy_play.py', ROOT / 'scripts/s6b_run_gaps.py',
                    ROOT / 'scripts/s6e_downstream_eval.py',
                    ROOT / 'src/evaluation/note_matching.py',
                    ROOT / 'src/evaluation/end_to_end_metrics.py',
                    ROOT / 'outputs/stage5_5/song_dp_weights_by_fold.json',
                    ROOT / 'outputs/stage5_5/song_soft_selected_params.json']
    dependencies += [ROOT / f'checkpoints/stage5_5/song_transformer_fold{k}_seed0.pt'
                     for k in range(5)]
    dependencies += audio_paths
    protocol = {
        'id': 'stage8_audio_diagnostic_v1', 'date': '2026-10-10',
        'status': 'EXPLORATORY_ALIGNMENT_UNVERIFIED',
        'population': 'all 12 EGSet12 recordings; one performer; no exclusion',
        'previous_access': 'oracle string results already observed',
        'reference': 'frozen Stage7 five-fold seed0 deployment ensemble',
        'comparison': ['transformer', 'soft_dp_prior'],
        'audio_policy': 'full recording; mono mean; 16kHz soxr_hq; no time shift',
        'features': 'predicted notes only; anchored30ms chords; beat_phase=0',
        'matching': 'same pitch; one-to-one minimum onset cost;50ms primary;100ms sensitivity',
        'aggregation': 'track equal weight; no independent performer CI',
        'empty_prediction_policy': 'retain track; F1=0 for nonempty truth',
        'claim_limit': 'provisional annotation-time scores; no acoustic alignment certification',
        'goat': 'not executed; acoustic alignment gate pending',
        'pipeline_hash': pipeline.protocol_hash,
        'artifacts': {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in dependencies},
    }
    protocol_path = OUT / 'protocol.json'
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, 'Frozen inputs changed'
    else:
        write(protocol_path, protocol)
    protocol_hash = file_sha256(protocol_path)
    truths = defaultdict(list)
    for line in TRUTH.read_text().splitlines():
        event = json.loads(line)
        truths[event['track_id']].append(event)
    assert sum(map(len, truths.values())) == 1567
    pipeline.gaps = MidiTranscriptionModel(instrument='guitar',
        checkpoint_path=str(ROOT / 'checkpoints/guitar-gaps.pth'),
        device=pipeline.device, batch_size=8)
    ensemble = DeploymentEnsemble(pipeline.device)
    rows = []
    for path in audio_paths:
        target = OUT / 'tracks' / f'{path.stem}.json'
        if target.exists():
            doc = json.loads(target.read_text())
            assert doc['protocol_sha256'] == protocol_hash
        else:
            print(f'{path.stem}: transcribing full audio', flush=True)
            audio, sr = sf.read(path, dtype='float32', always_2d=True)
            assert len(audio) and np.isfinite(audio).all()
            duration = len(audio) / sr
            gaps, seconds = pipeline._gaps_events(audio.mean(axis=1), sr, duration, path.stem)
            events = convert_gaps_to_downstream(gaps)
            predictions = ensemble.predict(events)
            scores = []
            for tolerance in (.05, .1):
                match = match_notes(truths[path.stem], events,
                    track_id=path.stem, onset_tolerance=tolerance)
                for method in protocol['comparison']:
                    annotated = [dict(e, **p) for e, p in zip(events, predictions[method])]
                    pairs = annotate_matched_with_strings(match, truths[path.stem], annotated)
                    metric = end_to_end_metrics(match, truths[path.stem], annotated, pairs)
                    if not events:
                        metric['note_f1'] = metric['note_string_f1'] = 0.0
                    assert all(metric['conservation_audit'][k] for k in
                        ('truth_side', 'pred_side', 'note_tp_fp_fn_reconstructable'))
                    metric.update(method=method, matched_string=matched_string_metrics(pairs))
                    scores.append(metric)
            doc = {'track_id': path.stem, 'protocol_sha256': protocol_hash,
                   'duration_sec': duration, 'gaps_seconds': seconds,
                   'events': events, 'predictions': {m: predictions[m] for m in protocol['comparison']},
                   'scores': scores}
            write(target, doc)
        rows.extend(doc['scores'])
        print(f'{path.stem}: done; notes={len(doc["events"])}', flush=True)
    summaries = []
    for tolerance in (.05, .1):
        for method in protocol['comparison']:
            subset = [r for r in rows if r['method'] == method and r['onset_tolerance_sec'] == tolerance]
            assert len(subset) == 12
            summaries.append(dict(method=method, onset_tolerance_sec=tolerance,
                                  **aggregate_tracks(subset)))
    write(OUT / 'results.json', {'status': 'COMPLETE_PROVISIONAL_ALIGNMENT_UNVERIFIED',
          'protocol_sha256': protocol_hash, 'rows': rows, 'summaries': summaries})
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == '__main__':
    main()
