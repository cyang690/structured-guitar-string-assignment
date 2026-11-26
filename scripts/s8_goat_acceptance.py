"""Fail-closed GOAT data acceptance before any model is unsealed."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import wave
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'data/processed/stage8/goat'
OPEN_PITCH = [64, 59, 55, 50, 45, 40]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((BASE/'test_population_v4_frozen.json').read_text(encoding='utf-8'))
    paths = {'candidate_events': BASE/'events_score_time_v4_candidates.jsonl',
             'primary_events': BASE/'events_primary_v4_locked.jsonl',
             'sensitivity_events': BASE/'events_sensitivity_v4_locked.jsonl',
             'adapter_audit': BASE/'adapter_score_time_v4_audit.json',
             'work_groups': BASE/'work_groups_v4_draft.json',
             'local_overlap': BASE/'cross_corpus_overlap_v4_diagnostic.json'}
    failures = []
    for key, path in paths.items():
        if digest(path) != manifest['artifacts_sha256'][key]:
            failures.append('hash:' + key)
    selection = {row['item']: row for row in manifest['items'] if row['primary_included']}
    if any(row['calibration_related'] for row in selection.values()):
        failures.append('calibration_leak')
    if len({row['group_id'] for row in selection.values()}) != len(selection):
        failures.append('group_leak')
    events = defaultdict(list)
    for line in paths['candidate_events'].read_text(encoding='utf-8').splitlines():
        event = json.loads(line)
        if event['item'] in selection and event['core_eligible']:
            events[event['item']].append(event)
    expected_primary = sum(len(group) for group in events.values())
    if sum(1 for _ in paths['primary_events'].open(encoding='utf-8')) != expected_primary:
        failures.append('primary_file_count')
    with zipfile.ZipFile(ROOT/'data/raw/stage8/GOAT.zip') as archive:
        names = set(archive.namelist())
        audio_durations = {}
        for item, row in selection.items():
            if len(events[item]) != row['core_events']:
                failures.append('event_count:' + item)
            prefix = f'GOAT/data/{item}/{item}'
            for suffix in ('.wav', '.gp', '.mid', '_fine_aligned.mid'):
                if prefix + suffix not in names:
                    failures.append('missing_raw:' + item + suffix)
            if prefix+'.wav' in names:
                with archive.open(prefix+'.wav') as stream, wave.open(stream) as audio:
                    audio_durations[item] = audio.getnframes()/audio.getframerate()
            for event in events[item]:
                if OPEN_PITCH[event['string']] + event['fret'] != event['pitch']:
                    failures.append('physical_label:' + item)
                if event['duration'] <= 0 or event['onset'] < 0:
                    failures.append('invalid_time:' + item)
                if item in audio_durations and event['onset']+event['duration'] > audio_durations[item]+.1:
                    failures.append('outside_audio:' + item)
    result = {'status': 'PASS_LOCKED' if not failures else 'FAIL_LOCKED',
              'primary_items': len(selection), 'primary_groups': len({r['group_id'] for r in selection.values()}),
              'primary_core_events': sum(len(x) for x in events.values()),
              'audio_duration_checked_items': len(audio_durations),
              'failures': dict(Counter(failures)), 'model_predictions_used': False,
              'model_predictions_allowed_now': False}
    (ROOT/'outputs/stage8/goat_data_acceptance_v4.json').write_text(
        json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    if failures:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
