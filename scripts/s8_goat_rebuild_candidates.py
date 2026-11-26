"""Build new, explicitly provisional GOAT candidates using musical-time joins.

Never overwrites the legacy candidate files or releases the held-out test.
No model predictions or audio quality thresholds are used.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.goat_adapter import OPEN_PITCH, parse_gpif, parse_midi
from src.data.goat_score import read_score


def join_events(score, source, aligned):
    """Map only locally unique pitch/time notes in the same MIDI time base.

    The fine MIDI sometimes deletes/adds notes. A whole-song sequence match
    would silently shift every repeated pitch after a deletion. We instead
    require a unique source note within 30 ms and a 10 ms nearest gap.
    """
    key = lambda e: (e['pitch'], round(e['onset_quarters'], 5))
    source_pitch, score_keys = defaultdict(list), defaultdict(list)
    for index, event in enumerate(source):
        source_pitch[event['pitch']].append((index, event))
    for event in score:
        score_keys[key(event)].append(event)
    proposed = []
    for target in aligned:
        candidates = sorted(((abs(target['onset']-original['onset']), index, original)
                             for index, original in source_pitch[target['pitch']]
                             if abs(target['onset']-original['onset']) <= .030),
                            key=lambda x: x[0])
        if not candidates or (len(candidates) > 1 and candidates[1][0]-candidates[0][0] < .010):
            continue
        distance, index, original = candidates[0]
        labels = score_keys[key(original)]
        if len(labels) != 1 or sum(key(event) == key(original)
                                   for _, event in source_pitch[target['pitch']]) != 1:
            continue
        proposed.append((index, labels[0], original, target))
    used = Counter(index for index, *_ in proposed)
    pairs = [(label, original, target) for index, label, original, target in proposed if used[index] == 1]
    return pairs, []


def main():
    output = ROOT / 'data/processed/stage8/goat'
    audits, events = [], []
    with zipfile.ZipFile(ROOT / 'data/raw/stage8/GOAT.zip') as archive:
        names = set(archive.namelist())
        rows = csv.DictReader(io.StringIO(archive.read('GOAT/metadata.csv').decode('utf-8-sig')))
        for row in rows:
            item = row['item']
            base = f'GOAT/data/{item}/{item}'
            gp_bytes = archive.read(base + '.gp')
            structure = parse_gpif(gp_bytes)
            score = read_score(gp_bytes)
            issues = list(score['issues'])
            if structure['tunings'] != [[40, 45, 50, 55, 59, 64]] or any(structure['capos']):
                issues.append('outside_standard_six_string_capo_zero_scope')
            aligned_path = base + '_fine_aligned.mid'
            if aligned_path not in names:
                issues.append('missing_fine_alignment')
            pairs = []
            if not issues:
                try:
                    pairs, mapping_issues = join_events(score['events'], parse_midi(archive.read(base + '.mid')),
                                                       parse_midi(archive.read(aligned_path)))
                    issues.extend(mapping_issues)
                except ValueError as error:
                    issues.append('invalid_midi:' + str(error))
            ambiguous = 0
            local = []
            for label, original, aligned in pairs:
                if label is None:
                    ambiguous += 1
                    continue
                reasons = []
                if not 0 <= label['string'] < 6 or not 0 <= label['fret'] <= 24:
                    reasons.append('outside_fretboard_scope')
                elif OPEN_PITCH[label['string']] + label['fret'] != label['pitch']:
                    reasons.append('pitch_string_fret_inconsistent')
                if label['techniques']:
                    reasons.append('technique_requires_review')
                if aligned['duration'] <= 0:
                    reasons.append('nonpositive_duration')
                local.append({**label, 'source': 'goat', 'item': item, 'track_id': item,
                              'onset': aligned['onset'], 'duration': aligned['duration'],
                              'source_midi_onset': original['onset'],
                              'player': row['player'], 'official_split': row['split'],
                              'core_eligible': not reasons, 'exclusion_reasons': reasons,
                              'alignment_acoustically_validated': False})
            local.sort(key=lambda e: (e['onset'], e['pitch'], e['string']))
            groups = {onset: index for index, onset in enumerate(sorted({e['onset_quarters'] for e in local}))}
            sizes = Counter(e['onset_quarters'] for e in local)
            for index, event in enumerate(local):
                event.update(event_idx=index, chord_group=groups[event['onset_quarters']],
                             chord_size=sizes[event['onset_quarters']])
            events.extend(local)
            audits.append({'item': item, 'issues': issues, 'mapped_events': len(local),
                           'ambiguous_unison_events': ambiguous,
                           'score_events': len(score['events']),
                           'core_events': sum(e['core_eligible'] for e in local)})
    path = output / 'events_score_time_v4_candidates.jsonl'
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        for event in events:
            handle.write(json.dumps(event, sort_keys=True) + '\n')
    report = {'status': 'PROVISIONAL_NOT_RELEASED', 'raw_items': len(audits),
              'mapped_items': sum(i['mapped_events'] > 0 for i in audits), 'events': len(events),
              'core_events': sum(e['core_eligible'] for e in events),
              'issues': dict(Counter(r for i in audits for r in i['issues'])),
              'events_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'mapping_assumption': 'Unique score/source pitch and musical onset; unique source/fine same-pitch onset within 30 ms and 10 ms nearest gap',
              'pending': ['unsupported_notation', 'acoustic_alignment_validation',
                          'full_corpus_grouping_and_overlap', 'protocol_freeze'],
              'raw_data_deleted': False, 'predictions_allowed': False, 'items': audits}
    (output / 'adapter_score_time_v4_audit.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'items'}, indent=2))


if __name__ == '__main__':
    main()
