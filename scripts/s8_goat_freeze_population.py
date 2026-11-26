"""Freeze GOAT label population before any Stage 8 model predictions.

Keeps every raw item and every diagnostic candidate. Quality strata are
predeclared; the evaluation entry remains locked until model/config freeze.
"""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/processed/stage8/goat'
CALIBRATION = {'item_37', 'item_122', 'item_147'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    candidate_path = BASE/'events_score_time_v4_candidates.jsonl'
    adapter_path = BASE/'adapter_score_time_v4_audit.json'
    groups_path = BASE/'work_groups_v4_draft.json'
    overlap_path = BASE/'cross_corpus_overlap_v4_diagnostic.json'
    adapter = json.loads(adapter_path.read_text(encoding='utf-8'))
    groups = json.loads(groups_path.read_text(encoding='utf-8'))
    overlap = json.loads(overlap_path.read_text(encoding='utf-8'))
    if adapter['events_sha256'] != digest(candidate_path):
        raise ValueError('GOAT candidate events changed since adapter audit')
    if overlap['flagged_pairs']:
        raise ValueError('Review local cross-corpus symbolic overlap flags')
    group_for = {item: group for group in groups['groups'] for item in group['items']}
    calibration_groups = {group_for[item]['group_id'] for item in CALIBRATION}
    with zipfile.ZipFile(ROOT/'data/raw/stage8/GOAT.zip') as archive:
        metadata = {r['item']: r for r in csv.DictReader(io.StringIO(
            archive.read('GOAT/metadata.csv').decode('utf-8-sig')))}
    rows = []
    for item in adapter['items']:
        name = item['item']
        mapped = item['mapped_events']
        score = item['score_events']
        f_text = metadata[name]['alignment_f_measure_fine']
        f_measure = float(f_text) if f_text else None
        group = group_for[name]['group_id']
        calibration_related = group in calibration_groups
        sensitivity = bool(mapped and not calibration_related)
        primary = bool(sensitivity and mapped/score >= .7 and item['core_events'] >= 30
                       and f_measure is not None and f_measure >= .7)
        rows.append({'item': name, 'group_id': group, 'player': metadata[name]['player'],
                     'official_split_provenance': metadata[name]['split'],
                     'official_alignment_f': f_measure, 'score_events': score,
                     'mapped_events': mapped, 'mapping_coverage': round(mapped/score, 6) if score else 0,
                     'core_events': item['core_events'], 'calibration_related': calibration_related,
                     'sensitivity_included': sensitivity, 'primary_included': primary,
                     'parse_issues': item['issues']})
    primary = [r for r in rows if r['primary_included']]
    sensitivity = [r for r in rows if r['sensitivity_included']]
    if len({r['group_id'] for r in primary}) != len(primary):
        raise ValueError('Multiple primary items in one work group; group-level evaluation needs review')
    primary_items = {r['item'] for r in primary}
    sensitivity_items = {r['item'] for r in sensitivity}
    primary_path = BASE/'events_primary_v4_locked.jsonl'
    sensitivity_path = BASE/'events_sensitivity_v4_locked.jsonl'
    by_item = {}
    for line in candidate_path.read_text(encoding='utf-8').splitlines():
        event = json.loads(line)
        if event['core_eligible']:
            by_item.setdefault(event['item'], []).append(event)

    def write_endpoint(path, item_set):
        with path.open('w', encoding='utf-8', newline='\n') as handle:
            for item in sorted(item_set):
                retained = sorted(by_item[item], key=lambda event: (event['onset'], event['pitch'], event['string']))
                groups = sorted({event['chord_group'] for event in retained})
                renumber = {group: index for index, group in enumerate(groups)}
                sizes = Counter(event['chord_group'] for event in retained)
                for index, event in enumerate(retained):
                    event = dict(event)
                    event['work_group_id'] = group_for[item]['group_id']
                    event['event_idx'] = index
                    event['chord_size'] = sizes[event['chord_group']]
                    event['chord_group'] = renumber[event['chord_group']]
                    handle.write(json.dumps(event, sort_keys=True) + '\n')

    write_endpoint(primary_path, primary_items)
    write_endpoint(sensitivity_path, sensitivity_items)
    payload = {'version': 'goat_population_v4', 'status': 'LABEL_POPULATION_FROZEN_MODEL_EVAL_LOCKED',
               'raw_items_preserved': 172, 'candidate_items': adapter['mapped_items'],
               'calibration_items': sorted(CALIBRATION),
               'calibration_related_groups_excluded': sorted(calibration_groups),
               'primary_rule': 'mapped/score>=0.7; core_events>=30; official_f>=0.7; calibration group excluded',
               'sensitivity_rule': 'all mapped items outside calibration groups, no quality threshold',
               'primary_items': len(primary), 'primary_groups': len({r['group_id'] for r in primary}),
               'primary_core_events': sum(r['core_events'] for r in primary),
               'primary_players': dict(Counter(r['player'] for r in primary)),
               'sensitivity_items': len(sensitivity),
               'sensitivity_groups': len({r['group_id'] for r in sensitivity}),
               'sensitivity_core_events': sum(r['core_events'] for r in sensitivity),
               'caveats': ['Official alignment F>=0.7 is a coarse pre-existing quality proxy',
                           '30-ms local MIDI identity does not prove every audio onset',
                           'three-player distribution is unbalanced',
                           'unmapped, ambiguous, and technique events are excluded from core endpoint',
                           'symbolic overlap screening cannot prove composition independence'],
               'artifacts_sha256': {'candidate_events': digest(candidate_path),
                                    'primary_events': digest(primary_path),
                                    'sensitivity_events': digest(sensitivity_path),
                                    'adapter_audit': digest(adapter_path),
                                    'work_groups': digest(groups_path),
                                    'local_overlap': digest(overlap_path)},
               'model_predictions_used_to_select': False, 'model_predictions_allowed_now': False,
               'items': rows}
    path = BASE/'test_population_v4_frozen.json'
    path.write_text(json.dumps(payload, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in payload.items() if k != 'items'}, indent=2))


if __name__ == '__main__':
    main()
