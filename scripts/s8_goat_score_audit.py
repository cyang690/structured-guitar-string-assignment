"""Audit all GOAT scores against source MIDI, without changing any population."""
import csv
import io
import json
from pathlib import Path
import sys
import zipfile
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.goat_score import read_score
from src.data.goat_adapter import parse_midi


def main():
    items = []
    with zipfile.ZipFile(ROOT / 'data/raw/stage8/GOAT.zip') as archive:
        rows = csv.DictReader(io.StringIO(archive.read('GOAT/metadata.csv').decode('utf-8-sig')))
        for row in rows:
            item = row['item']
            base = f'GOAT/data/{item}/{item}'
            try:
                score = read_score(archive.read(base + '.gp'))
                midi = parse_midi(archive.read(base + '.mid'))
                # No optimized offset, sequence warping or threshold selection:
                # compare pitch/onset multisets in the source musical clock.
                key = lambda e: (e['pitch'], round(e['onset_quarters'], 5))
                a, b = Counter(map(key, score['events'])), Counter(map(key, midi))
                matches = sum((a & b).values())
                items.append({'item': item, 'score_events': len(score['events']),
                              'midi_events': len(midi), 'exact_pitch_time_matches': matches,
                              'exact_multiset_equal': a == b, 'notation_issues': score['issues']})
            except (ValueError, KeyError, AttributeError) as error:
                items.append({'item': item, 'error': str(error)})
    result = {'status': 'DIAGNOSTIC_NOT_RELEASED', 'raw_items': len(items),
              'exact_multiset_items': sum(i.get('exact_multiset_equal', False) for i in items),
              'items': items, 'model_predictions_run': False, 'raw_data_deleted': False}
    path = ROOT / 'outputs/stage8/goat_score_time_audit.json'
    path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'items'}))


if __name__ == '__main__':
    main()
