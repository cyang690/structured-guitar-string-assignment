"""Quantify score/source/fine MIDI discrepancies without exporting labels."""
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.goat_adapter import parse_midi


def diagnostic(source, fine):
    s, f = Counter(n['pitch'] for n in source), Counter(n['pitch'] for n in fine)
    missing = sum((s-f).values())
    extra = sum((f-s).values())
    by_pitch = defaultdict(list)
    for n in source:
        by_pitch[n['pitch']].append(n['onset'])
    distances = [min((abs(n['onset']-t) for t in by_pitch[n['pitch']]), default=float('inf')) for n in fine]
    close = {str(window): sum(d <= window for d in distances) for window in (.03, .08, .15, .3, .6, 1.0)}
    return {'source_notes': len(source), 'fine_notes': len(fine), 'missing_by_pitch': missing,
            'extra_by_pitch': extra, 'nearest_same_pitch_time_count': close}


def main():
    rows = []
    with zipfile.ZipFile(ROOT / 'data/raw/stage8/GOAT.zip') as archive:
        names = set(archive.namelist())
        for metadata in csv.DictReader(io.StringIO(archive.read('GOAT/metadata.csv').decode('utf-8-sig'))):
            item = metadata['item']
            base = f'GOAT/data/{item}/{item}'
            if base + '_fine_aligned.mid' not in names:
                continue
            result = diagnostic(parse_midi(archive.read(base + '.mid')),
                                parse_midi(archive.read(base + '_fine_aligned.mid')))
            rows.append({'item': item, **result})
    totals = {key: sum(row[key] for row in rows) for key in
              ('source_notes', 'fine_notes', 'missing_by_pitch', 'extra_by_pitch')}
    totals['nearest_same_pitch_time_count'] = {
        w: sum(row['nearest_same_pitch_time_count'][w] for row in rows)
        for w in rows[0]['nearest_same_pitch_time_count']}
    result = {'status': 'DIAGNOSTIC_ONLY', 'items': rows, 'totals': totals}
    (ROOT / 'outputs/stage8/goat_fine_alignment_diagnostic.json').write_text(
        json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'items': len(rows), 'totals': totals}, indent=2))


if __name__ == '__main__':
    main()
