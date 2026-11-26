"""Group every GOAT item by ordered source tokens, independent of quality rules."""
from collections import defaultdict
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def tokens(text):
    return [line.strip() for line in text.splitlines()
            if line.startswith(('clean', 'wait:', 'new_measure'))]


def shingles(lines, width=5):
    return {tuple(lines[i:i+width]) for i in range(max(0, len(lines)-width+1))}


def main():
    with zipfile.ZipFile(ROOT / 'data/raw/stage8/GOAT.zip') as archive:
        metadata = list(csv.DictReader(io.StringIO(archive.read('GOAT/metadata.csv').decode('utf-8-sig'))))
        names = set(archive.namelist())
        lines = {}
        for row in metadata:
            path = row['dadagp_path'].replace('GOAT/', 'GOAT/data/', 1)
            lines[row['item']] = (tokens(archive.read(path).decode('utf-8', 'replace'))
                                  if path in names else [])
    digest = {item: hashlib.sha256('\n'.join(value).encode()).hexdigest()
              for item, value in lines.items() if value}
    grams = {item: shingles(value) for item, value in lines.items()}
    parent = {item: item for item in lines}

    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    pairs = []
    for a, b in itertools.combinations(sorted(lines), 2):
        exact = a in digest and b in digest and digest[a] == digest[b]
        similarity = len(grams[a] & grams[b]) / max(1, len(grams[a] | grams[b]))
        conservative_link = exact or (similarity >= .8 and min(len(grams[a]), len(grams[b])) >= 20)
        if similarity >= .5 or exact:
            pairs.append({'left': a, 'right': b, 'ordered_exact': exact,
                          'jaccard_5gram': round(similarity, 6),
                          'conservative_link': conservative_link})
        if conservative_link:
            union(a, b)
    groups = defaultdict(list)
    for item in lines:
        groups[find(item)].append(item)
    payload = {'status': 'WORK_IDENTITY_DRAFT_ALL_RAW_ITEMS', 'raw_items': len(lines),
               'items_missing_dadagp_tokens': sorted(set(lines)-set(digest)),
               'conservative_group_count': len(groups),
               'rule': 'Ordered exact body, or 5-gram Jaccard >=0.8 with >=20 shingles each',
               'source_order_preserved': True, 'model_predictions_used': False,
               'groups': [{'group_id': f'goat:work:{i:03d}', 'items': sorted(members)}
                          for i, members in enumerate(sorted(groups.values(), key=lambda x: min(x)))],
               'similarity_pairs': sorted(pairs, key=lambda x: (-x['jaccard_5gram'], x['left'], x['right']))}
    path = ROOT / 'data/processed/stage8/goat/work_groups_v4_draft.json'
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in payload.items() if k not in ('groups', 'similarity_pairs')}))


if __name__ == '__main__':
    main()
