"""Model-free overlap screening for all currently mapped GOAT items."""
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.s8_goat_cross_corpus_audit import symbolic_tokens, shingles, load_jsonl


def main():
    base = ROOT / 'data/processed/stage8/goat'
    goat = defaultdict(list)
    for event in load_jsonl(base/'events_score_time_v4_candidates.jsonl'):
        goat[event['item']].append(event)
    corpora = {'guitarset': defaultdict(list), 'guitar_techs': defaultdict(list),
               'egset12': defaultdict(list)}
    for event in load_jsonl(ROOT/'data/processed/events_all.jsonl'):
        corpora['guitarset'][event['track_id']].append(event)
    for event in load_jsonl(ROOT/'data/processed/stage8/external_events.jsonl'):
        corpora[event['source']][event['track_id']].append(event)
    goat_fp = {item: shingles(symbolic_tokens(events)) for item, events in goat.items()}
    maxima, flags = [], []
    for source, tracks in corpora.items():
        others = {track: shingles(symbolic_tokens(events, has_groups=False))
                  for track, events in tracks.items()}
        for item, left in goat_fp.items():
            best = {'similarity': 0., 'track': None, 'left_shingles': len(left), 'right_shingles': 0}
            for track, right in others.items():
                similarity = len(left & right) / max(1, len(left | right))
                if similarity > best['similarity']:
                    best = {'similarity': similarity, 'track': track,
                            'left_shingles': len(left), 'right_shingles': len(right)}
            row = {'goat_item': item, 'other_source': source, **best}
            maxima.append(row)
            if best['similarity'] >= .5 and min(best['left_shingles'], best['right_shingles']) >= 20:
                flags.append(row)
    report = {'status': 'LOCAL_SYMBOLIC_DIAGNOSTIC_ONLY', 'goat_mapped_items': len(goat),
              'corpus_tracks': {source: len(tracks) for source, tracks in corpora.items()},
              'flag_rule': 'whole-track transposition-invariant 5-gram Jaccard >=0.5 and >=20 shingles',
              'flagged_pairs': flags, 'maxima': maxima,
              'limitations': ['no SynthTab or DadaGP source comparison',
                              'excerpt and rhythmic/transposition variants may escape whole-track Jaccard',
                              'no claim of composition independence'],
              'model_predictions_used': False}
    path = base/'cross_corpus_overlap_v4_diagnostic.json'
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'maxima'}))


if __name__ == '__main__':
    main()
