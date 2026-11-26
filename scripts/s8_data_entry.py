"""Checked Stage 8 entry point; refuses datasets awaiting validation."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def resolve(source):
    registry = json.loads((ROOT/'configs/stage8/data_registry_v3.json').read_text(encoding='utf-8'))
    entry = next(e for e in registry['datasets'] if e['id'] == source)
    if not entry.get('predictions_allowed', False):
        raise ValueError(f"{source}: {entry['status']}; pending: {entry.get('blockers', [])}")
    path = ROOT / entry['events']
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry['events_sha256']:
        raise ValueError('Event file hash mismatch')
    if not (ROOT / entry['split']).is_file():
        raise ValueError('Missing split')
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source')
    args = parser.parse_args()
    try:
        print(resolve(args.source))
    except (ValueError, StopIteration) as error:
        parser.exit(2, str(error)+'\n')
