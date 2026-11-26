"""Model-blind symbolic near-overlap audit for GOAT and local corpora."""
from __future__ import annotations

from collections import defaultdict
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/processed/stage8/goat"


def group_by_time(events: list[dict], threshold: float = 0.03) -> list[list[dict]]:
    groups, current, start = [], [], None
    for event in sorted(events, key=lambda e: (e["onset"], e["pitch"])):
        if start is None or event["onset"] - start <= threshold:
            current.append(event)
            if start is None: start = event["onset"]
        else:
            groups.append(current); current = [event]; start = event["onset"]
    if current: groups.append(current)
    return groups


def symbolic_tokens(events: list[dict], has_groups: bool = True) -> list[str]:
    if has_groups and all("chord_group" in e for e in events):
        mapping = defaultdict(list)
        for event in events: mapping[event["chord_group"]].append(event)
        groups = sorted(mapping.values(), key=lambda g: min(e["onset"] for e in g))
    else:
        groups = group_by_time(events)
    tokens, previous_root = [], None
    for group in groups:
        pitches = sorted({int(e["pitch"]) for e in group})
        if not pitches: continue
        root = pitches[0]
        delta = 0 if previous_root is None else max(-24, min(24, root - previous_root))
        intervals = ",".join(str(p - root) for p in pitches)
        tokens.append(f"d{delta}:i{intervals}")
        previous_root = root
    return tokens


def shingles(tokens: list[str], width: int = 5) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + width]) for i in range(max(0, len(tokens) - width + 1))}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    split = json.loads((BASE / "split_draft_v2.json").read_text(encoding="utf-8"))
    candidate_items = {item for group in split["external_test_candidates"] for item in group["items"]}
    goat_by = defaultdict(list)
    for event in load_jsonl(BASE / "events_candidates.jsonl"):
        if event["item"] in candidate_items and event["core_eligible"]: goat_by[event["item"]].append(event)
    corpora = {}
    guitarset_path = ROOT / "data/processed/events_all.jsonl"
    if guitarset_path.exists():
        tracks = defaultdict(list)
        for event in load_jsonl(guitarset_path): tracks[event["track_id"]].append(event)
        corpora["guitarset"] = tracks
    external_path = ROOT / "data/processed/stage8/external_events.jsonl"
    if external_path.exists():
        by_source_track = defaultdict(list)
        for event in load_jsonl(external_path): by_source_track[(event["source"], event["track_id"])].append(event)
        for (source, track), events in by_source_track.items():
            corpora.setdefault(source, {})[track] = events

    goat_fp = {item: shingles(symbolic_tokens(events)) for item, events in goat_by.items()}
    flags, maxima = [], []
    for source, tracks in corpora.items():
        target_fp = {track: shingles(symbolic_tokens(events, has_groups=False)) for track, events in tracks.items()}
        for item, left in goat_fp.items():
            best = {"similarity": 0.0, "track": None, "left_shingles": len(left), "right_shingles": 0}
            for track, right in target_fp.items():
                similarity = len(left & right) / max(1, len(left | right))
                if similarity > best["similarity"]:
                    best = {"similarity": similarity, "track": track,
                            "left_shingles": len(left), "right_shingles": len(right)}
            row = {"goat_item": item, "other_source": source, **best}
            maxima.append(row)
            if best["similarity"] >= 0.5 and min(best["left_shingles"], best["right_shingles"]) >= 20:
                flags.append(row)
    payload = {
        "status": "LOCAL_CORPORA_AUDIT_COMPLETE_SYNTHETIC_SOURCE_PENDING",
        "model_predictions_run": False,
        "method": "transposition-invariant chord-root-motion/interval 5-gram Jaccard",
        "automatic_flag_rule": "Jaccard >=0.5 and both tracks >=20 shingles",
        "goat_candidate_items": len(goat_fp),
        "audited_corpora": {source: len(tracks) for source, tracks in corpora.items()},
        "flagged_pairs": flags,
        "max_similarity_by_item_source": maxima,
        "not_audited_missing_source": ["synthtab_dadagp_symbolic"],
        "interpretation": "No flag is evidence against obvious symbolic duplication in available local corpora, not proof of independent composition identity.",
    }
    (BASE / "cross_corpus_overlap_audit.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "max_similarity_by_item_source"}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
