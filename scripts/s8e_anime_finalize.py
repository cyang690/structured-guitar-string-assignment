"""Freeze a model-blind AnimeTAB candidate population after quality/dedup checks."""
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.s8_goat_cross_corpus_audit import load_jsonl
from scripts.s8e_anime_candidate_audit import SOURCE

BASE = ROOT / "data/processed/stage8/animetab"
OUT = ROOT / "outputs/stage8/S8E_ANIMETAB_FINAL_DATA_GATE.json"


def main():
    adapter = json.loads((ROOT / "outputs/stage8/S8E_ANIMETAB_ADAPTER_AUDIT.json").read_text(encoding="utf-8"))
    overlap = json.loads((ROOT / "outputs/stage8/S8E_ANIMETAB_OVERLAP_AUDIT.json").read_text(encoding="utf-8"))
    manifest = {row["track_id"]: row for row in adapter["tracks"]}
    parent = {tid: tid for tid in manifest}
    def root(a):
        while parent[a] != a:
            a = parent[a]
        return a
    for pair in overlap["flagged_internal_pairs"]:
        a, b = root(pair["a"]), root(pair["b"])
        parent[b] = a
    clusters = defaultdict(list)
    for tid in manifest:
        clusters[root(tid)].append(tid)
    keep = {max(group, key=lambda tid: (manifest[tid]["events"], tid)) for group in clusters.values()}
    external_flags = {row["anime_track"] for row in overlap["flagged_external_pairs"]}
    keep -= external_flags
    rights_notices = {}
    nonzero_capo = {}
    for tid in sorted(keep):
        score = ET.parse(SOURCE / manifest[tid]["file"]).getroot()
        capos = sorted({(node.text or "").strip() for node in score.iter("capo")})
        if any(value and value != "0" for value in capos):
            nonzero_capo[tid] = capos
        notices = [" ".join((node.text or "").split()) for node in score.iter("rights")]
        notices = [notice for notice in notices if notice]
        if notices:
            rights_notices[tid] = notices
    keep -= set(rights_notices) | set(nonzero_capo)
    by = defaultdict(list)
    for event in load_jsonl(BASE / "events_candidate_v1.jsonl"):
        if event["track_id"] in keep:
            by[event["track_id"]].append(event)
    excluded_groups = Counter()
    final = []
    sample = {"single_notes": [], "poly_groups": [], "cross_group_sustains": []}
    for tid, events in sorted(by.items()):
        groups = defaultdict(list)
        for e in events:
            groups[e["chord_group"]].append(e)
        bad = {g for g, rows in groups.items() if len(rows) > 6 or
               len({e["string"] for e in rows}) < len(rows)}
        excluded_groups["duplicate_string_or_more_than_six"] += len(bad)
        events = [e for e in events if e["chord_group"] not in bad]
        groups = defaultdict(list)
        for e in events:
            groups[e["chord_group"]].append(e)
            if not (40 <= e["pitch"] <= 88 and 0 <= e["string"] <= 5 and
                    0 <= e["fret"] <= 24 and [64, 59, 55, 50, 45, 40][e["string"]] + e["fret"] == e["pitch"] and
                    e["duration"] > 0 and e["onset"] >= 0 and
                    0 <= e["beat_phase"] < 1 and all(math.isfinite(e[k]) for k in ("onset", "duration", "beat_phase"))):
                raise ValueError(f"Invalid final training event {tid}")
        starts = sorted((min(e["onset"] for e in rows), g) for g, rows in groups.items())
        for n, (onset, g) in enumerate(starts):
            rows = groups[g]
            for e in rows:
                e["chord_size"] = len(rows)
            if len(rows) == 1 and len(sample["single_notes"]) < 30 and \
               tid not in {r["track_id"] for r in sample["single_notes"]}:
                sample["single_notes"].append({"track_id": tid, "group": g, "pitch": rows[0]["pitch"],
                                                "string": rows[0]["string"], "fret": rows[0]["fret"]})
            if len(rows) >= 2 and len(sample["poly_groups"]) < 20 and \
               tid not in {r["track_id"] for r in sample["poly_groups"]}:
                sample["poly_groups"].append({"track_id": tid, "group": g, "pitches": [e["pitch"] for e in rows],
                                               "strings": [e["string"] for e in rows]})
            if n + 1 < len(starts) and len(sample["cross_group_sustains"]) < 10 and \
               tid not in {r["track_id"] for r in sample["cross_group_sustains"]}:
                if any(e["onset"] + e["duration"] > starts[n + 1][0] + .001 for e in rows):
                    sample["cross_group_sustains"].append({"track_id": tid, "group": g,
                                                            "next_onset": starts[n + 1][0],
                                                            "end": max(e["onset"] + e["duration"] for e in rows)})
        if len(events) < 30:
            raise ValueError(f"Track fell below 30 notes {tid}")
        final.extend(events)
    if any(len(rows) < threshold for rows, threshold in ((sample["single_notes"], 30),
                                                           (sample["poly_groups"], 20),
                                                           (sample["cross_group_sustains"], 10))):
        raise ValueError("Required 30/20/10 automated structural samples unavailable")
    path = BASE / "events_training_candidate_v2.jsonl"
    path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in final), encoding="utf-8")
    result = {"status": "STRUCTURAL_GATE_PASS_TRAINING_AUTHORIZATION_PENDING",
              "source_tracks": len(manifest), "dedup_clusters": len(clusters),
              "internal_duplicate_tracks_removed": len(manifest) - len(clusters),
              "external_overlap_tracks_removed": len(external_flags),
              "score_rights_notice_tracks_removed": len(rights_notices),
              "nonzero_capo_tracks_removed": len(nonzero_capo),
              "rights_notice_exclusions": rights_notices,
              "training_candidate_tracks": len(by), "training_candidate_events": len(final),
              "bad_chord_groups_removed": dict(excluded_groups),
              "samples_30_20_10": sample,
              "events": path.relative_to(ROOT).as_posix(),
              "events_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "goat_model_predictions_accessed": False,
              "remaining": ["independent temporal parser/spot checks", "noncommercial usage and attribution confirmation"]}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("samples_30_20_10", "rights_notice_exclusions")}, ensure_ascii=True))


if __name__ == "__main__":
    main()
