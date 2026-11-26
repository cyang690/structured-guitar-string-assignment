"""Final scoped S8-E data gate; never trains or evaluates on GOAT."""
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from features.event_features import featurize_events
from features.sequence import compute_gaps

AUDIT = ROOT / "outputs/stage8/S8E_ANIMETAB_FINAL_DATA_GATE.json"
OUT = ROOT / "outputs/stage8/S8E_ANIMETAB_DATA_ACCEPTANCE.json"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    final = load(AUDIT)
    adapter = load(ROOT / "outputs/stage8/S8E_ANIMETAB_ADAPTER_AUDIT.json")
    overlap = load(ROOT / "outputs/stage8/S8E_ANIMETAB_OVERLAP_AUDIT.json")
    sample = load(ROOT / "outputs/stage8/S8E_ANIMETAB_SAMPLE_CHECK.json")
    source = ROOT / final["events"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != final["events_sha256"]:
        raise RuntimeError("E candidate events hash mismatch")
    if sample["status"] != "PASS_AUTOMATED_SOURCE_SPOT_CHECK" or \
       sample["counts"] != {"single_notes": 30, "poly_groups": 20, "cross_group_sustains": 10}:
        raise RuntimeError("Source spot checks incomplete")
    if overlap["flagged_external_pairs"] or overlap["goat_model_predictions_accessed"]:
        raise RuntimeError("Cross-source contamination or GOAT access")
    by = defaultdict(list)
    for line in source.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        by[e["track_id"]].append(e)
    if len(by) != final["training_candidate_tracks"] or sum(map(len, by.values())) != final["training_candidate_events"]:
        raise RuntimeError("Training population mismatch")
    works = set()
    for tid, events in by.items():
        if len(events) < 30 or any(events[i]["onset"] > events[i + 1]["onset"] for i in range(len(events) - 1)):
            raise RuntimeError(f"Bad track time/size {tid}")
        work = {e["group_id"] for e in events}
        if len(work) != 1 or next(iter(work)) in works:
            raise RuntimeError(f"Duplicate work group {tid}")
        works |= work
        groups = defaultdict(list)
        for e in events:
            groups[e["chord_group"]].append(e)
            if not (40 <= e["pitch"] <= 88 and 0 <= e["string"] < 6 and 0 <= e["fret"] <= 24 and
                    [64, 59, 55, 50, 45, 40][e["string"]] + e["fret"] == e["pitch"] and
                    math.isfinite(e["duration"]) and e["duration"] > 0):
                raise RuntimeError(f"Bad event {tid}")
        if any(len(rows) != rows[0]["chord_size"] or len({e["string"] for e in rows}) != len(rows)
               for rows in groups.values()):
            raise RuntimeError(f"Bad chord group {tid}")
        features = featurize_events(events)
        gaps = compute_gaps(events)
        if len(features["pitch_index"]) != len(events) or len(gaps) != len(events) or \
           not all(math.isfinite(float(x)) for row in features["continuous"] for x in row):
            raise RuntimeError(f"Feature adapter failed {tid}")
    result = {"status": "PASS_SCOPED_INTERNAL_NONCOMMERCIAL_SYMBOLIC_TRAINING",
              "source": "AnimeTAB official GitHub checkout", "tracks": len(by),
              "events": sum(map(len, by.values())), "works": len(works),
              "event_file": final["events"], "event_sha256": final["events_sha256"],
              "source_sample_checks": sample["counts"],
              "internal_near_duplicate_pairs_removed": len(overlap["flagged_internal_pairs"]),
              "external_overlap_flags": len(overlap["flagged_external_pairs"]),
              "score_rights_notice_tracks_excluded": final["score_rights_notice_tracks_removed"],
              "nonzero_capo_tracks_excluded": final["nonzero_capo_tracks_removed"],
              "license_scope": "Repository states CC BY-NC; internal noncommercial course research with attribution only. No raw score redistribution or commercial deployment. Underlying composition rights not independently certified.",
              "not_equivalent_to_original_synthtab_scale": True,
              "goat_model_predictions_accessed": False,
              "limitations": ["Only Anime/game arrangements; narrower than SynthTab's intended genre scale",
                              "Score-level repeats not unfolded", "Short quotations may evade whole-track overlap screen",
                              "Source tuple spot checks and known-answer parser tests are automated, not human performance review"]}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "limitations"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
