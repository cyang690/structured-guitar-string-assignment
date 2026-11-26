"""Model-blind AnimeTAB overlap screen; only excludes training candidates."""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.s8_goat_cross_corpus_audit import load_jsonl, shingles, symbolic_tokens

ANIME = ROOT / "data/processed/stage8/animetab/events_candidate_v1.jsonl"
OUT = ROOT / "outputs/stage8/S8E_ANIMETAB_OVERLAP_AUDIT.json"


def groups(path, key):
    by = defaultdict(list)
    for row in load_jsonl(path):
        by[row[key]].append(row)
    return by


def main():
    anime = groups(ANIME, "track_id")
    target = {"guitarset": groups(ROOT / "data/processed/events_all.jsonl", "track_id"),
              "goat_primary": groups(ROOT / "data/processed/stage8/goat/events_primary_v4_locked.jsonl", "item")}
    external = load_jsonl(ROOT / "data/processed/stage8/external_events.jsonl")
    for source in ("guitar_techs", "egset12"):
        by = defaultdict(list)
        for row in external:
            if row["source"] == source:
                by[row["track_id"]].append(row)
        target[source] = by
    fingerprints = {tid: shingles(symbolic_tokens(rows, has_groups=False)) for tid, rows in anime.items()}
    flagged = []
    maxima = []
    for source, tracks in target.items():
        others = {tid: shingles(symbolic_tokens(rows, has_groups=False)) for tid, rows in tracks.items()}
        for tid, left in fingerprints.items():
            best = {"similarity": 0.0, "containment": 0.0, "other_track": None,
                    "shared_shingles": 0, "anime_shingles": len(left), "other_shingles": 0}
            for other, right in others.items():
                common = len(left & right)
                jac = common / max(1, len(left | right))
                containment = common / max(1, min(len(left), len(right)))
                if (containment, jac) > (best["containment"], best["similarity"]):
                    best = {"similarity": jac, "containment": containment,
                            "other_track": other, "shared_shingles": common,
                            "anime_shingles": len(left), "other_shingles": len(right)}
            row = {"anime_track": tid, "other_source": source, **best}
            maxima.append(row)
            if best["shared_shingles"] >= 20 and (best["similarity"] >= .5 or best["containment"] >= .8):
                flagged.append(row)
    # Internal identical/near-identical songs are clustered, not multiplied.
    internal = []
    tids = sorted(fingerprints)
    for i, a in enumerate(tids):
        left = fingerprints[a]
        for b in tids[i + 1:]:
            right = fingerprints[b]
            shared = len(left & right)
            if shared >= 20 and shared / max(1, min(len(left), len(right))) >= .8:
                internal.append({"a": a, "b": b, "shared_shingles": shared,
                                 "containment": shared / min(len(left), len(right))})
    result = {"status": "MODEL_BLIND_OVERLAP_SCREEN_COMPLETE_NOT_PROOF_OF_INDEPENDENCE",
              "anime_tracks": len(anime), "other_tracks": {k: len(v) for k, v in target.items()},
              "flag_rule": "5-gram transposition-invariant chord tokens; >=20 shared and Jaccard>=.5 or containment>=.8",
              "flagged_external_pairs": flagged, "flagged_internal_pairs": internal,
              "maxima": maxima, "goat_model_predictions_accessed": False,
              "limitation": "Whole-track shingles can miss short quotations or reharmonizations; flagged candidates must be excluded or grouped, not manually declared independent."}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "maxima"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
