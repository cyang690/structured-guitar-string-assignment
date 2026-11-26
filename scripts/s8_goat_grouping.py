"""Create a model-blind draft of GOAT related-work groups and calibration items."""
from __future__ import annotations

import csv
from collections import defaultdict
import hashlib
import io
import itertools
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/raw/stage8/GOAT.zip"
ADAPTER = ROOT / "data/processed/stage8/goat/adapter_audit.json"
OUT = ROOT / "data/processed/stage8/goat/grouping_draft.json"


def shingles(text: str, width: int = 5) -> set[tuple[str, ...]]:
    lines = [line for line in text.splitlines()
             if line.startswith(("clean", "wait:", "new_measure"))]
    return {tuple(lines[i:i + width]) for i in range(max(0, len(lines) - width + 1))}


def main() -> None:
    audit = json.loads(ADAPTER.read_text(encoding="utf-8"))
    candidates = {row["item"]: row for row in audit["items"]}
    token_sets, token_hashes = {}, {}
    with zipfile.ZipFile(ARCHIVE) as z:
        metadata = list(csv.DictReader(io.StringIO(z.read("GOAT/metadata.csv").decode("utf-8-sig"))))
        for row in metadata:
            item = row["item"]
            if item not in candidates:
                continue
            path = row["dadagp_path"].replace("GOAT/", "GOAT/data/", 1)
            text = z.read(path).decode("utf-8", "replace")
            token_sets[item] = shingles(text)
            token_hashes[item] = hashlib.sha256("\n".join(sorted(text.splitlines()[3:])).encode()).hexdigest()

    review = []
    parent = {item: item for item in candidates}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        if a != b: parent[max(a, b)] = min(a, b)

    for left, right in itertools.combinations(sorted(candidates), 2):
        a, b = token_sets[left], token_sets[right]
        similarity = len(a & b) / max(1, len(a | b))
        exact = token_hashes[left] == token_hashes[right]
        if similarity >= 0.5 or exact:
            auto_merge = exact or (similarity >= 0.8 and min(len(a), len(b)) >= 20)
            review.append({"left": left, "right": right, "jaccard_5gram": similarity,
                           "left_ngrams": len(a), "right_ngrams": len(b),
                           "exact_body_hash": exact, "draft_auto_merge": auto_merge})
            if auto_merge: union(left, right)

    by_root = defaultdict(list)
    for item in candidates: by_root[find(item)].append(item)
    groups = []
    for index, members in enumerate(sorted((sorted(v) for v in by_root.values()), key=lambda x: x[0])):
        groups.append({"group_id": f"goat:draft:{index:03d}", "items": members,
                       "players": sorted({candidates[m]["player"] for m in members}),
                       "manual_work_identity_reviewed": False})

    # Metadata-only calibration choices: highest official alignment score per player,
    # train provenance only, and enough core events to inspect. Related groups follow.
    calibration = []
    for player in sorted({r["player"] for r in candidates.values()}):
        eligible = [r for r in candidates.values() if r["player"] == player
                    and r["official_split"] == "train" and r["matched_core_events"] >= 30]
        if eligible:
            chosen = max(eligible, key=lambda r: (r["metadata_alignment_f_measure"], r["matched_core_events"], r["item"]))
            group = next(g for g in groups if chosen["item"] in g["items"])
            calibration.append({"player": player, "selected_item": chosen["item"],
                                "excluded_related_group": group["group_id"],
                                "selection_uses_model_predictions": False})

    payload = {
        "status": "DRAFT_REQUIRES_MANUAL_WORK_IDENTITY_REVIEW",
        "candidate_items": len(candidates), "draft_group_count": len(groups),
        "automatic_merge_rule": "exact normalized body, or 5-gram Jaccard >=0.8 with >=20 shingles each",
        "short_high_similarity_pairs_are_review_only": True,
        "model_predictions_used": False, "groups": groups,
        "calibration_selection": calibration,
        "similarity_review": sorted(review, key=lambda r: (-r["jaccard_5gram"], r["left"], r["right"])),
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k not in {"groups", "similarity_review"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
