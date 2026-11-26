"""Combine quality screening and conservative related-work grouping.

This creates a candidate manifest only. It does not authorize test prediction.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/processed/stage8/goat"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def main() -> None:
    grouping_path = BASE / "grouping_draft.json"
    quality_path = BASE / "quality_screening.json"
    grouping = json.loads(grouping_path.read_text(encoding="utf-8"))
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    items = sorted((row["item"] for row in quality["items"]), key=lambda x: int(x.split("_")[-1]))
    parent = {item: item for item in items}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        if a != b: parent[max(a, b)] = min(a, b)
    conservative_pairs = []
    for pair in grouping["similarity_review"]:
        if pair["jaccard_5gram"] >= 0.8:
            union(pair["left"], pair["right"])
            conservative_pairs.append(pair)
    by_root = {}
    for item in items: by_root.setdefault(find(item), []).append(item)
    item_rows = {row["item"]: row for row in quality["items"]}
    calibration = {row["selected_item"] for row in grouping["calibration_selection"]}
    groups, candidates = [], []
    for index, members in enumerate(sorted((sorted(v, key=lambda x: int(x.split("_")[-1])) for v in by_root.values()),
                                                  key=lambda x: int(x[0].split("_")[-1]))):
        calibration_related = any(item in calibration for item in members)
        eligible = [item for item in members if item_rows[item]["quality_eligible"] and not calibration_related]
        group_id = f"goat:v2draft:{index:03d}"
        groups.append({"group_id": group_id, "items": members, "quality_eligible_items": eligible,
                       "calibration_related": calibration_related,
                       "players": sorted({item_rows[i]["player"] for i in members}),
                       "official_splits": sorted({item_rows[i]["official_split"] for i in members})})
        if eligible:
            candidates.append({"group_id": group_id, "items": eligible,
                               "player": item_rows[eligible[0]]["player"]})
    payload = {
        "version": "2.0-draft-after-automatic-quality-screen",
        "status": "CANDIDATE_ONLY_NOT_AUTHORIZED_FOR_MODEL_PREDICTION",
        "model_predictions_run": False,
        "grouping_policy": "union all normalized DadaGP 5-gram Jaccard >=0.8; conservative for short fragments",
        "conservative_similarity_pairs": conservative_pairs,
        "calibration_items": sorted(calibration),
        "calibration_related_groups_excluded": [g["group_id"] for g in groups if g["calibration_related"]],
        "all_source_groups": len(groups), "candidate_groups": len(candidates),
        "candidate_items": sum(len(g["items"]) for g in candidates),
        "candidate_player_counts": {p: sum(g["player"] == p for g in candidates)
                                    for p in sorted({g["player"] for g in candidates})},
        "groups": groups, "external_test_candidates": candidates,
        "remaining_gates": ["cross_corpus_work_overlap_audit", "access_terms_record",
                            "protocol_v2_hash_freeze", "S8_C_to_F_model_and_config_freeze"],
        "inputs": {"quality_screening_sha256": sha256(quality_path),
                   "grouping_draft_sha256": sha256(grouping_path)},
    }
    (BASE / "split_draft_v2.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k not in {"groups", "external_test_candidates", "conservative_similarity_pairs"}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
