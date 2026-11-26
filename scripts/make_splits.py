"""Make splits."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines.data_io import load_tracks  # noqa: E402
from data.lead_sheet_split import (  # noqa: E402
    audit_song_split_v2, extract_lead_sheet_id, generate_song_split_v2,
)


def distribution(tids: list[str], tracks: dict) -> dict:
    players, modes, styles = Counter(), Counter(), Counter()
    for tid in tids:
        event = tracks[tid][0]
        players[event["player_id"]] += 1
        modes[event["mode"]] += 1
        styles[event["style"]] += 1
    return {"players": dict(sorted(players.items())),
            "modes": dict(sorted(modes.items())),
            "styles": dict(sorted(styles.items()))}


def main() -> None:
    tracks = load_tracks()
    manifest = generate_song_split_v2(list(tracks))
    manifest["protocol"] = (
        "Outer test sets are one fixed seeded partition of all 30 lead sheets; "
        "four validation lead sheets are selected deterministically from each "
        "fold's 24 non-test lead sheets; test data never selects validation."
    )
    split_path = ROOT / "data/processed/lead_sheet_splits.json"
    split_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    audit = audit_song_split_v2(manifest, set(tracks))
    audit["split_file"] = "data/processed/lead_sheet_splits.json"
    audit["n_total_lead_sheets"] = len({extract_lead_sheet_id(t) for t in tracks})
    audit["n_total_tracks"] = len(tracks)
    for row, fold in zip(audit["per_fold"], manifest["folds"]):
        row["distribution"] = {part: distribution(fold[f"{part}_tracks"], tracks)
                               for part in ("train", "val", "test")}
    out = ROOT / "runs/lead_sheet_split_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    if not audit["pass"]:
        raise AssertionError(audit["problems"])
    print(f"PASS: 30 lead sheets and 360 tracks appear in outer test exactly once; saved {split_path} and {out}")


if __name__ == "__main__":
    main()
