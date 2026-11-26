"""Deterministic, leakage-free outer song split used by Stage 5.5."""
from __future__ import annotations

from collections import Counter, defaultdict
import re

import numpy as np


def extract_lead_sheet_id(track_id: str) -> str:
    parts = track_id.split("_")
    if len(parts) < 3 or parts[-1] not in {"solo", "comp"}:
        raise ValueError(f"unrecognized track id: {track_id}")
    return "_".join(parts[1:-1])


def generate_song_split_v2(track_ids: list[str], outer_seed: int = 42,
                           val_seed: int = 550) -> dict:
    """Make five 20/4/6 lead-sheet train/val/test folds.

    Outer test folds partition all lead sheets exactly once.  Validation songs
    are sampled only from that fold's 24 non-test songs.
    """
    grouped: dict[str, list[str]] = defaultdict(list)
    for tid in sorted(track_ids):
        grouped[extract_lead_sheet_id(tid)].append(tid)
    lead_sheets = sorted(grouped)
    if len(lead_sheets) != 30:
        raise ValueError(f"expected 30 lead sheets, got {len(lead_sheets)}")
    # Deterministic greedy stratification by the style prefix encoded in the
    # GuitarSet lead-sheet id.  It keeps every fold at six songs while spreading
    # each style as evenly as its integer count permits.
    rng = np.random.default_rng(outer_seed)
    by_style: dict[str, list[str]] = defaultdict(list)
    for song in lead_sheets:
        match = re.match(r"[A-Za-z-]+", song)
        by_style[match.group(0) if match else song].append(song)
    outer_groups: list[list[str]] = [[] for _ in range(5)]
    style_counts: list[Counter] = [Counter() for _ in range(5)]
    for style in sorted(by_style, key=lambda x: (-len(by_style[x]), x)):
        songs = [by_style[style][i] for i in rng.permutation(len(by_style[style]))]
        for song in songs:
            candidates = [i for i in range(5) if len(outer_groups[i]) < 6]
            best = min(candidates, key=lambda i: (style_counts[i][style],
                                                   len(outer_groups[i]), i))
            outer_groups[best].append(song)
            style_counts[best][style] += 1
    if any(len(group) != 6 for group in outer_groups):
        raise AssertionError("balanced outer assignment did not produce 6 songs per fold")
    folds = []
    for fold in range(5):
        test_ls = sorted(outer_groups[fold])
        remaining = sorted(set(lead_sheets) - set(test_ls))
        vrng = np.random.default_rng(val_seed + fold)
        val_ls = sorted(remaining[i] for i in vrng.choice(len(remaining), 4, replace=False))
        train_ls = sorted(set(remaining) - set(val_ls))
        def tracks(names):
            return sorted(t for name in names for t in grouped[name])
        folds.append({
            "fold": fold,
            "train_lead_sheets": train_ls,
            "val_lead_sheets": val_ls,
            "test_lead_sheets": test_ls,
            "train_tracks": tracks(train_ls),
            "val_tracks": tracks(val_ls),
            "test_tracks": tracks(test_ls),
            "n_train_lead_sheets": len(train_ls),
            "n_val_lead_sheets": len(val_ls),
            "n_test_lead_sheets": len(test_ls),
            "n_train": len(tracks(train_ls)),
            "n_val": len(tracks(val_ls)),
            "n_test": len(tracks(test_ls)),
        })
    return {
        "split_type": "5fold_outer_test_by_lead_sheet_v2",
        "algorithm_version": "stage55_song_split_v2_2_style_balanced_outer",
        "outer_seed": outer_seed,
        "validation_seed_base": val_seed,
        "n_folds": 5,
        "folds": folds,
    }


def audit_song_split_v2(manifest: dict, all_track_ids: set[str]) -> dict:
    problems = []
    test_song_counts: Counter = Counter()
    test_track_counts: Counter = Counter()
    fold_rows = []
    for row in manifest["folds"]:
        sets = {k: set(row[f"{k}_tracks"]) for k in ("train", "val", "test")}
        songs = {k: set(row[f"{k}_lead_sheets"]) for k in ("train", "val", "test")}
        if any(sets[a] & sets[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
            problems.append(f"fold {row['fold']}: track leakage")
        if any(songs[a] & songs[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
            problems.append(f"fold {row['fold']}: lead-sheet leakage")
        if set.union(*sets.values()) != all_track_ids:
            problems.append(f"fold {row['fold']}: incomplete track coverage")
        if [len(songs[k]) for k in ("train", "val", "test")] != [20, 4, 6]:
            problems.append(f"fold {row['fold']}: wrong lead-sheet counts")
        test_song_counts.update(songs["test"])
        test_track_counts.update(sets["test"])
        fold_rows.append({
            "fold": row["fold"],
            "lead_sheet_counts": {k: len(songs[k]) for k in songs},
            "track_counts": {k: len(sets[k]) for k in sets},
        })
    bad_songs = {k: v for k, v in test_song_counts.items() if v != 1}
    bad_tracks = {k: v for k, v in test_track_counts.items() if v != 1}
    if len(test_song_counts) != 30 or bad_songs:
        problems.append("outer test lead sheets do not form an exact partition")
    if set(test_track_counts) != all_track_ids or bad_tracks:
        problems.append("outer test tracks do not form an exact partition")
    return {
        "pass": not problems,
        "problems": problems,
        "n_unique_outer_test_lead_sheets": len(test_song_counts),
        "n_unique_outer_test_tracks": len(test_track_counts),
        "all_test_lead_sheets_exactly_once": len(test_song_counts) == 30 and not bad_songs,
        "all_test_tracks_exactly_once": set(test_track_counts) == all_track_ids and not bad_tracks,
        "per_fold": fold_rows,
    }
