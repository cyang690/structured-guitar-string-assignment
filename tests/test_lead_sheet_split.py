import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from data.lead_sheet_split import audit_song_split_v2, generate_song_split_v2  # noqa: E402


def synthetic_tracks():
    return [f"{p:02d}_Song{s:02d}_{mode}" for s in range(30)
            for p in range(6) for mode in ("solo", "comp")]


def test_song_split_v2_is_deterministic_and_exact_outer_partition():
    tids = synthetic_tracks()
    a = generate_song_split_v2(tids)
    b = generate_song_split_v2(tids)
    assert a == b
    audit = audit_song_split_v2(a, set(tids))
    assert audit["pass"]
    assert audit["n_unique_outer_test_lead_sheets"] == 30
    assert audit["n_unique_outer_test_tracks"] == 360


def test_each_fold_has_preregistered_sizes_and_no_leakage():
    manifest = generate_song_split_v2(synthetic_tracks())
    for fold in manifest["folds"]:
        assert (fold["n_train_lead_sheets"], fold["n_val_lead_sheets"],
                fold["n_test_lead_sheets"]) == (20, 4, 6)
        assert (fold["n_train"], fold["n_val"], fold["n_test"]) == (240, 48, 72)
        assert not (set(fold["train_tracks"]) & set(fold["test_tracks"]))
