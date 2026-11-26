"""S5.5-I-B: build fold-local validation/test min-marginal cost caches."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines.data_io import load_tracks  # noqa: E402
from baselines.dp_marginal import build_track_prior  # noqa: E402

OUT = ROOT / "outputs/stage5_5"
CACHE = OUT / "song_soft_priors"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_cache(tracks, tids, weights, path):
    all_tids, all_eidx, all_costs, all_legal = [], [], [], []
    started = time.time()
    for number, tid in enumerate(sorted(tids), 1):
        result = build_track_prior(tracks[tid], weights, tau=1.0)
        n = len(tracks[tid])
        all_tids.extend([tid] * n)
        all_eidx.extend(range(n))
        all_costs.append(result["costs"])
        all_legal.append(result["legal_mask"])
        if number % 24 == 0 or number == len(tids):
            print(f"{path.name}: {number}/{len(tids)} tracks", flush=True)
    np.savez_compressed(
        path,
        track_ids=np.asarray(all_tids, dtype=object),
        event_idx=np.asarray(all_eidx, dtype=np.int32),
        costs=np.concatenate(all_costs).astype(np.float64),
        legal_mask=np.concatenate(all_legal).astype(bool),
    )
    return {"tracks": len(tids), "events": len(all_tids),
            "elapsed_sec": time.time() - started, "bytes": path.stat().st_size,
            "sha256": sha(path)}


def audit_cache(path, expected_tracks, expected_events):
    data = np.load(path, allow_pickle=True)
    tids, eidx, costs, legal = (data[k] for k in ("track_ids", "event_idx", "costs", "legal_mask"))
    finite = np.isfinite(costs)
    per_track_indices = {}
    for tid in sorted(set(tids.tolist())):
        idx = eidx[tids == tid]
        per_track_indices[tid] = (len(idx), int(idx.min()), int(idx.max()), len(set(idx.tolist())))
    return {
        "shape_ok": costs.shape == legal.shape == (expected_events, 6),
        "row_count_ok": len(tids) == len(eidx) == expected_events,
        "track_count_ok": len(set(tids.tolist())) == expected_tracks,
        "finite_equals_legal": bool(np.array_equal(finite, legal)),
        "every_event_has_legal": bool(legal.any(axis=1).all()),
        "legal_costs_finite": bool(np.isfinite(costs[legal]).all()),
        "illegal_costs_inf": bool(np.isposinf(costs[~legal]).all()),
        "event_indices_contiguous": all(n == unique == hi + 1 and lo == 0
                                         for n, lo, hi, unique in per_track_indices.values()),
    }


def main():
    protocol = json.loads((OUT / "song_soft_protocol.json").read_text(encoding="utf-8"))
    if not protocol.get("pass"):
        raise RuntimeError("S5.5-I-A protocol did not pass")
    split = json.loads((ROOT / "data/processed/splits_song_v2.json").read_text(encoding="utf-8"))
    weight_rows = json.loads((OUT / "song_dp_weights_by_fold.json").read_text(encoding="utf-8"))["folds"]
    weights = {row["fold"]: row["best_weights"] for row in weight_rows}
    tracks = load_tracks()
    CACHE.mkdir(parents=True, exist_ok=True)
    entries = []
    for fold in split["folds"]:
        k = fold["fold"]
        for part in ("val", "test"):
            tids = fold[f"{part}_tracks"]
            expected_events = sum(len(tracks[tid]) for tid in tids)
            path = CACHE / f"fold{k}_{part}_costs.npz"
            build = build_cache(tracks, tids, weights[k], path)
            checks = audit_cache(path, len(tids), expected_events)
            entries.append({"fold": k, "partition": part, "path": path.relative_to(ROOT).as_posix(),
                            "weights": weights[k], **build, "checks": checks,
                            "pass": all(checks.values())})
    audit = {
        "stage": "S5.5-I-B", "pass": all(row["pass"] for row in entries),
        "entries": entries,
        "totals": {"caches": len(entries),
                   "track_fold_partitions": sum(row["tracks"] for row in entries),
                   "events": sum(row["events"] for row in entries)},
        "test_labels_used": False,
        "note": "costs depend only on event inputs and fold-local validation-selected DP weights",
    }
    (OUT / "song_soft_prior_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"pass": audit["pass"], **audit["totals"],
                      "failed": [f"fold{x['fold']}_{x['partition']}" for x in entries if not x["pass"]]}))
    if not audit["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
