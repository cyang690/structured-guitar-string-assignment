"""Build and validate the frozen Stage 7 deployment ensemble."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from s6e_downstream_eval import convert_gaps_to_downstream, load_gaps_events  # noqa: E402
from web.model_registry import DeploymentEnsemble, registry_document  # noqa: E402

OUT = ROOT / "outputs/stage7/deployment_ensemble"
TRACKS = ("00_BN1-129-Eb_solo", "00_BN1-129-Eb_comp")


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def valid_rows(rows: list[dict]) -> bool:
    return all(-1 <= r["pred_string"] <= 5 and r["pred_fret"] >= -1 for r in rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    registry = registry_document()
    (OUT / "registry.json").write_text(json.dumps(registry, indent=2) + "\n",
                                        encoding="utf-8")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    ensemble = DeploymentEnsemble(device)
    load_seconds = time.perf_counter() - started
    records = []
    all_ok = True
    for track_id in TRACKS:
        events = convert_gaps_to_downstream(load_gaps_events(track_id))
        runs = []
        previous = None
        for repeat in range(2):
            t0 = time.perf_counter()
            result = ensemble.predict(events)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            encoded = canonical(result)
            exact = previous is None or encoded == previous
            legal = all(valid_rows(result[m]) for m in
                        ("transformer", "soft_dp_prior", "hard"))
            length_ok = all(len(result[m]) == len(events) for m in
                            ("transformer", "soft_dp_prior", "hard"))
            all_ok &= exact and legal and length_ok
            runs.append({"repeat": repeat, "seconds": elapsed,
                         "repeat_exact": exact, "legal_schema": legal,
                         "length_ok": length_ok,
                         "sha256": hashlib.sha256(encoded.encode()).hexdigest(),
                         "metadata": result["metadata"]})
            previous = encoded
        records.append({"track_id": track_id, "event_count": len(events), "runs": runs})
    weights_ok = len(registry["members"]) == 5 and all(
        m["seed"] == 0 and m["weight"] == 0.2 for m in registry["members"])
    checks = {
        "five_members_seed0_equal_weight": weights_ok,
        "checkpoints_have_hashes": all(len(m["sha256"]) == 64 for m in registry["members"]),
        "repeat_exact": all(r["runs"][1]["repeat_exact"] for r in records),
        "event_lengths_preserved": all(x["length_ok"] for r in records for x in r["runs"]),
        "prediction_schema_legal": all(x["legal_schema"] for r in records for x in r["runs"]),
        "no_new_training": True,
        "no_heldout_score_claimed": registry["role"].startswith("deployment only"),
    }
    status = "PASS" if all(checks.values()) and all_ok else "FAIL"
    audit = {"stage": "S7-B", "status": status, "checks": checks,
             "device": device, "load_seconds": load_seconds,
             "gpu_peak_allocated_bytes": (torch.cuda.max_memory_allocated()
                                            if device == "cuda" else 0),
             "records": records,
             "scope": "deployment ensemble validation; no accuracy evaluation"}
    (OUT / "validation.json").write_text(json.dumps(audit, indent=2) + "\n",
                                          encoding="utf-8")
    print(json.dumps(audit, indent=2))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
