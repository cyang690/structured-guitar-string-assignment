"""Deterministic ergonomic fingering route for the Stage 7 product UI.

This is a deployment post-processor, not a held-out research result. It keeps
detected pitches/onsets fixed and minimizes a stronger playability cost.
"""
from __future__ import annotations

from collections import OrderedDict

from src.baselines.chord_dp import enumerate_states, viterbi

EASY_PLAY_VERSION = "easy-play-v1"
EASY_PLAY_WEIGHTS = {
    "w_span": 4.0,
    "allowed_span": 3,
    "w_high": 0.25,
    "w_open": -0.15,
    "w_move": 2.0,
    "w_jump": 6.0,
    "jump_thresh": 4.0,
    "w_string": 0.75,
}


def _prediction_row(event: dict, event_idx: int, string: int, fret: int) -> dict:
    return {"event_idx": event_idx, "chord_group": event["chord_group"],
            "pitch": event["pitch"], "true_string": event.get("string", -1),
            "pred_string": int(string), "pred_fret": int(fret)}


def predict_easy_play(events: list[dict], fallback: list[dict]) -> tuple[list[dict], dict]:
    """Optimize contiguous playable chord groups; preserve fallback elsewhere."""
    if len(events) != len(fallback):
        raise ValueError("events and fallback prediction length mismatch")
    result = [dict(row) for row in fallback]
    groups: OrderedDict[int, list[int]] = OrderedDict()
    for i, event in enumerate(events):
        groups.setdefault(int(event["chord_group"]), []).append(i)

    optimized_groups = optimized_events = 0
    segment: list[tuple[list[int], list[int], list[dict]]] = []

    def solve_segment() -> None:
        nonlocal optimized_groups, optimized_events
        if not segment:
            return
        pitches = [item[1] for item in segment]
        states = [item[2] for item in segment]
        path, _ = viterbi(pitches, states, EASY_PLAY_WEIGHTS)
        for (indices, _, candidates), state_idx in zip(segment, path):
            state = candidates[state_idx]
            for offset, original_idx in enumerate(indices):
                string, fret = state["assign"][offset]
                result[original_idx] = _prediction_row(
                    events[original_idx], original_idx, string, fret)
                optimized_events += 1
            optimized_groups += 1
        segment.clear()

    for indices in groups.values():
        pitches = [int(events[i]["pitch"]) for i in indices]
        try:
            states = enumerate_states(pitches) if len(indices) <= 6 else []
        except ValueError:
            states = []
        if states:
            segment.append((indices, pitches, states))
        else:
            solve_segment()
    solve_segment()
    return result, {
        "version": EASY_PLAY_VERSION,
        "role": "deployment ergonomic post-processor; no held-out score claimed",
        "weights": dict(EASY_PLAY_WEIGHTS),
        "optimized_groups": optimized_groups,
        "optimized_events": optimized_events,
        "fallback_events": len(events) - optimized_events,
    }
