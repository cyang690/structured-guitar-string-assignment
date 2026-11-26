"""Lowest-fret baseline（最弱规则）。

逐音符独立决策: 在能演奏该音高的所有合法弦中，选品位最低的。
不看前后音符，不检查和弦冲突（可能把同和弦两音分到同一根弦）。

平局规则: 品位相同时选弦编号小者（确定性 tie-break，保证可复现）。
"""
from __future__ import annotations

from .legal_strings import legal_strings, fret_of


def predict_string(pitch: int) -> tuple[int, int] | None:
    """返回 (pred_string, pred_fret)；音高不可演奏返回 None。

    选品位最低的候选；品位并列时弦编号小者优先
    （legal_strings 已按弦编号 0->5 排序，min 取首个即满足 tie-break）。
    """
    cands = legal_strings(pitch)
    if not cands:
        return None
    # 按 (fret, string) 取最小：品位最低优先，其次弦编号最小
    best = min(cands, key=lambda sf: (sf[1], sf[0]))
    return best  # (string, fret)


def predict_track(events: list[dict]) -> list[dict]:
    """对一段 track 的事件列表做预测。

    events 需含 pitch / string(真值) / fret(真值)。
    返回每个事件的预测记录（保留真值用于后续评价）。
    """
    predictions = []
    for idx, ev in enumerate(events):
        pred = predict_string(ev["pitch"])
        if pred is None:
            pred_string, pred_fret, legal = -1, -1, False
        else:
            pred_string, pred_fret = pred
            legal = True
        predictions.append({
            "event_idx": idx,
            "pitch": ev["pitch"],
            "onset": ev["onset"],
            "chord_group": ev["chord_group"],
            "chord_size": ev["chord_size"],
            "pred_string": pred_string,
            "pred_fret": pred_fret,
            "true_string": ev["string"],
            "true_fret": ev["fret"],
            "legal": legal,
        })
    return predictions
