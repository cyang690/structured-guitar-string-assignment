"""Legal strings."""
from __future__ import annotations

# 弦 0..5 的空弦 MIDI 音高
OPEN_PITCH = [64, 59, 55, 50, 45, 40]
N_STRINGS = 6
MIN_FRET = 0
MAX_FRET = 24


def legal_strings(pitch: int) -> list[tuple[int, int]]:
    """返回音高 pitch 的所有合法 (string, fret)，按 string 0->5 排序。

    例: pitch=55 -> [(2, 0), (3, 5), (4, 10), (5, 15)]
    """
    candidates = []
    for s in range(N_STRINGS):
        fret = pitch - OPEN_PITCH[s]
        if MIN_FRET <= fret <= MAX_FRET:
            candidates.append((s, fret))
    return candidates


def legal_mask(pitch: int) -> list[bool]:
    """返回长度 6 的 bool 列表，True 表示该弦可演奏此音高。"""
    return [MIN_FRET <= (pitch - OPEN_PITCH[s]) <= MAX_FRET for s in range(N_STRINGS)]


def is_playable(pitch: int) -> bool:
    """音高是否至少有一根弦可演奏。"""
    return any(legal_mask(pitch))


def fret_of(pitch: int, string: int) -> int:
    """给定弦，返回品位（不检查合法性；调用方需先用 legal_strings 确认）。"""
    return pitch - OPEN_PITCH[string]
