"""S3.1: legal_strings.py 单元测试。

覆盖总计划 4.1 节要求的边界: 空弦、单一合法弦、多个合法弦、范围边界。
"""
import os
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.legal_strings import (  # noqa: E402
    OPEN_PITCH, N_STRINGS, MIN_FRET, MAX_FRET,
    legal_strings, legal_mask, is_playable, fret_of,
)


# ---------------------------------------------------------------
# 1. 常量
# ---------------------------------------------------------------

class TestConstants:
    def test_open_pitch(self):
        assert OPEN_PITCH == [64, 59, 55, 50, 45, 40]

    def test_six_strings(self):
        assert N_STRINGS == 6

    def test_fret_range(self):
        assert MIN_FRET == 0
        assert MAX_FRET == 24


# ---------------------------------------------------------------
# 2. 空弦音 (总计划: 空弦)
# ---------------------------------------------------------------

class TestOpenStrings:
    def test_high_e_open(self):
        """pitch=64: 高音 E 空弦音, 弦0品0 (且 6 根弦都可弹, 品0-24)。"""
        cands = legal_strings(64)
        assert (0, 0) in cands
        assert len(cands) == 6  # 弦0品0 ... 弦5品24
        assert cands == [(0, 0), (1, 5), (2, 9), (3, 14), (4, 19), (5, 24)]

    def test_low_e_open(self):
        """pitch=40: 低音 E 空弦, 弦5品0。"""
        assert legal_strings(40) == [(5, 0)]

    def test_all_open_strings(self):
        """6 根空弦音在其对应弦上为 fret=0。"""
        for s in range(6):
            cands = legal_strings(OPEN_PITCH[s])
            assert (s, 0) in cands
            # 该弦在候选中只出现一次, 且品位为 0
            same_string = [f for (cs, f) in cands if cs == s]
            assert same_string == [0]


# ---------------------------------------------------------------
# 3. 单一合法弦 (总计划: 单一合法弦)
# ---------------------------------------------------------------

class TestSingleCandidate:
    def test_pitch_41_only_low_e_first_fret(self):
        """pitch=41 只在低音 E 弦(40)上为 1 品。"""
        assert legal_strings(41) == [(5, 1)]

    def test_pitch_88_only_high_e_24th_fret(self):
        """pitch=88 只在高音 E 弦(64)上为 24 品。"""
        assert legal_strings(88) == [(0, 24)]

    def test_pitch_87_two_candidates(self):
        """pitch=87: 弦0品23, 弦1品28(超24非法) -> 只有 (0,23)。"""
        assert legal_strings(87) == [(0, 23)]


# ---------------------------------------------------------------
# 4. 多个合法弦 (总计划: 多个合法弦)
# ---------------------------------------------------------------

class TestMultipleCandidates:
    def test_g_open_four_strings(self):
        """pitch=55 (G3 空弦): 弦2品0/弦3品5/弦4品10/弦5品15。"""
        assert legal_strings(55) == [(2, 0), (3, 5), (4, 10), (5, 15)]

    def test_pitch_60_five_strings(self):
        """pitch=60: 弦1品1/弦2品5/弦3品10/弦4品15/弦5品20。"""
        assert legal_strings(60) == [(1, 1), (2, 5), (3, 10), (4, 15), (5, 20)]

    def test_all_candidates_have_correct_fret(self):
        """任意音高的每个候选都满足 fret == pitch - open_pitch[string]。"""
        for pitch in range(40, 89):
            for s, f in legal_strings(pitch):
                assert f == pitch - OPEN_PITCH[s]
                assert 0 <= f <= 24

    def test_candidates_sorted_by_string(self):
        for pitch in range(40, 89):
            strings = [s for s, _ in legal_strings(pitch)]
            assert strings == sorted(strings)


# ---------------------------------------------------------------
# 5. 范围边界 (总计划: 范围边界)
# ---------------------------------------------------------------

class TestRangeBoundaries:
    def test_below_lowest_unplayable(self):
        """pitch=39 低于最低空弦(40): 无法演奏。"""
        assert legal_strings(39) == []
        assert not is_playable(39)

    def test_above_highest_unplayable(self):
        """pitch=89 超过最高音 64+24=88: 无法演奏。"""
        assert legal_strings(89) == []
        assert not is_playable(89)

    def test_fret_24_is_legal(self):
        """恰好 24 品合法 (低音E弦弹64=24品, 高音E弦弹88=24品)。"""
        assert (5, 24) in legal_strings(64)
        assert (0, 24) in legal_strings(88)

    def test_fret_25_is_illegal(self):
        """25 品非法: 65 在低音E弦上 25 品应被排除。"""
        assert (5, 25) not in legal_strings(65)


# ---------------------------------------------------------------
# 6. legal_mask / fret_of / 一致性
# ---------------------------------------------------------------

class TestMaskAndHelpers:
    def test_mask_matches_strings(self):
        """legal_mask 与 legal_strings 完全一致。"""
        for pitch in range(38, 92):
            mask = legal_mask(pitch)
            cands = legal_strings(pitch)
            cand_strings = {s for s, _ in cands}
            assert len(mask) == 6
            for s in range(6):
                assert mask[s] == (s in cand_strings)

    def test_fret_of(self):
        assert fret_of(51, 4) == 6   # A 弦, 6 品
        assert fret_of(51, 5) == 11  # 低音 E 弦, 11 品

    def test_deterministic(self):
        """相同输入始终得到相同输出。"""
        assert legal_strings(55) == legal_strings(55)
        assert legal_mask(60) == legal_mask(60)

    def test_guitarset_observed_range_playable(self):
        """Stage 2 实测音域 40-72 应全部可演奏。"""
        for pitch in range(40, 73):
            assert is_playable(pitch), f"pitch {pitch} 意外不可演奏"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
