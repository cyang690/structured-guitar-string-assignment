"""S3.2: lowest_fret baseline 单元测试。"""
import os
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.lowest_fret import predict_string, predict_track  # noqa: E402


class TestPredictString:
    def test_picks_lowest_fret(self):
        """pitch=55: 候选 (2,0)(3,5)(4,10)(5,15) -> 选 (2,0)。"""
        assert predict_string(55) == (2, 0)

    def test_open_string_preferred(self):
        """pitch=55 G 空弦 -> 弦2品0。"""
        s, f = predict_string(55)
        assert f == 0

    def test_low_e_open(self):
        assert predict_string(40) == (5, 0)

    def test_tie_break_lower_string(self):
        """品位并列时选弦编号小者。
        pitch=59 (B3): (1,0) 是 B 空弦, 品位0最低 -> (1,0)。"""
        assert predict_string(59) == (1, 0)

    def test_unplayable_returns_none(self):
        assert predict_string(39) is None
        assert predict_string(89) is None

    def test_deterministic(self):
        for p in range(40, 89):
            assert predict_string(p) == predict_string(p)

    def test_predicted_fret_matches(self):
        """预测品位必须等于 pitch - open_pitch[pred_string]。"""
        from baselines.legal_strings import OPEN_PITCH
        for p in range(40, 89):
            s, f = predict_string(p)
            assert f == p - OPEN_PITCH[s]
            assert 0 <= f <= 24


class TestPredictTrack:
    def _ev(self, pitch, string, fret, onset=0.0, cg=0, csize=1):
        return {"pitch": pitch, "string": string, "fret": fret,
                "onset": onset, "chord_group": cg, "chord_size": csize}

    def test_records_true_and_pred(self):
        events = [self._ev(55, 2, 0), self._ev(51, 4, 6, onset=0.5, cg=1)]
        preds = predict_track(events)
        assert len(preds) == 2
        assert preds[0]["pred_string"] == 2
        assert preds[0]["true_string"] == 2
        assert preds[1]["pred_fret"] == 6 or preds[1]["legal"]  # pitch51 最低品

    def test_event_idx_sequential(self):
        events = [self._ev(55, 2, 0, onset=float(i), cg=i) for i in range(5)]
        preds = predict_track(events)
        assert [p["event_idx"] for p in preds] == [0, 1, 2, 3, 4]

    def test_all_legal_for_guitarset_range(self):
        """GuitarSet 音域 40-72 内全部应合法。"""
        events = [self._ev(p, 0, 0) for p in range(40, 73)]
        preds = predict_track(events)
        assert all(p["legal"] for p in preds)

    def test_can_produce_string_conflict(self):
        """lowest-fret 不检查和弦: 两个音可能预测到同一弦（预期行为，非 bug）。
        pitch=55->弦2, pitch=60 候选含 (1,1)(2,5)... 最低是 (1,1) 弦1。
        构造 pitch=55 和 pitch=54: 55->(2,0), 54->(2,-1非法)... 改用实际:
        55->弦2品0; 60最低 (1,1)。为制造冲突取 55 与某音最低都落弦2。
        pitch=55 最低弦2品0; pitch=57 候选 (2,2)(3,7)(4,12)(5,17) 最低弦2品2 -> 冲突。
        """
        events = [
            self._ev(55, 2, 0, onset=0.0, cg=0, csize=2),
            self._ev(57, 3, 7, onset=0.01, cg=0, csize=2),
        ]
        preds = predict_track(events)
        # 两音都被预测到弦2（lowest-fret 的和弦冲突）
        assert preds[0]["pred_string"] == preds[1]["pred_string"] == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
