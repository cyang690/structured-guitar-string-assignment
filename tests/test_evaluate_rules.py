"""S3.7: evaluate_rules 手算小用例测试。

Track A:
  e0 (cg0, size1): pitch64 true S0/F0, pred S0/F0            -> 对
  e1 (cg1, size2): pitch59 true S1/F0, pred S1/F0            -> 对
  e2 (cg1, size2): pitch55 true S2/F0, pred S3/F5            -> 错弦 (合法: 55-50=5)
  e3 (cg2, size1): pitch67 true S0/F3, pred S0/F3            -> 对
Track B:
  e4 (cg0, size2): pitch62 true S1/F3, pred S1/F3            -> 对
  e5 (cg0, size2): pitch66 true S0/F2, pred S1/F7            -> 错 + 同弦冲突
  (66 在 S1: 66-59=7 合法; 与 e4 撞 S1)

手算汇总:
  acc = 4/6 = 0.6667
  macro_f1: s0 P=1 R=2/3 F1=0.8; s1 P=2/3 R=1 F1=0.8; s2 F1=0; s3 有预测无GT F1=0;
            s4/s5 无关 1.0 -> (0.8+0.8+0+0+1+1)/6 = 0.6
  chord_exact (size>=2): cg1 e1对e2错; cgB e4对e5错 -> 0/2 = 0
  conflict: 0/2 (A) + 1/1 (B) -> 1/2 = 0.5
  span_violation: cg1 预测 frets (0,5) span 5 > 4 -> 1; cgB (3,7) span 4 -> 0
                  -> 1/2 = 0.5
  shifts (Track A: cg0 med0 -> cg1 med2.5 -> cg2 med3): [2.5, 0.5] mean=1.5
  large_shift (>5): 0
  invalid: 0
"""
import os
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from evaluation.evaluate_rules import evaluate_predictions  # noqa: E402


def _ev(idx, pitch, onset, cg, size, ts, tf, ps, pf):
    return {"event_idx": idx, "pitch": pitch, "onset": onset,
            "chord_group": cg, "chord_size": size,
            "true_string": ts, "true_fret": tf,
            "pred_string": ps, "pred_fret": pf}


FIXTURE = {
    "A": [
        _ev(0, 64, 0.00, 0, 1, 0, 0, 0, 0),
        _ev(1, 59, 0.50, 1, 2, 1, 0, 1, 0),
        _ev(2, 55, 0.51, 1, 2, 2, 0, 3, 5),
        _ev(3, 67, 1.00, 2, 1, 0, 3, 0, 3),
    ],
    "B": [
        _ev(4, 62, 0.00, 0, 2, 1, 3, 1, 3),
        _ev(5, 66, 0.01, 0, 2, 0, 2, 1, 7),
    ],
}


class TestEvaluatePredictions:
    def test_hand_computed(self):
        m = evaluate_predictions(FIXTURE, ["A", "B"])
        assert m["string_accuracy"] == pytest.approx(4 / 6)
        assert m["macro_f1"] == pytest.approx(0.6)
        assert m["chord_exact_acc"] == pytest.approx(0.0)
        assert m["conflict_rate"] == pytest.approx(0.5)
        assert m["span_violation_rate"] == pytest.approx(0.5)
        assert m["mean_hand_shift"] == pytest.approx(1.5)
        assert m["large_shift_rate"] == pytest.approx(0.0)
        assert m["invalid_rate"] == pytest.approx(0.0)
        assert m["n_events"] == 6 and m["n_chord_groups"] == 2

    def test_perfect_predictions(self):
        """GT 即预测 (全部合法单音+和弦) -> 各率归零, exact=1。"""
        preds = {
            "T": [
                _ev(0, 64, 0.00, 0, 1, 0, 0, 0, 0),
                _ev(1, 59, 0.50, 1, 2, 1, 0, 1, 0),
                _ev(2, 55, 0.51, 1, 2, 2, 0, 2, 0),
            ],
        }
        m = evaluate_predictions(preds, ["T"])
        assert m["string_accuracy"] == 1.0
        assert m["macro_f1"] == 1.0
        assert m["chord_exact_acc"] == 1.0
        assert m["conflict_rate"] == 0.0
        assert m["mean_hand_shift"] == 0.0

    def test_invalid_detected(self):
        preds = {"T": [_ev(0, 64, 0.0, 0, 1, 0, 0, 0, 3)]}  # 64-64=0≠3 非法
        m = evaluate_predictions(preds, ["T"])
        assert m["invalid_rate"] == pytest.approx(1.0)
