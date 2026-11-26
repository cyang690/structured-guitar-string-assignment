"""S3.5: metrics.py 单元测试（手算混淆矩阵与指标值）。"""
import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from evaluation.metrics import confusion_strings, string_accuracy, macro_f1  # noqa: E402


class TestConfusion:
    def test_basic(self):
        C = confusion_strings([0, 1, 1, 5], [0, 1, 2, 5])
        assert C[0, 0] == 1 and C[1, 1] == 1 and C[1, 2] == 1 and C[5, 5] == 1
        assert C.sum() == 4

    def test_empty(self):
        assert confusion_strings([], []).sum() == 0

    def test_length_mismatch(self):
        with pytest.raises(AssertionError):
            confusion_strings([0], [])


class TestAccuracy:
    def test_all_correct(self):
        C = confusion_strings([0, 3, 5], [0, 3, 5])
        assert string_accuracy(C) == pytest.approx(1.0)

    def test_partial(self):
        # 3 对 1 错 -> 0.75
        C = confusion_strings([0, 1, 1, 5], [0, 1, 2, 5])
        assert string_accuracy(C) == pytest.approx(0.75)

    def test_empty_safe(self):
        assert string_accuracy(np.zeros((6, 6), dtype=np.int64)) == 0.0


class TestMacroF1:
    def test_perfect(self):
        C = confusion_strings([0, 1, 5], [0, 1, 5])
        assert macro_f1(C) == pytest.approx(1.0)

    def test_hand_computed(self):
        """GT=[1,1,2], pred=[1,2,2]:
        弦1: tp=1, fp=0, fn=1 -> P=1, R=0.5, F1=2/3
        弦2: tp=1, fp=1, fn=0 -> P=0.5, R=1, F1=2/3
        其余弦 GT 无支撑且未预测 -> 1.0
        macro = (2/3 + 2/3 + 4*1) / 6 = 5.333.../6 = 0.8889
        """
        C = confusion_strings([1, 1, 2], [1, 2, 2])
        assert macro_f1(C) == pytest.approx((2 / 3 + 2 / 3 + 4) / 6)

    def test_fp_on_unsupported_string(self):
        """GT=[0,0], pred=[0,4]:
        弦0: tp=1, fp=0, fn=1 -> P=1, R=0.5, F1=2/3
        弦4: GT 无支撑但有预测(fp=1) -> F1=0.0
        其余弦 GT 无支撑且未预测 -> 1.0
        macro = (2/3 + 0 + 4) / 6 = 0.7778
        """
        C = confusion_strings([0, 0], [0, 4])
        assert macro_f1(C) == pytest.approx((2 / 3 + 0.0 + 4) / 6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
