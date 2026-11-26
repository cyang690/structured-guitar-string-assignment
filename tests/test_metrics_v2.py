"""Stage 5.5-B: version 2 macro-F1 definitions and legacy compatibility."""
import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from evaluation.metrics import (  # noqa: E402
    confusion_strings,
    macro_f1,
    macro_f1_legacy,
    macro_f1_pooled_six_class,
    macro_f1_supported,
)


def test_legacy_alias_preserves_frozen_definition():
    C = confusion_strings([1, 1, 2], [1, 2, 2])
    expected = (2 / 3 + 2 / 3 + 4) / 6
    assert macro_f1_legacy(C) == pytest.approx(expected)
    assert macro_f1(C) == pytest.approx(expected)


def test_supported_macro_ignores_gt_absent_classes():
    # Classes 1 and 2 are supported and each has F1=2/3. The other four classes
    # do not enter the track-level average.
    C = confusion_strings([1, 1, 2], [1, 2, 2])
    assert macro_f1_supported(C) == pytest.approx(2 / 3)


def test_supported_macro_counts_a_missed_supported_class_as_zero():
    # Class 0: tp=1, fn=1 -> F1=2/3. Class 1 is present in GT but never
    # predicted -> F1=0. Supported-class macro=(2/3+0)/2=1/3.
    C = confusion_strings([0, 0, 1], [0, 4, 4])
    assert macro_f1_supported(C) == pytest.approx(1 / 3)


def test_false_positive_on_gt_absent_class_is_not_rewarded():
    # Only class 0 is supported: tp=1, fn=1 -> F1=2/3. Predicting class 4 is
    # already reflected by class 0's false negative; absent class 4 is skipped.
    C = confusion_strings([0, 0], [0, 4])
    assert macro_f1_supported(C) == pytest.approx(2 / 3)


def test_pooled_six_class_uses_zero_for_undefined_classes():
    # Class 0 F1=2/3, class 4 F1=0, four undefined classes=0.
    C = confusion_strings([0, 0], [0, 4])
    assert macro_f1_pooled_six_class(C) == pytest.approx((2 / 3) / 6)


def test_pooled_six_class_perfect_when_all_six_classes_are_present():
    C = confusion_strings(list(range(6)), list(range(6)))
    assert macro_f1_supported(C) == pytest.approx(1.0)
    assert macro_f1_pooled_six_class(C) == pytest.approx(1.0)


def test_empty_confusion_is_safe_and_distinguishes_legacy():
    C = np.zeros((6, 6), dtype=np.int64)
    assert macro_f1_legacy(C) == pytest.approx(1.0)
    assert macro_f1_supported(C) == pytest.approx(0.0)
    assert macro_f1_pooled_six_class(C) == pytest.approx(0.0)
