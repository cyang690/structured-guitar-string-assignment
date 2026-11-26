"""position_analysis 单元测试：手算 Δ 分布、轮廓相关与分类标签。"""
import os
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from evaluation.position_analysis import pearson_r, track_position_report  # noqa: E402


def _ev(ts, tf, ps, pf):
    return {"true_string": ts, "true_fret": tf, "pred_string": ps, "pred_fret": pf}


def test_exact_when_all_match():
    preds = [_ev(1, 5, 1, 5), _ev(0, 0, 0, 0), _ev(2, 8, 2, 8)]
    rep = track_position_report(preds)
    assert rep["label"] == "exact"
    assert rep["n_mismatch"] == 0
    assert rep["top_mode"] is None
    assert rep["contour_r"] == pytest.approx(1.0)


def test_pure_parallel_shift_is_dominant():
    # 同一手型平移: 弦+1 品+5 (两事件同模式)
    preds = [_ev(1, 5, 2, 10), _ev(1, 7, 2, 12), _ev(0, 3, 1, 8)]
    rep = track_position_report(preds)
    assert rep["n_mismatch"] == 3
    assert rep["top_mode"] == (1, 5)
    assert rep["top_mode_share"] == pytest.approx(1.0)
    assert rep["within1_share"] == pytest.approx(1.0)
    assert rep["label"] == "dominant_shift"
    assert rep["contour_r"] == pytest.approx(1.0)  # 轮廓形状完全保留


def test_shifted_contour_keeps_high_correlation():
    # GT 品位 [5,7,9] -> 预测 [10,12,14]: 平移+扰动, r 应接近 1
    preds = [_ev(1, 5, 2, 10), _ev(1, 7, 2, 12), _ev(1, 9, 2, 14)]
    rep = track_position_report(preds)
    assert rep["contour_r"] > 0.99
    assert rep["label"] == "dominant_shift"


def test_scattered_mismatches():
    # 4 个分歧事件 4 种不同 Δ 模式, 轮廓被破坏
    preds = [_ev(1, 5, 0, 0), _ev(1, 7, 2, 12), _ev(2, 9, 4, 4), _ev(0, 2, 5, 2),
             _ev(1, 6, 1, 6)]  # 1 个一致事件
    rep = track_position_report(preds)
    assert rep["n_mismatch"] == 4
    assert rep["top_mode_share"] == pytest.approx(0.25)
    assert rep["label"] == "scattered"
    assert rep["contour_r"] < 0.5


def test_mixed_band():
    # 3 个分歧: 2 个同模式 (2/3=0.667 dominant), 改成 0.3-0.5 区间: 5 分歧 2 同模式=0.4
    preds = [_ev(1, 5, 2, 10), _ev(1, 7, 2, 12), _ev(2, 9, 3, 3),
             _ev(0, 2, 5, 2), _ev(1, 6, 0, 1), _ev(1, 8, 1, 8)]
    rep = track_position_report(preds)
    assert rep["top_mode_share"] == pytest.approx(0.4)
    assert rep["label"] == "mixed"


def test_pearson_zero_variance_returns_none():
    assert pearson_r([3.0, 3.0, 3.0], [1.0, 2.0, 3.0]) is None
    assert pearson_r([1.0, 2.0], [1.0, 2.0]) == pytest.approx(1.0)
    assert pearson_r([1.0, 2.0], [2.0, 1.0]) == pytest.approx(-1.0)
