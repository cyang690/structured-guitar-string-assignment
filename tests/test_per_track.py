"""S4.11: per_track 指标口径与 evaluate_mlp 聚合/schema 单元测试。

覆盖 STAGE4_PLAN §10 S4.11:
  _median 奇偶长度; track_metrics 手算 (conflict/exact/span/invalid/shift);
  aggregate CI 形状 + seed=0 可复现 + None 跳过; fold_mean;
  evaluate_mlp.seed_mean; predict_track 输出 schema 与合法性。
"""
import os
import sys

import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from evaluation.evaluate_mlp import predict_track, seed_mean  # noqa: E402
from evaluation.per_track import (  # noqa: E402
    METRICS, LARGE_SHIFT_THRESH, OPEN_PITCH, _median, aggregate, fold_mean,
    track_metrics,
)
from models.mlp import MLPModel  # noqa: E402


def _ev(cg, ts, ps, pf, pitch=None):
    """构造事件; 默认 pitch 与 pred_string/pred_fret 自洽 (合法)。"""
    if pitch is None:
        pitch = OPEN_PITCH[ps] + pf
    return {"chord_group": cg, "true_string": ts, "pred_string": ps,
            "pred_fret": pf, "pitch": pitch}


# ---------------------------------------------------------------- _median
def test_median_odd_even_single():
    assert _median([3]) == 3
    assert _median([4, 1, 3, 2]) == 2.5
    assert _median([1, 2, 3, 4]) == 2.5
    assert _median([5, 1, 2, 3, 4]) == 3


# ---------------------------------------------------------------- track_metrics
def test_monophonic_all_correct():
    preds = [_ev(0, 0, 0, 0), _ev(1, 1, 1, 2)]
    m = track_metrics(preds)
    assert m["string_accuracy"] == pytest.approx(1.0)
    assert m["macro_f1"] == pytest.approx(1.0)
    assert m["invalid_rate"] == pytest.approx(0.0)
    # 单音组: 三个和弦指标无定义
    assert m["conflict_rate"] is None
    assert m["chord_exact_acc"] is None
    assert m["span_violation_rate"] is None
    # 两组中位品 0 -> 2, 唯一换把
    assert m["mean_hand_shift"] == pytest.approx(2.0)
    assert m["large_shift_rate"] == pytest.approx(0.0)


def test_chord_conflict_exact_span():
    preds = [
        _ev(0, 2, 2, 5), _ev(0, 3, 3, 5),        # 无冲突, 无超跨, 全对 -> exact
        _ev(1, 2, 2, 0), _ev(1, 3, 2, 6),        # 同弦冲突 + 跨度 6>4, 不全对
    ]
    m = track_metrics(preds)
    assert m["conflict_rate"] == pytest.approx(0.5)
    assert m["span_violation_rate"] == pytest.approx(0.5)
    assert m["chord_exact_acc"] == pytest.approx(0.5)
    assert m["string_accuracy"] == pytest.approx(0.75)
    # 组中位: 5 -> 3 (两品 0,6 中位 3), shift 2
    assert m["mean_hand_shift"] == pytest.approx(2.0)


def test_invalid_rate_detects_inconsistent_fret():
    preds = [
        _ev(0, 0, 0, 0, pitch=64),                  # 合法: 64-64=0
        _ev(1, 0, 0, 0, pitch=70),                  # 非法: pred_fret 0 != 70-64=6
    ]
    m = track_metrics(preds)
    assert m["invalid_rate"] == pytest.approx(0.5)


def test_large_shift_rate():
    # 三个单音组, 中位品 0 -> 6 -> 0: 两次大换把 (>5 阈值, 6 算大)
    preds = [_ev(0, 1, 1, 0), _ev(1, 1, 1, 6), _ev(2, 1, 1, 0)]
    m = track_metrics(preds)
    assert LARGE_SHIFT_THRESH == 5.0
    assert m["large_shift_rate"] == pytest.approx(1.0)
    assert m["mean_hand_shift"] == pytest.approx(6.0)


def test_empty_track():
    m = track_metrics([])
    assert m["invalid_rate"] is None
    assert m["mean_hand_shift"] is None


# ---------------------------------------------------------------- aggregate
def test_aggregate_mean_ci_none_skip_and_reproducibility():
    rows = [
        {"a": 1.0, "b": None},
        {"a": 3.0, "b": 2.0},
        {"a": 2.0, "b": 2.0},
    ]
    r1 = aggregate(rows, metrics=["a", "b"])
    r2 = aggregate(rows, metrics=["a", "b"])
    assert r1["a"]["mean"] == pytest.approx(2.0)
    assert r1["a"]["n_defined"] == 3
    lo, hi = r1["a"]["ci95"]
    assert 1.0 <= lo <= 2.0 <= hi <= 3.0
    # b 只有两个定义样本, None 被跳过
    assert r1["b"]["mean"] == pytest.approx(2.0)
    assert r1["b"]["n_defined"] == 2
    # 常数序列 CI 退化为该常数
    assert r1["b"]["ci95"] == pytest.approx([2.0, 2.0])
    # seed=0 确定性: 两次调用逐位一致
    assert r1 == r2


def test_aggregate_all_none_metric():
    rows = [{"a": None}, {"a": None}]
    r = aggregate(rows, metrics=["a"])
    assert r["a"]["mean"] is None
    assert r["a"]["n_defined"] == 0
    assert "ci95" not in r["a"]


def test_fold_mean_skips_none():
    rows = [
        {"string_accuracy": 0.5, "macro_f1": None},
        {"string_accuracy": 0.7, "macro_f1": 0.3},
        {"string_accuracy": None, "macro_f1": 0.5},
    ]
    # 构造完整 METRICS 字段, 其余给 None
    full = [{**{m: None for m in METRICS}, **r} for r in rows]
    fm = fold_mean(full)
    assert fm["string_accuracy"] == pytest.approx(0.6)
    assert fm["macro_f1"] == pytest.approx(0.4)


# ---------------------------------------------------------------- seed_mean
def test_seed_mean_averages_and_skips_none():
    def seed(acc, f1):
        d = {m: None for m in METRICS}
        d["string_accuracy"] = acc
        d["macro_f1"] = f1
        return d
    per_seed = [seed(0.8, None), seed(0.6, 0.4), seed(None, 0.6)]
    out = seed_mean(per_seed)
    assert out["string_accuracy"] == pytest.approx(0.7)
    assert out["macro_f1"] == pytest.approx(0.5)
    # 未定义指标保持 None
    assert out["chord_exact_acc"] is None


# ---------------------------------------------------------------- predict_track schema
def _raw_event(pitch, string, cg, duration=0.2, beat_phase=0.1, chord_size=1):
    return {"pitch": pitch, "string": string, "chord_group": cg,
            "duration": duration, "beat_phase": beat_phase, "chord_size": chord_size,
            "onset": 0.01 * pitch}


def test_predict_track_schema_and_legality():
    events = [
        _raw_event(64, 0, 0), _raw_event(59, 1, 1), _raw_event(50, 3, 1),
        _raw_event(40, 5, 2),
    ]
    torch.manual_seed(0)
    model = MLPModel()
    model.eval()
    preds = predict_track(model, events, "cpu")
    assert len(preds) == len(events)
    for i, (e, p) in enumerate(zip(events, preds)):
        assert set(p) == {"event_idx", "chord_group", "pitch", "true_string",
                          "pred_string", "pred_fret"}
        assert p["event_idx"] == i
        assert p["chord_group"] == e["chord_group"]
        assert p["pitch"] == e["pitch"]
        assert p["true_string"] == e["string"]
        assert 0 <= p["pred_string"] <= 5
        assert 0 <= p["pred_fret"] <= 24
        # fret 与 (pitch, 弦) 物理自洽 => invalid rate 结构性为 0
        assert p["pred_fret"] == e["pitch"] - OPEN_PITCH[p["pred_string"]]
    # eval 模式确定性: 同输入两次预测一致
    again = predict_track(model, events, "cpu")
    assert [p["pred_string"] for p in again] == [p["pred_string"] for p in preds]
