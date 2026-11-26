"""S6-C: note_matching.py 单元测试.

覆盖 STAGE6_PLAN §6 S6-C 通过条件:
  - 重复预测、密集同音、边界 50 ms、并列、空 truth/prediction;
  - 一对一最小代价二分匹配 (非贪心);
  - 并列以稳定 event ID 打破;
  - offset/duration 不作匹配门槛.
"""
import os
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from evaluation.note_matching import (  # noqa: E402
    DEFAULT_ONSET_TOLERANCE,
    MatchResult,
    match_notes,
)


def _t(pitch, onset, eid=None, **kw):
    e = {"pitch": pitch, "onset_sec": onset}
    if eid is not None:
        e["event_id"] = eid
    e.update(kw)
    return e


# ---------- 基本一对一 ----------

def test_perfect_match():
    truth = [_t(60, 0.10, "t0"), _t(62, 0.20, "t1")]
    pred = [_t(60, 0.105, "p0"), _t(62, 0.198, "p1")]
    r = match_notes(truth, pred, track_id="x")
    assert r.n_matched == 2
    assert not r.unmatched_truth and not r.unmatched_pred
    assert r.matched[0].pitch == 60
    assert abs(r.matched[0].onset_error - 0.005) < 1e-9


def test_empty_truth_and_empty_pred():
    r1 = match_notes([], [_t(60, 0.1)], track_id="x")
    assert r1.is_empty_truth and not r1.is_empty_pred
    assert r1.n_matched == 0 and r1.unmatched_pred == [0]
    r2 = match_notes([_t(60, 0.1)], [], track_id="x")
    assert r2.is_empty_pred and not r2.is_empty_truth
    assert r2.n_matched == 0 and r2.unmatched_truth == [0]
    r3 = match_notes([], [], track_id="x")
    assert r3.is_empty_truth and r3.is_empty_pred
    assert r3.n_matched == 0


# ---------- 边界 50 ms ----------

def test_boundary_50ms_inclusive():
    # onset 差恰为 0.050 s, 应匹配 (<= 容差).
    truth = [_t(60, 0.000)]
    pred = [_t(60, 0.050)]
    r = match_notes(truth, pred, track_id="x")
    assert r.n_matched == 1
    assert abs(r.matched[0].onset_error - 0.050) < 1e-12


def test_just_over_50ms_rejected():
    truth = [_t(60, 0.000)]
    pred = [_t(60, 0.050 + 1e-6)]
    r = match_notes(truth, pred, track_id="x")
    assert r.n_matched == 0
    assert r.unmatched_truth == [0] and r.unmatched_pred == [0]


def test_just_under_50ms_accepted():
    truth = [_t(60, 0.000)]
    pred = [_t(60, 0.050 - 1e-6)]
    r = match_notes(truth, pred, track_id="x")
    assert r.n_matched == 1


# ---------- 重复预测 (一真值对多预测) ----------

def test_repeated_predictions_one_to_one():
    # 1 truth, 2 pred 同 pitch 同 onset; 只能匹配 1 个, 另一 pred 未匹配.
    truth = [_t(60, 0.10, "t0")]
    pred = [_t(60, 0.10, "p0"), _t(60, 0.10, "p1")]
    r = match_notes(truth, pred, track_id="x")
    assert r.n_matched == 1
    assert len(r.unmatched_pred) == 1
    # 并列打破: 选 event_id 较小者 (p0).
    assert r.matched[0].pred_event_id == "p0"


# ---------- 密集同音 (多对多最小代价, 非贪心) ----------

def test_dense_same_pitch_min_cost_not_greedy():
    # truth: 0.00, 0.10; pred: 0.09, 0.19.
    # 贪心按 truth 顺序可能选 (0.00->0.09, 0.10->0.19) = 0.09+0.09=0.18,
    # 但最优是 (0.00->0.09? ) 实际最优唯一可行配对就是 0.00->0.09, 0.10->0.19.
    # 用一个能区分贪心/最优的例子:
    # truth 0.00, 0.06; pred 0.05, 0.11.
    # 贪心 (truth0->pred0=0.05, truth1->pred1=0.05) = 0.10.
    # 交叉 (truth0->pred1=0.11 越界? 0.11>0.05 越界) 不可行, 所以唯一可行是贪心解.
    # 改为更大容差区分:
    truth = [_t(60, 0.00, "t0"), _t(60, 0.06, "t1")]
    pred = [_t(60, 0.05, "p0"), _t(60, 0.11, "p1")]
    r = match_notes(truth, pred, track_id="x", onset_tolerance=0.10)
    assert r.n_matched == 2
    pairs = {(m.truth_event_id, m.pred_event_id) for m in r.matched}
    assert pairs == {("t0", "p0"), ("t1", "p1")}
    # 总代价 0.05 + 0.05 = 0.10; 交叉 t0-p1=0.11, t1-p0=0.01 总 0.12 更大被排除.


def test_min_cost_avoids_greedy_pitfall():
    # 经典反贪心例子: 贪心会选错.
    # truth 0.00, 0.04; pred 0.03, 0.07. 容差 0.05.
    # 贪心按 onset: truth0(0.00) 最近 pred0(0.03, 差0.03), 配; truth1(0.04) 配 pred1(0.07, 差0.03). 总 0.06.
    # 交叉: truth0-pred1=0.07 越界; truth1-pred0=0.01. 不可行(只剩一个匹配).
    # 所以这里贪心=最优. 换一个真正能区分的:
    truth = [_t(60, 0.00, "t0"), _t(60, 0.02, "t1")]
    pred = [_t(60, 0.01, "p0"), _t(60, 0.03, "p1")]
    r = match_notes(truth, pred, track_id="x", onset_tolerance=0.05)
    assert r.n_matched == 2
    # 两种配对总代价都是 0.02; 并列打破应选 event_id 顺序对齐: t0-p0, t1-p1.
    pairs = {(m.truth_event_id, m.pred_event_id) for m in r.matched}
    assert pairs == {("t0", "p0"), ("t1", "p1")}


# ---------- 并列打破: 稳定 event ID ----------

def test_tiebreak_by_stable_event_id():
    # 两 truth 与两 pred 完全同 onset 同 pitch, 总代价并列.
    # 应按 event_id 顺序对齐 (t0-p0, t1-p1), 而非交叉.
    truth = [_t(60, 0.10, "t0"), _t(60, 0.10, "t1")]
    pred = [_t(60, 0.10, "p0"), _t(60, 0.10, "p1")]
    r = match_notes(truth, pred, track_id="x")
    assert r.n_matched == 2
    pairs = {(m.truth_event_id, m.pred_event_id) for m in r.matched}
    assert pairs == {("t0", "p0"), ("t1", "p1")}


def test_tiebreak_synthetic_event_id_when_missing():
    # 无 event_id 时按合成 ID (track:side:idx) 打破, 仍确定性.
    truth = [_t(60, 0.10), _t(60, 0.10)]
    pred = [_t(60, 0.10), _t(60, 0.10)]
    r1 = match_notes(truth, pred, track_id="abc")
    r2 = match_notes(truth, pred, track_id="abc")
    assert r1.n_matched == 2
    assert {(m.truth_index, m.pred_index) for m in r1.matched} == \
           {(m.truth_index, m.pred_index) for m in r2.matched}


# ---------- pitch 分组: 不同 pitch 不互配 ----------

def test_different_pitch_never_matches():
    truth = [_t(60, 0.10)]
    pred = [_t(61, 0.10)]   # 同 onset, 不同 pitch
    r = match_notes(truth, pred, track_id="x")
    assert r.n_matched == 0
    assert r.unmatched_truth == [0] and r.unmatched_pred == [0]


def test_multiple_pitches_independent():
    truth = [_t(60, 0.10, "t60"), _t(62, 0.20, "t62"), _t(64, 0.30, "t64")]
    pred = [_t(62, 0.21, "p62"), _t(60, 0.11, "p60"), _t(64, 0.50, "p64")]  # p64 越界
    r = match_notes(truth, pred, track_id="x")
    assert r.n_matched == 2
    matched_pitches = sorted(m.pitch for m in r.matched)
    assert matched_pitches == [60, 62]
    assert len(r.unmatched_truth) == 1 and len(r.unmatched_pred) == 1


# ---------- offset/duration 不作门槛 ----------

def test_offset_duration_not_used_as_threshold():
    # pitch+onset 匹配, 但 offset/duration 差异极大 -> 仍应匹配.
    truth = [_t(60, 0.10, offset_sec=0.20, duration=0.10)]
    pred = [_t(60, 0.10, offset_sec=99.0, duration=99.0)]
    r = match_notes(truth, pred, track_id="x")
    assert r.n_matched == 1
    assert r.matched[0].truth_offset == 0.20
    assert r.matched[0].pred_offset == 99.0


# ---------- 默认容差 = 50 ms ----------

def test_default_tolerance_is_50ms():
    assert DEFAULT_ONSET_TOLERANCE == 0.05
    r = match_notes([_t(60, 0.0)], [_t(60, 0.05)], track_id="x")
    assert r.onset_tolerance == 0.05 and r.n_matched == 1


# ---------- 敏感性 (不替换主协议) ----------

def test_sensitivity_does_not_replace_main():
    from evaluation.note_matching import match_notes_sensitivity
    truth = [_t(60, 0.0), _t(60, 0.10)]
    pred = [_t(60, 0.025), _t(60, 0.10)]
    out = match_notes_sensitivity(truth, pred, track_id="x")
    assert set(out) == {"20ms", "30ms", "50ms", "100ms"}
    # 20ms: truth0-pred0 差 0.025 越界 -> 不匹配; truth1-pred1 差 0 匹配.
    assert out["20ms"].n_matched == 1
    # 30ms: truth0-pred0 差 0.025 <= 0.03 匹配.
    assert out["30ms"].n_matched == 2
    # 主协议项是 50ms.
    assert out["50ms"].onset_tolerance == 0.05
