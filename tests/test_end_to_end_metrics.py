"""S6-C: end_to_end_metrics.py 单元测试.

覆盖 STAGE6_PLAN §5.2--§5.4, C10:
  - TP/FP/FN 守恒与可重算;
  - string/fret 一致性审计 (pitch+string 决定 fret);
  - 五类错误分解互斥且总数守恒;
  - 空输入与未定义指标.
"""
import os
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from evaluation.end_to_end_metrics import (  # noqa: E402
    annotate_matched_with_strings,
    end_to_end_metrics,
    matched_string_metrics,
    note_metrics,
)
from evaluation.note_matching import match_notes  # noqa: E402


def _ev(pitch, onset, string=None, **kw):
    e = {"pitch": pitch, "onset_sec": onset}
    if string is not None:
        e["string"] = string
    e.update(kw)
    return e


# ---------- 上游 note 指标 ----------

def test_note_metrics_perfect():
    truth = [_ev(60, 0.1), _ev(62, 0.2)]
    pred = [_ev(60, 0.1), _ev(62, 0.2)]
    r = match_notes(truth, pred, track_id="x")
    m = note_metrics(r)
    assert m["truth_count"] == 2 and m["pred_count"] == 2 and m["matched_count"] == 2
    assert m["note_precision"] == 1.0 and m["note_recall"] == 1.0 and m["note_f1"] == 1.0
    assert m["miss_rate"] == 0.0 and m["extra_rate"] == 0.0
    assert m["onset_error_median_sec"] == 0.0


def test_note_metrics_empty_inputs_undefined():
    r = match_notes([], [], track_id="x")
    m = note_metrics(r)
    assert m["note_precision"] is None and m["note_recall"] is None and m["note_f1"] is None
    assert m["is_empty_truth"] and m["is_empty_pred"]
    # 只有 pred 没 truth: precision 有定义 (FP/pred), recall 未定义.
    r2 = match_notes([], [_ev(60, 0.1)], track_id="x")
    m2 = note_metrics(r2)
    assert m2["note_precision"] == 0.0      # 0 matched / 1 pred
    assert m2["note_recall"] is None        # 0 truth -> 未定义
    assert m2["miss_rate"] is None and m2["extra_rate"] == 1.0


def test_note_metrics_half_match():
    truth = [_ev(60, 0.1), _ev(62, 0.2)]
    pred = [_ev(60, 0.1), _ev(64, 0.3)]   # pitch64 无同 pitch truth
    r = match_notes(truth, pred, track_id="x")
    m = note_metrics(r)
    assert m["matched_count"] == 1
    assert m["note_precision"] == 0.5 and m["note_recall"] == 0.5
    assert abs(m["note_f1"] - 0.5) < 1e-12
    assert m["miss_rate"] == 0.5 and m["extra_rate"] == 0.5


# ---------- 匹配 string 指标 + fret 一致性审计 ----------

def test_matched_string_metrics_all_correct():
    truth = [_ev(65, 0.1, string=0), _ev(60, 0.2, string=5)]
    pred = [_ev(65, 0.1, pred_string=0, pred_fret=1), _ev(60, 0.2, pred_string=5, pred_fret=20)]
    r = match_notes(truth, pred, track_id="x")
    ann = annotate_matched_with_strings(r, truth, pred)
    m = matched_string_metrics(ann)
    assert m["string_accuracy"] == 1.0
    assert m["supported_class_track_macro_f1"] == 1.0
    assert m["invalid_rate"] == 0.0
    assert m["fret_inconsistency"] == 0


def test_matched_string_metrics_wrong_string():
    truth = [_ev(65, 0.1, string=0), _ev(60, 0.2, string=5)]
    pred = [_ev(65, 0.1, pred_string=1, pred_fret=6), _ev(60, 0.2, pred_string=5, pred_fret=20)]
    r = match_notes(truth, pred, track_id="x")
    ann = annotate_matched_with_strings(r, truth, pred)
    m = matched_string_metrics(ann)
    assert m["string_accuracy"] == 0.5
    assert m["invalid_rate"] == 0.0       # string/fret 都合法
    assert m["fret_inconsistency"] == 0


def test_fret_inconsistency_triggers_audit():
    # pitch 65, string 0 -> fret 应为 65-64=1; pred_fret=5 不一致 -> 审计项.
    truth = [_ev(65, 0.1, string=0)]
    pred = [_ev(65, 0.1, pred_string=0, pred_fret=5)]
    r = match_notes(truth, pred, track_id="x")
    ann = annotate_matched_with_strings(r, truth, pred)
    m = matched_string_metrics(ann)
    # string 0 与 fret 5 都在合法范围, 但 pitch 推导矛盾 -> 审计.
    assert m["fret_inconsistency"] == 1
    assert m["invalid_rate"] == 1.0


def test_invalid_string_out_of_range():
    truth = [_ev(65, 0.1, string=0)]
    pred = [_ev(65, 0.1, pred_string=9, pred_fret=1)]   # string 越界
    r = match_notes(truth, pred, track_id="x")
    ann = annotate_matched_with_strings(r, truth, pred)
    m = matched_string_metrics(ann)
    assert m["invalid_rate"] == 1.0
    # string 越界不计入 fret_inconsistency (那是 string 合法但 fret 推导矛盾).
    assert m["fret_inconsistency"] == 0
    assert m["supported_class_track_macro_f1"] == 0.0


def test_matched_string_metrics_empty_undefined():
    m = matched_string_metrics([])
    assert m["string_accuracy"] is None
    assert m["supported_class_track_macro_f1"] is None
    assert m["invalid_rate"] is None


# ---------- 五类错误分解 + 守恒性 (C10) ----------

def test_error_breakdown_mutually_exclusive_and_conserving():
    # 见模块 docstring 的场景设计.
    truth = [
        _ev(60, 0.10, string=0),   # t0: 匹配 p0, string 对 -> cat5
        _ev(62, 0.20, string=1),   # t1: 匹配 p1, string 错 -> cat4
        _ev(64, 0.30, string=2),   # t2: 无 pred 在 50ms 内 -> cat1_truth
        _ev(65, 0.40, string=3),   # t3: pred p3 同 onset 不同 pitch -> cat3_truth
    ]
    pred = [
        _ev(60, 0.10, pred_string=0, pred_fret=1),    # p0
        _ev(62, 0.20, pred_string=5, pred_fret=12),   # p1 (string 错)
        _ev(64, 0.50, pred_string=2, pred_fret=14),   # p2: 200ms 外, 无 truth 在 50ms -> cat2_pred
        _ev(66, 0.40, pred_string=3, pred_fret=26),   # p3: 同 onset 不同 pitch, truth t3 在 50ms -> cat3_pred
    ]
    r = match_notes(truth, pred, track_id="x")
    assert r.n_matched == 2
    ann = annotate_matched_with_strings(r, truth, pred)
    m = end_to_end_metrics(r, truth, pred, ann)
    b = m["error_breakdown"]
    assert b["cat1_upstream_missed_truth"] == 1   # t2
    assert b["cat3_pitch_onset_unsat_truth"] == 1  # t3
    assert b["cat2_upstream_extra_pred"] == 1      # p2
    assert b["cat3_pitch_onset_unsat_pred"] == 1   # p3
    assert b["cat4_downstream_string_wrong"] == 1  # t1/p1
    assert b["cat5_fully_correct"] == 1            # t0/p0
    # 守恒.
    c = m["conservation_audit"]
    assert c["truth_side"] and c["pred_side"] and c["note_tp_fp_fn_reconstructable"]
    assert b["cat1_upstream_missed_truth"] + b["cat3_pitch_onset_unsat_truth"] \
           + b["cat4_downstream_string_wrong"] + b["cat5_fully_correct"] == 4
    assert b["cat2_upstream_extra_pred"] + b["cat3_pitch_onset_unsat_pred"] \
           + b["cat4_downstream_string_wrong"] + b["cat5_fully_correct"] == 4


def test_end_to_end_tp_fp_fn_reconstructable():
    truth = [_ev(60, 0.1, string=0), _ev(62, 0.2, string=1), _ev(64, 0.3, string=2)]
    pred = [_ev(60, 0.1, pred_string=0, pred_fret=1),     # cat5
            _ev(62, 0.2, pred_string=5, pred_fret=12),    # cat4
            _ev(66, 0.3, pred_string=2, pred_fret=22)]    # wrong pitch -> cat3_pred
    r = match_notes(truth, pred, track_id="x")
    ann = annotate_matched_with_strings(r, truth, pred)
    m = end_to_end_metrics(r, truth, pred, ann)
    # note 级: TP=2 (matched), FN=1 (truth 64 unmatched), FP=1 (pred 66 unmatched).
    assert m["note_tp"] == 2 and m["note_fn"] == 1 and m["note_fp"] == 1
    # note+string 级: TP=1 (only 60 correct).
    assert m["note_string_tp"] == 1
    assert m["note_string_precision"] == pytest.approx(1 / 3)
    assert m["note_string_recall"] == pytest.approx(1 / 3)
    # 守恒.
    assert m["conservation_audit"]["note_tp_fp_fn_reconstructable"]


def test_end_to_end_no_string_annotation_only_note_level():
    # annotated_pairs=None: cat4/cat5 留空, note+string 未定义.
    truth = [_ev(60, 0.1), _ev(62, 0.2)]
    pred = [_ev(60, 0.1), _ev(64, 0.3)]
    r = match_notes(truth, pred, track_id="x")
    m = end_to_end_metrics(r, truth, pred, annotated_pairs=None)
    assert m["note_tp"] == 1 and m["note_fn"] == 1 and m["note_fp"] == 1
    assert m["note_string_tp"] is None
    assert m["note_string_f1"] is None
    b = m["error_breakdown"]
    assert b["cat4_downstream_string_wrong"] == 0 and b["cat5_fully_correct"] == 0


def test_empty_track_end_to_end():
    r = match_notes([], [], track_id="x")
    m = end_to_end_metrics(r, [], [], annotated_pairs=None)
    assert m["truth_count"] == 0 and m["pred_count"] == 0
    assert m["note_precision"] is None and m["note_recall"] is None
    assert m["conservation_audit"]["truth_side"]
    assert m["conservation_audit"]["pred_side"]
