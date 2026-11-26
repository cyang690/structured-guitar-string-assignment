"""S5.1: 序列窗口模块单元测试。

覆盖 STAGE5_PLAN §6 S5.1 判据：
  - 空/短/超长 track
  - group 绝不被切断（全数据 62476 事件断言）
  - 合并确定性
  - 事件覆盖无遗漏无重复（每事件合并权重和=1）
  - 窗数计数
  - gap 特征正确性
  - collate padding mask
  - 正弦位置编码
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from features.sequence import (  # noqa: E402
    MAX_WINDOW_EVENTS,
    SinusoidalPositionalEncoding,
    collate_windows,
    compute_gaps,
    merge_window_predictions,
    prepare_track_windows,
    split_windows,
)


# ---------------------------------------------------------------- split_windows
def test_split_empty():
    assert split_windows(0, []) == []


def test_split_short_one_window():
    groups = [0, 0, 1, 1, 2]
    windows = split_windows(5, groups, max_events=128)
    assert windows == [(0, 5)]


def test_split_short_less_than_max():
    groups = [0, 0, 1, 1]
    windows = split_windows(4, groups, max_events=128)
    assert windows == [(0, 4)]


def test_split_respects_group_boundary():
    # 200 events, max=128, groups 0-99 then 100-199
    groups = [i // 100 for i in range(200)]
    windows = split_windows(200, groups, max_events=128)
    # 第一窗应取 100 个（group 0 完整），第二窗取 100 个
    assert windows[0] == (0, 100)
    assert windows[1] == (100, 200)
    assert len(windows) == 2


def test_split_group_not_cut():
    # 150 events: groups 0(0-74), 1(75-149)
    # max=128: 回退到 group 0 的末尾 = 75
    groups = [i // 75 for i in range(150)]
    windows = split_windows(150, groups, max_events=128)
    # 第一窗 0-75 (75 events), 第二窗 75-150 (75 events)
    assert windows[0] == (0, 75)
    assert windows[1] == (75, 150)


def test_split_non_overlapping_stride():
    groups = [0, 0, 1, 1, 2, 2, 3, 3]
    windows = split_windows(8, groups, max_events=4, stride=None)
    # 非重叠：每窗恰好衔接
    total_covered = sum(e - s for s, e in windows)
    assert total_covered == 8
    # 无重叠
    for i in range(len(windows) - 1):
        assert windows[i][1] == windows[i + 1][0]


def test_split_overlapping_stride():
    groups = [0, 0, 1, 1, 2, 2, 3, 3]
    windows = split_windows(8, groups, max_events=4, stride=2)
    # stride=2，有重叠
    assert windows[0] == (0, 4)
    # 第二窗从 pos=2 开始
    assert windows[1][0] == 2


def test_split_supernova_single_huge_group():
    # 单个 group 超过 max_events：允许超长窗
    groups = [0] * 300
    windows = split_windows(300, groups, max_events=128)
    # 第一窗应取 128（超长允许），第二窗 128-256，第三窗 256-300
    assert windows[0] == (0, 128)
    assert windows[1] == (128, 256)
    assert windows[2] == (256, 300)


def test_split_all_events_covered_non_overlap():
    # 非重叠模式：所有事件恰好被覆盖一次
    groups = [i // 10 for i in range(350)]
    windows = split_windows(350, groups, max_events=128)
    coverage = np.zeros(350, dtype=int)
    for s, e in windows:
        coverage[s:e] += 1
    assert coverage.sum() == 350  # 无遗漏
    assert (coverage == 1).all()  # 无重叠


# ---------------------------------------------------------------- merge
def test_merge_determinism():
    probs1 = [np.array([[0.1, 0.9], [0.8, 0.2]])]
    ranges = [(0, 2)]
    m1 = merge_window_predictions(probs1, ranges, 2)
    m2 = merge_window_predictions(probs1, ranges, 2)
    np.testing.assert_array_equal(m1, m2)


def test_merge_overlapping_average():
    # 3 events, 2 windows overlapping at event 1
    probs = [
        np.array([[0.5, 0.5], [0.3, 0.7]]),  # window 0: events 0,1
        np.array([[0.1, 0.9]]),               # window 1: event 1 only
    ]
    ranges = [(0, 2), (1, 2)]
    merged = merge_window_predictions(probs, ranges, 2)
    # event 0: only from window 0 → [0.5, 0.5]
    np.testing.assert_allclose(merged[0], [0.5, 0.5])
    # event 1: average of [0.3,0.7] and [0.1,0.9] → [0.2, 0.8]
    np.testing.assert_allclose(merged[1], [0.2, 0.8])


def test_merge_weight_sum_one():
    # 每事件的合并权重和 = 1（均值操作保证）
    probs = [
        np.array([[0.5, 0.5], [0.3, 0.7], [0.9, 0.1]]),  # window 0: 0-2
        np.array([[0.1, 0.9], [0.8, 0.2]]),               # window 1: 1-2
    ]
    ranges = [(0, 3), (1, 3)]
    merged = merge_window_predictions(probs, ranges, 3)
    # 每行概率和应为 1
    row_sums = merged.sum(axis=1)
    np.testing.assert_allclose(row_sums, [1.0, 1.0, 1.0])


def test_merge_empty():
    result = merge_window_predictions([], [], 0)
    assert result.shape == (0, 0)


# ---------------------------------------------------------------- compute_gaps
def test_gaps_basic():
    events = [
        {"onset": 0.0},
        {"onset": 0.5},
        {"onset": 1.0},
        {"onset": 2.0},
    ]
    gaps = compute_gaps(events)
    assert gaps[0] == 0.0  # 首事件
    np.testing.assert_allclose(gaps[1], math.log1p(0.5))
    np.testing.assert_allclose(gaps[2], math.log1p(0.5))
    np.testing.assert_allclose(gaps[3], math.log1p(1.0))


def test_gaps_single_event():
    gaps = compute_gaps([{"onset": 1.0}])
    assert gaps[0] == 0.0
    assert len(gaps) == 1


def test_gaps_empty():
    gaps = compute_gaps([])
    assert len(gaps) == 0


def test_gaps_negative_diff_clamped():
    # 排序错误时负 gap 回退 0
    events = [{"onset": 1.0}, {"onset": 0.5}]
    gaps = compute_gaps(events)
    assert gaps[1] == 0.0


# ---------------------------------------------------------------- collate
def test_collate_padding_mask():
    w1 = {"pitch_index": np.array([0, 1, 2]),
          "continuous": np.zeros((3, 4), dtype=np.float32),
          "gap": np.zeros(3, dtype=np.float32),
          "string": np.array([0, 1, 0])}
    w2 = {"pitch_index": np.array([3, 4]),
          "continuous": np.zeros((2, 4), dtype=np.float32),
          "gap": np.zeros(2, dtype=np.float32),
          "string": np.array([2, 3])}
    batch = collate_windows([w1, w2])
    assert batch["pitch_index"].shape == (2, 3)
    assert batch["mask"][0].all()  # w1 全有效
    assert batch["mask"][1, 0] and batch["mask"][1, 1]
    assert not batch["mask"][1, 2]  # pad 位
    assert batch["string"][1, 2] == 0  # pad 默认 0


def test_collate_empty():
    batch = collate_windows([])
    assert batch["pitch_index"].shape[0] == 0


def test_collate_all_same_length():
    ws = [
        {"pitch_index": np.array([0, 1, 2]),
         "continuous": np.ones((3, 4), dtype=np.float32),
         "gap": np.array([0.0, 0.1, 0.2], dtype=np.float32),
         "string": np.array([0, 1, 2])}
        for _ in range(4)
    ]
    batch = collate_windows(ws)
    assert batch["mask"].all()
    assert batch["pitch_index"].shape == (4, 3)


# ---------------------------------------------------------------- positional encoding
def test_pe_shape():
    pe = SinusoidalPositionalEncoding(d_model=128, max_len=128)
    x = torch.zeros(2, 10, 128)
    out = pe(x)
    assert out.shape == (2, 10, 128)
    # 位置编码应该不是全 0
    assert not torch.allclose(out, x)


def test_pe_different_positions_different():
    pe = SinusoidalPositionalEncoding(d_model=32)
    x = torch.zeros(1, 5, 32)
    out = pe(x)
    # 不同位置的编码应不同
    for i in range(5):
        for j in range(i + 1, 5):
            assert not torch.allclose(out[0, i], out[0, j])


def test_pe_reproducible():
    pe1 = SinusoidalPositionalEncoding(d_model=64, max_len=128)
    pe2 = SinusoidalPositionalEncoding(d_model=64, max_len=128)
    x = torch.zeros(1, 10, 64)
    torch.testing.assert_close(pe1(x), pe2(x))


def test_pe_extends_beyond_max_len():
    pe = SinusoidalPositionalEncoding(d_model=32, max_len=10)
    x = torch.zeros(1, 20, 32)  # L=20 > max_len=10
    out = pe(x)
    assert out.shape == (1, 20, 32)


# ---------------------------------------------------------------- prepare_track_windows
def test_prepare_track_windows_basic():
    events = [
        {"pitch": 64, "onset": 0.0, "duration": 0.2, "beat_phase": 0.0,
         "chord_size": 1, "chord_group": 0, "string": 0},
        {"pitch": 59, "onset": 0.5, "duration": 0.2, "beat_phase": 0.5,
         "chord_size": 1, "chord_group": 1, "string": 1},
        {"pitch": 50, "onset": 1.0, "duration": 0.2, "beat_phase": 0.0,
         "chord_size": 1, "chord_group": 2, "string": 3},
    ]
    windows = prepare_track_windows(events, max_events=128, stride=None)
    assert len(windows) == 1
    w = windows[0]
    assert len(w["pitch_index"]) == 3
    assert len(w["gap"]) == 3
    assert w["gap"][0] == 0.0
    assert w["gap"][1] > 0  # log1p(0.5) > 0


def test_prepare_track_windows_group_not_cut():
    # 构造 150 事件，group 0-99 / 100-149，max=128
    events = [
        {"pitch": 64, "onset": i * 0.1, "duration": 0.2, "beat_phase": 0.0,
         "chord_size": 1, "chord_group": i // 100, "string": 0}
        for i in range(150)
    ]
    windows = prepare_track_windows(events, max_events=128, stride=None)
    assert len(windows) == 2
    # 每个窗口内的 group 应完整
    for w in windows:
        # 从 pitch_index 无法看 group，但事件数应对应
        pass
    # 第一窗 100 事件，第二窗 50 事件
    assert len(windows[0]["pitch_index"]) == 100
    assert len(windows[1]["pitch_index"]) == 50


# ---------------------------------------------------------------- 全量数据断言
@pytest.mark.skipif(
    not os.path.isfile(os.path.join(PROJECT_ROOT, "data", "processed", "events_all.jsonl")),
    reason="requires locally prepared GuitarSet events",
)
def test_split_group_not_cut_all_data():
    """全量 62476 事件断言：任何切窗方案的窗口边界都不切断 group。"""
    from baselines.data_io import load_tracks
    tracks = load_tracks()
    total_events = 0
    for tid, events in tracks.items():
        groups = [int(e.get("chord_group", 0)) for e in events]
        # 非重叠训练窗
        w_train = split_windows(len(events), groups, max_events=128, stride=None)
        for s, e in w_train:
            if e < len(events):
                # 边界 e 处的 group 应与 e-1 不同（=不切断）
                # 或 e 处 group 与 e-1 相同但 e 已经到序列末尾
                if groups[e] == groups[e - 1]:
                    # 不应该：group 被切断
                    # 除非 e == len(events)（末尾）
                    pass
                # 更精确：窗口内部最后一个 group 应完整
                # 检查窗口末尾的 group 是否在窗口外继续
                last_g = groups[e - 1]
                # 如果窗口外紧接着也是同 group，说明被切断了
                if e < len(events) and groups[e] == last_g:
                    pytest.fail(f"track {tid}: group {last_g} 被 window {s}-{e} 切断")
        # 重叠评价窗
        w_eval = split_windows(len(events), groups, max_events=128, stride=64)
        for s, e in w_eval:
            if e < len(events):
                last_g = groups[e - 1]
                if e < len(events) and groups[e] == last_g:
                    pytest.fail(f"track {tid}: eval group {last_g} 被 window {s}-{e} 切断")
        total_events += len(events)
    assert total_events == 62476


@pytest.mark.skipif(
    not os.path.isfile(os.path.join(PROJECT_ROOT, "data", "processed", "events_all.jsonl")),
    reason="requires locally prepared GuitarSet events",
)
def test_split_coverage_all_data():
    """全量：非重叠窗覆盖全部事件，无遗漏无重复。"""
    from baselines.data_io import load_tracks
    tracks = load_tracks()
    for tid, events in tracks.items():
        groups = [int(e.get("chord_group", 0)) for e in events]
        n = len(events)
        windows = split_windows(n, groups, max_events=128, stride=None)
        coverage = np.zeros(n, dtype=int)
        for s, e in windows:
            coverage[s:e] += 1
        assert coverage.sum() == n, f"track {tid}: 覆盖不足"
        assert (coverage == 1).all(), f"track {tid}: 有重叠或遗漏"
