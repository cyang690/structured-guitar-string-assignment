"""S5.5: neural_dp (hard 解码 = neuralized chord-aware DP) 单元测试。

覆盖关键性质:
  - 退化一致性: 神经 logits 均匀时退化为原 DP（Viterbi 同路径）
  - conflict=0（单射状态结构性保证）
  - 输出 schema 与 chord_dp.predict_track 一致
  - 神经偏好能改变 Viterbi 路径（不是退化情形）
  - 非法弦 log p = -inf 时该状态被排除
"""
import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.chord_dp import (  # noqa: E402
    DEFAULT_WEIGHTS, predict_track as dp_predict_track,
)
from baselines.neural_dp import neural_viterbi, neural_unary_cost  # noqa: E402

W_MOVE_ONLY = dict(DEFAULT_WEIGHTS, w_move=1.0, w_jump=0.0, w_span=0.0,
                   w_high=0.0, w_open=0.0, w_string=0.0)

INF = float("inf")


def _events(spec):
    """spec: [(pitch, onset, true_string, true_fret, cg, size), ...]"""
    return [
        {"pitch": p, "onset": t, "string": ts, "fret": tf,
         "chord_group": cg, "chord_size": sz, "duration": 0.1}
        for p, t, ts, tf, cg, sz in spec
    ]


class TestNeuralViterbiDegenerate:
    """退化一致性: 神经 logits 均匀时退化为原 DP。"""

    def test_uniform_neural_equals_dp(self):
        """神经 log p 对所有合法弦相同（=log(1/n_legal)）时，一元代价仅取决于
        组内合法弦数（常数），Viterbi 路径与原 DP（转移代价主导）一致。
        """
        events = _events([
            (40, 0.00, 5, 0, 0, 1),   # 弦 5 only
            (47, 0.50, 4, 2, 1, 1),  # 弦 4 或 5
            (45, 1.00, 4, 0, 2, 1),  # 弦 4 或 5
        ])
        # 均匀神经 log p: 每事件合法弦 log(1/n_legal)，非法 -inf
        log_p = np.full((3, 6), -INF)
        log_p[0, 5] = np.log(1.0)      # 1 legal
        log_p[1, 4] = np.log(0.5)      # 2 legal
        log_p[1, 5] = np.log(0.5)
        log_p[2, 4] = np.log(0.5)
        log_p[2, 5] = np.log(0.5)

        path_neural = neural_viterbi(events, log_p, W_MOVE_ONLY)
        path_dp = dp_predict_track(events, W_MOVE_ONLY)

        # 弦预测应一致（退化情形）
        assert [p["pred_string"] for p in path_neural] == \
               [p["pred_string"] for p in path_dp]

    def test_uniform_with_default_weights(self):
        """用 DEFAULT_WEIGHTS (含 w_span/w_high/w_open) 重复退化测试。"""
        events = _events([
            (40, 0.00, 5, 0, 0, 1),
            (47, 0.50, 4, 2, 1, 1),
            (45, 1.00, 4, 0, 2, 1),
        ])
        log_p = np.full((3, 6), -INF)
        log_p[0, 5] = 0.0
        log_p[1, 4] = -0.6931  # log(0.5)
        log_p[1, 5] = -0.6931
        log_p[2, 4] = -0.6931
        log_p[2, 5] = -0.6931

        path_neural = neural_viterbi(events, log_p, DEFAULT_WEIGHTS)
        path_dp = dp_predict_track(events, DEFAULT_WEIGHTS)
        assert [p["pred_string"] for p in path_neural] == \
               [p["pred_string"] for p in path_dp]


class TestNeuralViterbiConflictFree:
    """单射状态结构性保证 conflict=0。"""

    def test_no_same_string_conflict_in_chord(self):
        """2 音同 chord group: 单射枚举保证两音不同弦。"""
        events = _events([
            (50, 0.00, 3, 0, 0, 2),  # 弦 3 或 4 或 5
            (60, 0.00, 0, 0, 0, 2),  # 弦 0 或 1
        ])
        log_p = np.zeros((2, 6))  # 全 0（均匀偏好）
        path = neural_viterbi(events, log_p, DEFAULT_WEIGHTS)
        # 同 group 内两音弦应不同
        strings = [p["pred_string"] for p in path]
        assert len(strings) == len(set(strings)), \
            f"同弦冲突: {strings}"


class TestNeuralViterbiSchema:
    """输出 schema 与 chord_dp.predict_track 一致。"""

    def test_schema_fields(self):
        events = _events([
            (40, 0.00, 5, 0, 0, 1),
            (47, 0.50, 4, 2, 1, 1),
        ])
        log_p = np.full((2, 6), -INF)
        log_p[0, 5] = 0.0
        log_p[1, 4] = 0.0
        log_p[1, 5] = -0.5
        path = neural_viterbi(events, log_p, DEFAULT_WEIGHTS)
        assert len(path) == 2
        for p in path:
            assert set(p.keys()) >= {"event_idx", "chord_group", "pitch",
                                     "true_string", "pred_string", "pred_fret"}
            assert 0 <= p["pred_string"] <= 5
            assert p["pred_fret"] == p["pitch"] - [64, 59, 55, 50, 45, 40][p["pred_string"]]

    def test_event_idx_sorted(self):
        events = _events([
            (40, 0.00, 5, 0, 0, 1),
            (47, 0.50, 4, 2, 1, 1),
            (45, 1.00, 4, 0, 2, 1),
        ])
        log_p = np.full((3, 6), -INF)
        log_p[0, 5] = 0.0
        log_p[1, 4] = 0.0
        log_p[2, 4] = 0.0
        path = neural_viterbi(events, log_p, DEFAULT_WEIGHTS)
        idxs = [p["event_idx"] for p in path]
        assert idxs == sorted(idxs)


class TestNeuralPreferenceChangesPath:
    """神经偏好能改变 Viterbi 路径（非退化情形）。"""

    def test_neural_prefers_different_string_than_dp(self):
        """构造神经偏好使 Viterbi 选与原 DP 不同的弦。

        事件序列 (40, 47, 45) 在 w_move=1 下原 DP 选 [5, 4, 4]（手部移动最小）。
        让神经对事件 1 强烈偏好弦 5（log p 差距 6+ 抵消转移代价差 5），
        Viterbi 应被拉到 [5, 5, 5]。

        手算 (w_move=1, 其余 0):
          group 0 (pitch 40): state [(5,0)], unary_neural = -0 = 0
          group 1 (pitch 47): states [(4,2),(5,7)], unary = [6, 0]  (log_p[1,4]=-6)
          group 2 (pitch 45): states [(4,0),(5,5)], unary = [0, 0.5]
          转移 g0->g1: M = [[2, 7]]  (median diff)
          转移 g1->g2: M = [[2, 3], [7, 2]]
          F0=[0]; F1=[6+2, 0+7]=[8, 7]; F2=[0+min(8+2,7+7), 0.5+min(8+3,7+2)]
                                              =[10, 9.5]
          best=1 (F2[1]=9.5), path=[0,1,1]=[(5,0),(5,7),(5,5)]=[5,5,5]
        """
        events = _events([
            (40, 0.00, 5, 0, 0, 1),
            (47, 0.50, 4, 2, 1, 1),
            (45, 1.00, 4, 0, 2, 1),
        ])
        # 强烈偏好事件 1 选弦 5（log_p 差 6 抵消转移代价差 5）
        log_p = np.full((3, 6), -INF)
        log_p[0, 5] = 0.0
        log_p[1, 4] = -6.0   # 神经弱偏好（unary cost 6）
        log_p[1, 5] = 0.0    # 神经强偏好（unary cost 0）
        log_p[2, 4] = 0.0
        log_p[2, 5] = -0.5

        path_neural = neural_viterbi(events, log_p, W_MOVE_ONLY)
        path_dp = dp_predict_track(events, W_MOVE_ONLY)

        neural_strings = [p["pred_string"] for p in path_neural]
        dp_strings = [p["pred_string"] for p in path_dp]
        # 神经应把路径翻到 [5, 5, 5]
        assert neural_strings != dp_strings, \
            f"神经未改变路径: neural={neural_strings}, dp={dp_strings}"
        # 事件 1 应是弦 5（神经强偏好）
        assert neural_strings[1] == 5, f"神经未主导事件 1: {neural_strings}"
        assert neural_strings == [5, 5, 5], \
            f"预期 [5,5,5], 实际 {neural_strings}"
