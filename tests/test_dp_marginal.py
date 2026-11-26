"""S3.6: dp_marginal 手算后向 DP 表测试。

手算序列 (与 test_chord_dp 的 T1 同一序列, w_move=1 其余 0):
  groups: [40]->{(5,0)}; [47]->{(4,2),(5,7)}; [45]->{(4,0),(5,5)}
  前向 F0=[0]; F1=[2,7]; F2=[4,5];                 C_total=4
  转移 g1->g2 M=[[2,3],[7,2]]; unary 全 0
  后向 B2=[0,0]; B1=[min(2,3),min(7,2)]=[2,2];
       B0=[min(2+2,7+2)]=[4]
  C_state: g0=[4]; g1=[4,9]; g2=[4,5]
  事件级:
    pitch40: C(5)=4, 其余非法
    pitch47: C(4)=4, C(5)=9, 其余非法
    pitch45: C(4)=4, C(5)=5, 其余非法
"""
import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.chord_dp import DEFAULT_WEIGHTS  # noqa: E402
from baselines.dp_marginal import (  # noqa: E402
    min_marginal_costs, costs_to_log_p_dp, build_track_prior,
)

W_MOVE_ONLY = dict(DEFAULT_WEIGHTS, w_move=1.0, w_jump=0.0, w_span=0.0,
                   w_high=0.0, w_open=0.0, w_string=0.0)


def _events(spec):
    """spec: [(pitch, onset, true_string, true_fret, cg, size), ...]"""
    return [
        {"pitch": p, "onset": t, "string": ts, "fret": tf,
         "chord_group": cg, "chord_size": sz, "duration": 0.1}
        for p, t, ts, tf, cg, sz in spec
    ]


class TestHandComputedBackward:
    def test_costs_table(self):
        events = _events([
            (40, 0.00, 5, 0, 0, 1),
            (47, 0.50, 4, 2, 1, 1),
            (45, 1.00, 4, 0, 2, 1),
        ])
        costs, legal, c_total = min_marginal_costs(events, W_MOVE_ONLY)
        assert c_total == pytest.approx(4.0)
        exp = np.full((3, 6), np.inf)
        exp[0, 5] = 4.0
        exp[1, [4, 5]] = [4.0, 9.0]
        exp[2, [4, 5]] = [4.0, 5.0]
        np.testing.assert_allclose(costs, exp)
        exp_legal = np.zeros((3, 6), dtype=bool)
        exp_legal[0, 5] = True
        exp_legal[1, [4, 5]] = True
        exp_legal[2, [4, 5]] = True
        assert (legal == exp_legal).all()

    def test_min_equals_total_for_every_event(self):
        """数学性质: min_s C_i(s) = C_total 对每个事件恒成立。"""
        events = _events([
            (64, 0.00, 0, 0, 0, 1),
            (59, 0.50, 1, 0, 1, 2),
            (55, 0.51, 2, 0, 1, 2),
            (67, 1.00, 0, 3, 2, 1),
        ])
        costs, _, c_total = min_marginal_costs(events, DEFAULT_WEIGHTS)
        assert np.allclose(costs.min(axis=1), c_total)

    def test_chord_group_hand_check(self):
        """单组 [64,59] (w_span=10, allowed_span=2, w_high=0.1), 手算:
        零代价状态唯一: ((0,0),(1,0)) (两音都空品)。
        note0=64 放弦 k 的最优搭档 (相邻弦, 品差 1):
          s0/f0 + (1,0) -> 0 ; s1/f5 + (2,4) -> 0.1*4.5 = 0.45
          s2/f9 + (3,8) -> 0.9 ; s3/f14 + (4,13) -> 1.4
          s4/f19 + (5,18) -> 1.9 ; s5/f24 最优搭档 (4,14):
            span 10 -> 10*8 + 0.1*19 = 81.9
        note1=59 对称: s0 非法; s1..s5 -> [0, 0.45, 0.9, 1.4, 1.9]
        """
        w = dict(DEFAULT_WEIGHTS, w_span=10.0, allowed_span=2, w_high=0.1,
                 w_move=0.0, w_jump=0.0, w_string=0.0)
        events = _events([(64, 0.0, 0, 0, 0, 2), (59, 0.01, 1, 0, 0, 2)])
        costs, legal, c_total = min_marginal_costs(events, w)
        assert c_total == pytest.approx(0.0)
        np.testing.assert_allclose(
            costs[0], [0, 0.45, 0.9, 1.4, 1.9, 81.9], rtol=1e-12)
        np.testing.assert_allclose(
            costs[1], [np.inf, 0, 0.45, 0.9, 1.4, 1.9], rtol=1e-12)
        assert legal[0].all() and legal[1, 1:].all() and not legal[1, 0]


class TestLogSoftmax:
    def test_hand_values(self):
        """C=[4,9] (tau=1): log_softmax(-[4,9]) = -[4,9] - lse。
        lse = log(e^-4 + e^-9) = -4 + log(1+e^-5)
        """
        C = np.array([[np.inf, np.inf, np.inf, np.inf, 4.0, 9.0]])
        lp = costs_to_log_p_dp(C, tau=1.0)
        lse = np.log(np.exp(-4) + np.exp(-9))
        assert lp[0, :4].tolist() == [-np.inf] * 4
        assert lp[0, 4] == pytest.approx(-4 - lse)
        assert lp[0, 5] == pytest.approx(-9 - lse)

    def test_prob_sum_one_and_illegal_neg_inf(self):
        rng_costs = np.array([
            [np.inf, 2.0, 5.0, np.inf, 1.0, 3.0],
            [0.5, np.inf, np.inf, np.inf, np.inf, 2.5],
        ])
        lp = costs_to_log_p_dp(rng_costs, tau=0.7)
        assert (np.exp(lp).sum(axis=1) == pytest.approx([1.0, 1.0]))
        for i in range(2):
            illegal = ~np.isfinite(rng_costs[i])
            assert (lp[i, illegal] == -np.inf).all()
            assert np.isfinite(lp[i, ~illegal]).all()

    def test_argmax_tau_invariant(self):
        """argmax log_p_dp = argmin C, 与 tau 无关。"""
        C = np.array([[np.inf, 3.0, 1.0, np.inf, 2.0, 4.0]])
        for tau in (0.1, 0.5, 1.0, 8.0):
            assert int(np.argmax(costs_to_log_p_dp(C, tau)[0])) == 2

    def test_tau_sharpness(self):
        """tau 变小 -> 分布更尖 (最优弦概率增大)。"""
        C = np.array([[np.inf, 3.0, 1.0, np.inf, 2.0, 4.0]])
        p_wide = np.exp(costs_to_log_p_dp(C, tau=8.0)[0])
        p_sharp = np.exp(costs_to_log_p_dp(C, tau=0.2)[0])
        assert p_sharp[2] > p_wide[2]

    def test_no_legal_string_raises(self):
        with pytest.raises(ValueError, match="no legal string"):
            costs_to_log_p_dp(np.full((1, 6), np.inf), tau=1.0)


class TestBuildTrackPrior:
    def test_internal_consistency(self):
        events = _events([
            (64, 0.00, 0, 0, 0, 1),
            (59, 0.50, 1, 0, 1, 2),
            (55, 0.51, 2, 0, 1, 2),
            (67, 1.00, 0, 3, 2, 1),
            (62, 1.50, 1, 3, 3, 2),
            (66, 1.51, 0, 2, 3, 2),
            (71, 2.00, 0, 7, 4, 1),
        ])
        prior = build_track_prior(events, DEFAULT_WEIGHTS, tau=1.0)
        assert prior["costs"].shape == (7, 6)
        # 内部一致性断言在 build_track_prior 内部已检查, 这里验证返回结构
        assert prior["legal_mask"].dtype == bool
        assert np.isfinite(prior["c_total"])

    def test_single_note_track(self):
        events = _events([(64, 0.0, 0, 0, 0, 1)])
        prior = build_track_prior(events, DEFAULT_WEIGHTS, tau=1.0)
        assert np.isfinite(prior["costs"][0]).sum() == 6  # 全部 6 弦合法
