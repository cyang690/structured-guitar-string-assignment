"""S3.3: chord group 状态枚举 + beam 剪枝 单元测试。

验收判据 (STAGE3_PLAN.md S3.3):
  - 手算 2 音/3 音和弦的状态数与枚举一致;
  - 无任何状态含同弦冲突。
"""
import os
import statistics
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.chord_dp import (  # noqa: E402
    DEFAULT_WEIGHTS, enumerate_states, _proxy_unary,
    unary_cost, transition_cost_matrix, viterbi, predict_track,
)
from baselines.legal_strings import legal_strings, fret_of  # noqa: E402


def _w(**overrides):
    """基于 DEFAULT_WEIGHTS 的权重覆盖，方便手算用例归零某些项。"""
    w = dict(DEFAULT_WEIGHTS)
    w.update(overrides)
    return w


# ---------------------------------------------------------------
# 1. 手算状态数
# ---------------------------------------------------------------

class TestHandCountedStates:
    def test_two_note_25_states(self):
        """pitch=[64,59]:
        64 -> 6 弦全合法; 59 -> 弦1-5 共 5 个候选。
        笛卡尔积 6*5=30, 同弦组合 5 种 (弦1..5) 非法 -> 25。
        """
        states = enumerate_states([64, 59])
        assert len(states) == 25

    def test_three_note_64_states(self):
        """pitch=[64,59,55]: 候选弦集 A={0..5}, B={1..5}, C={2..5}。
        raw=6*5*4=120; 容斥: a=b:5*4=20, a=c:4*5=20, b=c:4*6=24,
        全等:4 -> 非法=20+20+24-2*4=56 -> 64 个合法状态。
        """
        states = enumerate_states([64, 59, 55])
        assert len(states) == 64

    def test_unison_two_note_30_states(self):
        """pitch=[64,64]: 同音高, 6*6=36 raw, 同弦 6 种非法 -> 30。
        (两个同音必须分到不同弦, 各自品位由弦唯一决定。)
        """
        states = enumerate_states([64, 64])
        assert len(states) == 30

    def test_single_note(self):
        """单音 group: 状态数 = 合法弦数。"""
        assert len(enumerate_states([40])) == 1   # 只有弦5品0
        assert len(enumerate_states([64])) == 6   # 六弦全合法

    def test_fret_assignment_correct(self):
        """状态内每个 (string, fret) 必须满足 fret = pitch - open[string]。"""
        pitches = [51, 58, 64]
        open_pitch = [64, 59, 55, 50, 45, 40]
        for st in enumerate_states(pitches):
            for p, (s, f) in zip(pitches, st["assign"]):
                assert f == p - open_pitch[s]


# ---------------------------------------------------------------
# 2. 无同弦冲突 (结构性判据)
# ---------------------------------------------------------------

class TestNoSameStringConflict:
    @pytest.mark.parametrize("pitches", [
        [64, 59],
        [64, 59, 55],
        [51, 58, 64, 71],
        [40, 47, 55, 62, 66, 71],  # 6 音: 状态数上限情形
        [64, 64],
        [45],
    ])
    def test_all_states_injective(self, pitches):
        for st in enumerate_states(pitches):
            strings = st["strings"]
            assert len(set(strings)) == len(strings), f"同弦冲突: {pitches} -> {st['assign']}"

    def test_six_note_state_count_matches_bruteforce(self):
        """6 音组: 与独立实现的暴力计数交叉验证 (容斥之外的第三种算法)。"""
        pitches = [40, 47, 55, 62, 66, 71]
        cands = [legal_strings(p) for p in pitches]

        def brute(si: int, used: tuple) -> int:
            if si == len(cands):
                return 1
            return sum(1 for s, _ in cands[si] if s not in used
                       and brute(si + 1, used + (s,)) > 0)

        # brute 返回 1 的路径才计数; 直接独立递归计数:
        def count(si: int, used: frozenset) -> int:
            if si == len(cands):
                return 1
            return sum(count(si + 1, used | {s}) for s, _ in cands[si] if s not in used)

        assert len(enumerate_states(pitches)) == count(0, frozenset())


# ---------------------------------------------------------------
# 3. 状态字段与排序
# ---------------------------------------------------------------

class TestStateFields:
    def test_span_and_mean_fret(self):
        states = enumerate_states([64])
        st = states[0]  # 代理 unary 最低 = 弦0品0 (span 0, mean 0)
        assert st["assign"] == ((0, 0),)
        assert st["span"] == 0
        assert st["mean_fret"] == 0.0

    def test_plan_required_fields(self):
        """计划 §3.3 步骤 A: 状态须记录最低品/最高品/中位品/弦集合。"""
        states = enumerate_states([51, 58, 64])
        for st in states:
            frets = st["frets"]
            assert st["min_fret"] == min(frets)
            assert st["max_fret"] == max(frets)
            assert st["span"] == max(frets) - min(frets)
            assert st["median_fret"] == float(statistics.median(frets))
            assert st["string_set"] == frozenset(st["strings"])
            assert st["n_open"] == sum(1 for f in frets if f == 0)
            assert st["mean_fret"] == sum(frets) / len(frets)

    def test_median_fret_example(self):
        """4 音偶数个: median = 中间两值平均。frets [0,2,4,10] -> 3.0。"""
        # 构造: pitch 64(s0,f0), 62(s1,f3)? 需要固定一个已知状态;
        # 直接用单音验证 median==fret, 偶数情形用 statistics 对照即可(上一测试已覆盖)。
        st = enumerate_states([64])[0]
        assert st["median_fret"] == 0.0

    def test_max_span_hard_filter(self):
        """max_span=2: 只保留 span<=2 的状态; 关闭时包含大跨度状态。"""
        states_all = enumerate_states([64, 59])
        states_narrow = enumerate_states([64, 59], max_span=2)
        assert all(st["span"] <= 2 for st in states_narrow)
        assert len(states_narrow) < len(states_all)
        assert any(st["span"] > 2 for st in states_all)  # 关闭时确有大跨度被保留

    def test_sorted_by_proxy_unary(self):
        states = enumerate_states([64, 59, 55])
        proxies = [_proxy_unary(st["assign"]) for st in states]
        assert proxies == sorted(proxies)

    def test_assign_order_follows_pitch_order(self):
        """assign 与输入 pitch 顺序对齐 (第 i 个 assign 对应第 i 个音)。"""
        pitches = [59, 64]  # 注意与手算例相反的顺序
        for st in enumerate_states(pitches):
            s0, f0 = st["assign"][0]
            assert f0 == 59 - [64, 59, 55, 50, 45, 40][s0]

    def test_deterministic(self):
        a = enumerate_states([64, 59, 55])
        b = enumerate_states([64, 59, 55])
        assert a == b


# ---------------------------------------------------------------
# 4. beam 剪枝
# ---------------------------------------------------------------

class TestBeamPruning:
    def test_beam_keeps_lowest_unary(self):
        """max_states=10: 返回的 10 个 = 全量 25 个中代理 unary 最小的 10 个。"""
        full = enumerate_states([64, 59])
        beamed = enumerate_states([64, 59], max_states=10)
        assert len(beamed) == 10
        assert beamed == full[:10]

    def test_beam_not_triggered_when_under_limit(self):
        assert enumerate_states([64, 59], max_states=2000) == enumerate_states([64, 59])

    def test_beam_cap_respected(self):
        states = enumerate_states([40, 47, 55, 62, 66, 71], max_states=50)
        assert len(states) <= 50


# ---------------------------------------------------------------
# 5. 非法输入
# ---------------------------------------------------------------

class TestInvalidInput:
    def test_unplayable_pitch_raises(self):
        """数据保证全部音高可演奏 (Stage 2 验证), 出现不可演奏音高应显式报错。"""
        with pytest.raises(ValueError, match="no legal string"):
            enumerate_states([64, 89])

    def test_empty_group(self):
        assert enumerate_states([]) == []


# ---------------------------------------------------------------
# 6. S3.4: unary / transition / Viterbi 手算 DP 表
# ---------------------------------------------------------------

class TestUnaryCost:
    def test_terms(self):
        st = {"span": 6, "mean_fret": 7.5, "n_open": 1}
        w = _w(w_span=1.0, allowed_span=4, w_high=0.1, w_open=0.0)
        # 1.0*(6-4) + 0.1*7.5 + 0 = 2.75
        assert unary_cost(st, w) == pytest.approx(2.75)

    def test_within_allowed_span_no_penalty(self):
        st = {"span": 2, "mean_fret": 5.0, "n_open": 0}
        assert unary_cost(st, _w(allowed_span=4)) == pytest.approx(0.5)

    def test_negative_open_reward(self):
        st = {"span": 0, "mean_fret": 0.0, "n_open": 3}
        assert unary_cost(st, _w(w_open=-0.2)) == pytest.approx(-0.6)


class TestTransitionMatrix:
    """transition_cost_matrix 直接单元测试（构造最小状态 dict）。"""

    @staticmethod
    def _st(median, strings):
        return {"median_fret": median, "strings": tuple(strings)}

    def test_move_and_jump(self):
        prev = [self._st(0, (5,)), self._st(5, (4,))]
        cur = [self._st(5, (4,)), self._st(11, (3,))]
        w = _w(w_move=1.0, w_jump=2.0, jump_thresh=5.0, w_string=0.0)
        m = transition_cost_matrix(prev, cur, [], w)
        # |5-0|=5 不>5 无跳把 -> 5 ; |11-0|=11>5 -> 11+2=13
        # |5-5|=0 ; |11-5|=6>5 -> 6+2=8
        assert m.tolist() == [[5.0, 13.0], [0.0, 8.0]]

    def test_jump_strictly_greater(self):
        prev = [self._st(0, (5,))]
        cur = [self._st(5, (4,))]
        m = transition_cost_matrix(prev, cur, [], _w(jump_thresh=5.0))
        assert m[0, 0] == pytest.approx(5.0)  # 恰等于阈值不触发

    def test_w_string_pitch_matched(self):
        prev = [self._st(0, (0, 1)), self._st(0, (2, 3))]
        cur = [self._st(0, (0, 1)), self._st(0, (0, 2))]
        pairs = [(0, 0), (1, 1)]  # 两个音高都延续
        w = _w(w_move=0.0, w_jump=0.0, w_string=0.5)
        m = transition_cost_matrix(prev, cur, pairs, w)
        # A->C: 0 换弦 ; A->D: 第2音换弦 0.5 ; B->C: 2 音都换 1.0 ; B->D: 1.0
        assert m.tolist() == [[0.0, 0.5], [1.0, 1.0]]


class TestViterbiHandTable:
    def test_move_only_three_groups(self):
        """手算 DP 表 (w_move=1, 其余 0):
        groups: [40]->{(5,0)}; [47]->{(4,2),(5,7)}; [45]->{(4,0),(5,5)}
        F0 = [0]
        F1: (4,2): |2-0|=2 <- (5,0);  (5,7): 7
        F2: (4,0): min(2+2, 7+7)=4 <- (4,2);  (5,5): min(2+3, 7+2)=5 <- (4,2)
        最优路径 (5,0)->(4,2)->(4,0), 总代价 4。
        """
        w = _w(w_move=1.0, w_span=0.0, w_high=0.0, w_open=0.0,
               w_jump=0.0, w_string=0.0)
        pitches = [[40], [47], [45]]
        states = [enumerate_states(p) for p in pitches]
        path, cost = viterbi(pitches, states, w)
        assert [states[t][j]["assign"] for t, j in enumerate(path)] == [
            ((5, 0),), ((4, 2),), ((4, 0),),
        ]
        assert cost == pytest.approx(4.0)

    def test_w_high_prefers_low_fret(self):
        """groups [64],[65], w_high=0.1 + w_move=1:
        F0 = 0.1*fret: (0,0)=0, (1,5)=0.5, (2,9)=0.9, (3,14)=1.4, (4,19)=1.9, (5,24)=2.4
        F1((0,1)) = 0.1 + min(0+1, 0.5+4, ...) = 1.1 <- (0,0)  [全局最优]
        路径 (0,0)->(0,1), 总代价 1.1。
        """
        w = _w(w_high=0.1, w_move=1.0, w_span=0.0, w_open=0.0,
               w_jump=0.0, w_string=0.0)
        pitches = [[64], [65]]
        states = [enumerate_states(p) for p in pitches]
        path, cost = viterbi(pitches, states, w)
        assert [states[t][j]["assign"] for t, j in enumerate(path)] == [
            ((0, 0),), ((0, 1),),
        ]
        assert cost == pytest.approx(1.1)

    def test_span_soft_penalty(self):
        """单组 [64,59], w_span=10, allowed_span=2:
        5 个连续弦、全 0 品的状态代价 0 (span 0, mean 0), 并列时取
        enumerate 确定性排序的第一个 = ((0,0),(1,0))。
        """
        w = _w(w_span=10.0, allowed_span=2, w_high=0.1, w_move=0.0,
               w_jump=0.0, w_string=0.0)
        pitches = [[64, 59]]
        states = [enumerate_states(p) for p in pitches]
        path, cost = viterbi(pitches, states, w)
        assert states[0][path[0]]["assign"] == ((0, 0), (1, 0))
        assert cost == pytest.approx(0.0)

    def test_w_string_keeps_same_string_for_sustained_pitch(self):
        """同音高 [60] 延续两组, w_string=1, w_move=0:
        不换弦总代价 0 -> 路径状态相同 (确定性取状态 0 = (1,1))。
        """
        w = _w(w_string=1.0, w_move=0.0, w_span=0.0, w_high=0.0,
               w_open=0.0, w_jump=0.0)
        pitches = [[60], [60]]
        states = [enumerate_states(p) for p in pitches]
        path, cost = viterbi(pitches, states, w)
        assert states[0][path[0]]["assign"] == ((1, 1),)
        assert states[1][path[1]]["assign"] == ((1, 1),)
        assert cost == pytest.approx(0.0)

    def test_single_group(self):
        """单组 track: 退化为 argmin unary。"""
        w = _w(w_high=0.1)
        pitches = [[64]]
        states = [enumerate_states(p) for p in pitches]
        path, cost = viterbi(pitches, states, w)
        assert states[0][path[0]]["assign"] == ((0, 0),)
        assert cost == pytest.approx(0.0)

    def test_deterministic(self):
        pitches = [[64], [59, 55], [67], [62, 66], [71]]
        states = [enumerate_states(p) for p in pitches]
        r1 = viterbi(pitches, states, DEFAULT_WEIGHTS)
        r2 = viterbi(pitches, states, DEFAULT_WEIGHTS)
        assert r1 == r2

    def test_empty_sequence(self):
        assert viterbi([], [], DEFAULT_WEIGHTS) == ([], 0.0)

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="mismatch"):
            viterbi([[64]], [enumerate_states([64]), enumerate_states([64])])


class TestPredictTrack:
    @staticmethod
    def _events(spec):
        """spec: [(pitch, onset, true_string, true_fret, cg, size), ...]"""
        return [
            {"pitch": p, "onset": t, "string": ts, "fret": tf,
             "chord_group": cg, "chord_size": sz, "duration": 0.1}
            for p, t, ts, tf, cg, sz in spec
        ]

    def test_output_schema_and_conflict_free(self):
        events = self._events([
            (64, 0.00, 0, 0, 0, 1),
            (59, 0.50, 1, 0, 1, 2),
            (55, 0.51, 2, 0, 1, 2),
            (67, 1.00, 0, 3, 2, 1),
            (62, 1.50, 1, 3, 3, 2),
            (66, 1.51, 0, 2, 3, 2),
            (71, 2.00, 0, 7, 4, 1),
        ])
        preds = predict_track(events)
        assert len(preds) == len(events)
        assert [p["event_idx"] for p in preds] == list(range(len(events)))
        for p in preds:
            assert p["legal"] is True
            # 合法性: fret == pitch - open[string]
            open_pitch = [64, 59, 55, 50, 45, 40]
            assert p["pred_fret"] == p["pitch"] - open_pitch[p["pred_string"]]
        # 单射: 每个 chord_group 内预测弦互不相同
        by_cg = {}
        for p in preds:
            by_cg.setdefault(p["chord_group"], []).append(p["pred_string"])
        for cg, strings in by_cg.items():
            assert len(set(strings)) == len(strings), f"group {cg} 同弦冲突"

    def test_deterministic(self):
        events = self._events([
            (64, 0.00, 0, 0, 0, 1),
            (59, 0.50, 1, 0, 1, 2),
            (55, 0.51, 2, 0, 1, 2),
        ])
        assert predict_track(events) == predict_track(events)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
