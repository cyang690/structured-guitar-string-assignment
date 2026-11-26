"""S5.5: prior_fusion (soft 融合) 单元测试。

覆盖关键性质:
  - alpha=0 时等价于纯神经 argmax
  - alpha→∞ 时等价于纯 DP argmax
  - 非法弦 = -inf
  - 合法弦 fused log p 有限
  - shape mismatch / 负 alpha 报错
"""
import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from models.prior_fusion import soft_fuse  # noqa: E402

INF = float("inf")


class TestSoftFuse:
    """soft_fuse 公式逐元素性质。"""

    def setup_method(self):
        # 2 事件, 6 弦; 事件 0 合法 [5], 事件 1 合法 [4,5]
        self.legal = np.array([
            [False, False, False, False, False, True],
            [False, False, False, False, True, True],
        ], dtype=bool)
        # 神经 log p（合法弦 ≤0）
        self.log_p_neural = np.array([
            [-INF, -INF, -INF, -INF, -INF, 0.0],
            [-INF, -INF, -INF, -INF, -0.5, -0.3],
        ], dtype=np.float64)
        # DP 先验 log p（合法弦 ≤0）
        self.log_p_dp = np.array([
            [-INF, -INF, -INF, -INF, -INF, 0.0],
            [-INF, -INF, -INF, -INF, -0.2, -0.1],
        ], dtype=np.float64)

    def test_alpha_zero_equals_neural(self):
        """alpha=0: fused = log_p_neural, argmax 与纯神经一致。"""
        fused = soft_fuse(self.log_p_neural, self.log_p_dp, alpha=0.0,
                          legal_mask=self.legal)
        # 合法弦处 fused == log_p_neural
        for i in range(2):
            for s in range(6):
                if self.legal[i, s]:
                    assert fused[i, s] == pytest.approx(self.log_p_neural[i, s])
        # argmax
        assert fused.argmax(axis=-1).tolist() == [5, 5]  # 神经选 [5, 5] (-0.0, -0.3)

    def test_alpha_large_equals_dp(self):
        """alpha=1000: fused ≈ alpha * log_p_dp, argmax 与纯 DP 一致。"""
        fused = soft_fuse(self.log_p_neural, self.log_p_dp, alpha=1000.0,
                          legal_mask=self.legal)
        # 事件 1: 神经选 5 (-0.3); DP 选 5 (-0.1) -- 同向
        # 事件 1 在大 alpha 下: fused[1,4]=1000*(-0.2)=-200, fused[1,5]=1000*(-0.1)=-100
        # argmax=5, 与 DP 一致
        assert fused.argmax(axis=-1).tolist() == [5, 5]

    def test_alpha_flip_prediction(self):
        """构造一个 alpha 把神经预测翻转到 DP 预测的 case。

        事件 1: 神经 log p [4=-0.4, 5=-0.1] -> argmax 5
                 DP log p [4=-0.05, 5=-0.5] -> argmax 4
        alpha=1: fused [4=-0.45, 5=-0.6] -> argmax 4 (DP 主导)
        """
        log_p_neural = np.array([
            [-INF, -INF, -INF, -INF, -INF, 0.0],
            [-INF, -INF, -INF, -INF, -0.4, -0.1],
        ])
        log_p_dp = np.array([
            [-INF, -INF, -INF, -INF, -INF, 0.0],
            [-INF, -INF, -INF, -INF, -0.05, -0.5],
        ])
        fused = soft_fuse(log_p_neural, log_p_dp, alpha=1.0, legal_mask=self.legal)
        assert fused.argmax(axis=-1).tolist() == [5, 4]  # alpha=1 把事件 1 翻到 DP 的 4

    def test_illegal_strings_are_neg_inf(self):
        """非法弦 fused = -inf（无论 neural/dp 值如何）。"""
        fused = soft_fuse(self.log_p_neural, self.log_p_dp, alpha=0.5,
                          legal_mask=self.legal)
        for i in range(2):
            for s in range(6):
                if not self.legal[i, s]:
                    assert fused[i, s] == -INF

    def test_legal_strings_finite(self):
        """合法弦 fused 是有限值（neural 与 dp 都有限时）。"""
        # 用全有限的 neural（去掉 -inf，用 -10 替代）
        log_p_neural = np.where(np.isfinite(self.log_p_neural),
                                self.log_p_neural, -10.0)
        fused = soft_fuse(log_p_neural, self.log_p_dp, alpha=1.0,
                          legal_mask=self.legal)
        for i in range(2):
            for s in range(6):
                if self.legal[i, s]:
                    assert np.isfinite(fused[i, s])

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="shape mismatch"):
            soft_fuse(np.zeros((3, 6)), np.zeros((2, 6)), alpha=1.0,
                      legal_mask=np.ones((2, 6), dtype=bool))

    def test_negative_alpha_raises(self):
        with pytest.raises(ValueError, match="alpha 应非负"):
            soft_fuse(self.log_p_neural, self.log_p_dp, alpha=-0.1,
                      legal_mask=self.legal)
