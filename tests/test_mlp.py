"""S4.2: mlp.py 单元测试。

覆盖 STAGE4_PLAN 第 6 节 S4.2 判据:
    - 输出形状 (B, 6)
    - 非法弦 logit = -inf
    - 同 seed 确定性初始化
    - 合法 mask 与 baselines.legal_strings 一致性
    - 核心判据: 任意 pitch 下 softmax 后非法弦概率恒 0
"""
import copy
import os
import sys

import pytest
import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.legal_strings import (  # noqa: E402
    MAX_FRET, N_STRINGS, OPEN_PITCH, legal_mask,
)
from features.event_features import (  # noqa: E402
    CONTINUOUS_DIM, PITCH_MAX, PITCH_MIN, TOTAL_DIM,
)
from models.mlp import ILLEGAL_LOGIT, MLPClassifier, MLPModel, compute_legal_mask  # noqa: E402


def _random_features(batch: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, TOTAL_DIM, generator=g)


# ---------------------------------------------------------------
# 1. 网络结构 (总计划 4.4: 2x128 + Dropout(0.2) + Linear(6))
# ---------------------------------------------------------------

class TestArchitecture:
    def test_layer_sequence(self):
        model = MLPClassifier()
        layers = list(model.net)
        assert len(layers) == 7
        assert isinstance(layers[0], torch.nn.Linear) and layers[0].in_features == TOTAL_DIM
        assert layers[0].out_features == 128
        assert isinstance(layers[1], torch.nn.ReLU)
        assert isinstance(layers[2], torch.nn.Dropout) and layers[2].p == 0.2
        assert isinstance(layers[3], torch.nn.Linear) and layers[3].out_features == 128
        assert isinstance(layers[4], torch.nn.ReLU)
        assert isinstance(layers[5], torch.nn.Dropout) and layers[5].p == 0.2
        assert isinstance(layers[6], torch.nn.Linear) and layers[6].out_features == N_STRINGS

    def test_output_shape(self):
        model = MLPClassifier()
        model.eval()
        out = model(_random_features(8), torch.arange(8))
        assert out.shape == (8, 6)

    def test_config(self):
        model = MLPClassifier()
        cfg = model.config()
        assert cfg["model"] == "mlp"
        assert cfg["input_dim"] == TOTAL_DIM == 36
        assert cfg["hidden_dim"] == 128
        assert cfg["n_strings"] == 6
        assert cfg["dropout"] == 0.2


# ---------------------------------------------------------------
# 2. 合法弦 mask (与 legal_strings 一致性)
# ---------------------------------------------------------------

class TestLegalMask:
    def test_consistent_with_legal_strings(self):
        """批量 torch mask 与纯 Python legal_mask 逐位一致 (全部可演奏音高)。"""
        vocab_indices = torch.arange(0, PITCH_MAX - PITCH_MIN + 1)  # 0..48
        mask = compute_legal_mask(vocab_indices)
        assert mask.shape == (49, 6)
        for i, idx in enumerate(vocab_indices.tolist()):
            expected = torch.tensor(legal_mask(idx + PITCH_MIN), dtype=torch.bool)
            assert torch.equal(mask[i], expected), f"pitch {idx + PITCH_MIN} mask 不一致"

    def test_known_pitch_masks(self):
        """pitch=40 仅弦5; pitch=64 六弦全可; pitch=55 四弦可 (0/5/10/15品)。"""
        idx = lambda p: p - PITCH_MIN
        m40 = compute_legal_mask(torch.tensor([idx(40)]))
        assert m40.tolist() == [[False, False, False, False, False, True]]
        m64 = compute_legal_mask(torch.tensor([idx(64)]))
        assert m64.tolist() == [[True] * 6]
        m55 = compute_legal_mask(torch.tensor([idx(55)]))
        assert m55.tolist() == [[False, False, True, True, True, True]]

    def test_fret_bounds_consistent(self):
        """mask=True 的位置满足 fret = pitch - open_pitch[string] ∈ [0, 24]。"""
        idx = torch.arange(0, 49)
        mask = compute_legal_mask(idx)
        for i in range(49):
            pitch = idx[i].item() + PITCH_MIN
            for s in range(6):
                if mask[i, s]:
                    assert 0 <= pitch - OPEN_PITCH[s] <= MAX_FRET

    def test_rejects_non_1d(self):
        with pytest.raises(ValueError):
            compute_legal_mask(torch.zeros(2, 2))

    def test_rejects_unplayable_pitch(self):
        """词表下标越界导致音高不可演奏时显式报错, 而非静默产生全 -inf。"""
        with pytest.raises(ValueError):
            compute_legal_mask(torch.tensor([-1]))  # raw pitch 39 < 40
        with pytest.raises(ValueError):
            compute_legal_mask(torch.tensor([49]))  # raw pitch 89 > 88


# ---------------------------------------------------------------
# 3. 非法弦 logit = -inf
# ---------------------------------------------------------------

class TestIllegalLogit:
    def test_masked_logits_are_neg_inf(self):
        model = MLPClassifier()
        model.eval()
        batch = 49
        pitch_idx = torch.arange(batch)
        out = model(_random_features(batch), pitch_idx)
        mask = compute_legal_mask(pitch_idx)
        assert torch.isinf(out[~mask]).all()
        assert (out[~mask] == ILLEGAL_LOGIT).all()
        assert torch.isfinite(out[mask]).all()

    def test_single_legal_string_case(self):
        """pitch=40 只有弦5合法: 其余 5 个 logit 必为 -inf。"""
        model = MLPClassifier()
        model.eval()
        idx = torch.tensor([40 - PITCH_MIN])
        out = model(_random_features(1), idx)
        assert out[0, :5].tolist() == [float("-inf")] * 5
        assert torch.isfinite(out[0, 5])


# ---------------------------------------------------------------
# 4. 核心判据: 任意 pitch 下 softmax 后非法弦概率恒 0
# ---------------------------------------------------------------

class TestSoftmaxZeroProbability:
    def test_all_playable_pitches_individual(self):
        """逐个音高 (40..88) 检查: 非法弦概率恒为 0, 合法弦概率和为 1。"""
        model = MLPClassifier()
        model.eval()
        for pitch in range(40, 89):
            idx = torch.tensor([pitch - PITCH_MIN])
            probs = F.softmax(model(_random_features(1, seed=pitch), idx), dim=-1)
            expected = torch.tensor(legal_mask(pitch), dtype=torch.bool)
            assert (probs[0, ~expected] == 0.0).all(), f"pitch {pitch} 非法弦概率非零"
            assert probs[0, expected].sum().item() == pytest.approx(1.0, abs=1e-6)

    def test_batched_pitches(self):
        model = MLPClassifier()
        model.eval()
        idx = torch.arange(0, 49)
        probs = F.softmax(model(_random_features(49), idx), dim=-1)
        mask = compute_legal_mask(idx)
        assert (probs[~mask] == 0.0).all()
        legal_sums = probs.masked_fill(~mask, 0.0).sum(dim=-1)
        assert torch.allclose(legal_sums, torch.ones(49), atol=1e-6)


# ---------------------------------------------------------------
# 5. 确定性初始化 (同 seed -> 同权重)
# ---------------------------------------------------------------

class TestDeterministicInit:
    def test_same_seed_same_weights(self):
        torch.manual_seed(0)
        m1 = MLPClassifier()
        torch.manual_seed(0)
        m2 = MLPClassifier()
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            assert torch.equal(p1, p2)

    def test_different_seed_different_weights(self):
        torch.manual_seed(0)
        m1 = MLPClassifier()
        torch.manual_seed(1)
        m2 = MLPClassifier()
        w1 = next(m1.parameters())
        w2 = next(m2.parameters())
        assert not torch.equal(w1, w2)


# ---------------------------------------------------------------
# 6. 梯度与 eval 确定性
# ---------------------------------------------------------------

class TestTrainingBehaviour:
    def test_gradient_flows(self):
        model = MLPClassifier()
        features = _random_features(4)
        pitch_idx = torch.tensor([0, 15, 24, 48])
        logits = model(features, pitch_idx)
        # 真值弦取每行的第一个合法弦 (真实数据中 GT 弦恒合法)
        mask = compute_legal_mask(pitch_idx)
        labels = mask.float().argmax(dim=1)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        assert model.net[0].weight.grad is not None
        assert torch.isfinite(model.net[0].weight.grad).all()

    def test_eval_mode_deterministic(self):
        model = MLPClassifier()
        model.eval()
        features = _random_features(16, seed=3)
        idx = torch.tensor([5, 10, 15, 20, 25, 30, 35, 40, 45, 48, 0, 7, 12, 33, 44, 2])
        out1 = model(features, idx)
        out2 = model(features, idx)
        assert torch.equal(out1, out2)

    def test_train_mode_dropout_active(self):
        """train 模式下 dropout 生效 (两次前向不完全相等)。"""
        torch.manual_seed(0)
        model = MLPClassifier()
        model.train()
        features = _random_features(16, seed=3)
        idx = torch.arange(16) % 49
        out1 = model(features, idx)
        out2 = model(features, idx)
        assert not torch.allclose(out1, out2)


# ---------------------------------------------------------------
# 7. 完整模型组合 (S4.3: EventFeatureEncoder + MLPClassifier)
# ---------------------------------------------------------------

class TestMLPModelComposition:
    def test_forward_shape_and_mask_property(self):
        torch.manual_seed(0)
        model = MLPModel().eval()
        pitch_idx = torch.arange(0, 49)
        cont = torch.randn(49, CONTINUOUS_DIM)
        logits = model(pitch_idx, cont)
        assert logits.shape == (49, 6)
        probs = F.softmax(logits, dim=-1)
        mask = compute_legal_mask(pitch_idx)
        assert (probs[~mask] == 0.0).all()

    def test_config_merges_encoder_and_classifier(self):
        cfg = MLPModel().config()
        assert cfg["model"] == "mlp"
        assert cfg["input_dim"] == TOTAL_DIM == 36
        assert cfg["pitch_embed_dim"] == 32
        assert cfg["hidden_dim"] == 128
        assert cfg["dropout"] == 0.2

    def test_state_dict_roundtrip(self):
        """保存/加载权重后前向输出完全一致 (checkpoint 复现依据)。"""
        torch.manual_seed(0)
        m1 = MLPModel().eval()
        state = copy.deepcopy(m1.state_dict())
        m2 = MLPModel().eval()
        m2.load_state_dict(state)
        pitch_idx = torch.tensor([5, 20, 44])
        cont = torch.randn(3, CONTINUOUS_DIM)
        assert torch.equal(m1(pitch_idx, cont), m2(pitch_idx, cont))
