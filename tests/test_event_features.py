"""S4.1: event_features.py 单元测试。

覆盖 STAGE4_PLAN 第 6 节 S4.1 判据:
    - beat_phase ∈ [0,1) 编码正确（含 1.000 浮点边界与负值回卷）
    - log-duration 单调
    - 无力度字段读取（源码级断言）+ 白名单外字段不影响输出（功能断言）
    - 空/异常 duration 处理
    - (数据存在时) 全量 62476 事件特征化无 NaN/Inf
"""
import json
import math
import os
import sys

import numpy as np
import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from features.event_features import (  # noqa: E402
    FEATURE_VERSION, PITCH_MIN, PITCH_MAX, PITCH_VOCAB_SIZE, PITCH_EMBED_DIM,
    CONTINUOUS_FEATURES, CONTINUOUS_DIM, TOTAL_DIM, MIN_DURATION,
    USED_FIELDS,
    normalize_beat_phase, safe_log_duration, normalize_chord_size,
    pitch_to_index, event_continuous_features, featurize_events,
    feature_spec, EventFeatureEncoder,
)

EVENTS_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "events_all.jsonl")
MODULE_PATH = os.path.join(PROJECT_ROOT, "src", "features", "event_features.py")


def _module_source() -> str:
    with open(MODULE_PATH, "r", encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------
# 1. 源码级约束 (总计划硬约束: 不使用力度特征)
# ---------------------------------------------------------------

class TestSourceLevelConstraints:
    def test_no_velocity_in_source(self):
        """源码级断言: 模块源文件中不得出现力度字段名。"""
        assert "velocity" not in _module_source().lower()

    def test_used_fields_whitelist(self):
        """特征字段白名单固定为 4 个输入字段。"""
        assert set(USED_FIELDS) == {"pitch", "duration", "beat_phase", "chord_size"}

    def test_extra_fields_functionally_ignored(self):
        """功能断言: 白名单外字段（含力度字段）不影响连续特征输出。"""
        base = {"pitch": 55, "duration": 0.4, "beat_phase": 0.3, "chord_size": 2}
        with_extra = dict(base, velocity=100.0)
        assert event_continuous_features(base) == event_continuous_features(with_extra)


# ---------------------------------------------------------------
# 2. beat_phase 编码 (S4.1 测试要求: beat_phase∈[0,1) 编码正确)
# ---------------------------------------------------------------

class TestBeatPhase:
    def test_quarter_points(self):
        assert normalize_beat_phase(0.0) == 0.0
        assert normalize_beat_phase(0.25) == pytest.approx(0.25)
        assert normalize_beat_phase(0.5) == pytest.approx(0.5)
        assert normalize_beat_phase(0.75) == pytest.approx(0.75)

    def test_output_always_in_unit_interval(self):
        for phi in [0.0, 0.1, 0.5, 0.999, 1.0, 1.0001, 2.7, -0.25, -3.3]:
            assert 0.0 <= normalize_beat_phase(phi) < 1.0

    def test_float_boundary_1_000_wraps_to_zero(self):
        """9/11 预检发现的 beat_phase=1.000 边界事件: 语义为整拍 0.0。"""
        assert normalize_beat_phase(1.0) == 0.0

    def test_negative_wraps_periodically(self):
        assert normalize_beat_phase(-0.25) == pytest.approx(0.75)
        assert normalize_beat_phase(-3.3) == pytest.approx(0.7, abs=1e-9)

    def test_invalid_values_fall_back_to_zero(self):
        for bad in [None, float("nan"), float("inf"), "abc", {}]:
            assert normalize_beat_phase(bad) == 0.0

    def test_trig_encoding_in_features(self):
        """连续特征中 sin/cos 与相位对应正确。"""
        f0 = event_continuous_features({"duration": 0.5, "beat_phase": 0.0, "chord_size": 1})
        assert f0[1] == pytest.approx(0.0, abs=1e-7)  # sin(0)
        assert f0[2] == pytest.approx(1.0, abs=1e-7)  # cos(0)
        fq = event_continuous_features({"duration": 0.5, "beat_phase": 0.25, "chord_size": 1})
        assert fq[1] == pytest.approx(1.0, abs=1e-7)  # sin(pi/2)
        assert fq[2] == pytest.approx(0.0, abs=1e-7)  # cos(pi/2)
        fh = event_continuous_features({"duration": 0.5, "beat_phase": 0.5, "chord_size": 1})
        assert fh[1] == pytest.approx(0.0, abs=1e-7)
        assert fh[2] == pytest.approx(-1.0, abs=1e-7)

    def test_boundary_phase_1_000_encodes_as_onbeat(self):
        """beat_phase=1.000 经 %1.0 后与 0.0 编码完全一致。"""
        f_boundary = event_continuous_features({"duration": 0.5, "beat_phase": 1.0, "chord_size": 1})
        f_zero = event_continuous_features({"duration": 0.5, "beat_phase": 0.0, "chord_size": 1})
        assert f_boundary[1] == pytest.approx(f_zero[1], abs=1e-12)
        assert f_boundary[2] == pytest.approx(f_zero[2], abs=1e-12)


# ---------------------------------------------------------------
# 3. log-duration (S4.1 测试要求: 单调、空/异常处理)
# ---------------------------------------------------------------

class TestLogDuration:
    def test_strictly_monotonic(self):
        values = [safe_log_duration(d) for d in [0.01, 0.1, 1.0, 10.0]]
        assert values == sorted(values)
        assert len(set(values)) == 4  # 严格递增, 无并列

    def test_known_values(self):
        assert safe_log_duration(1.0) == pytest.approx(0.0)
        assert safe_log_duration(math.e) == pytest.approx(1.0)

    def test_invalid_values_fall_back(self):
        fallback = math.log(MIN_DURATION)
        for bad in [None, 0.0, -0.5, float("nan"), float("inf"), -float("inf"), "abc"]:
            assert safe_log_duration(bad) == pytest.approx(fallback)

    def test_missing_key_is_finite(self):
        """事件缺 duration 字段: 输出有限值, 不抛异常。"""
        feats = event_continuous_features({"beat_phase": 0.0, "chord_size": 1})
        assert math.isfinite(feats[0])
        assert feats[0] == pytest.approx(math.log(MIN_DURATION))


# ---------------------------------------------------------------
# 4. chord_size 归一化
# ---------------------------------------------------------------

class TestChordSize:
    def test_normalization(self):
        assert normalize_chord_size(1) == pytest.approx(1 / 6)
        assert normalize_chord_size(3) == pytest.approx(0.5)
        assert normalize_chord_size(6) == pytest.approx(1.0)

    def test_clamped_to_valid_range(self):
        assert normalize_chord_size(0) == pytest.approx(1 / 6)
        assert normalize_chord_size(-2) == pytest.approx(1 / 6)
        assert normalize_chord_size(10) == pytest.approx(1.0)

    def test_invalid_falls_back_to_single_note(self):
        for bad in [None, "x", float("nan")]:
            assert normalize_chord_size(bad) == pytest.approx(1 / 6)


# ---------------------------------------------------------------
# 5. pitch 词表下标
# ---------------------------------------------------------------

class TestPitchIndex:
    def test_vocab_size_matches_legal_range(self):
        """词表上下界与 legal_strings 可演奏范围一致 (40..88)。"""
        assert PITCH_MIN == 40
        assert PITCH_MAX == 88
        assert PITCH_VOCAB_SIZE == 49

    def test_boundary_mapping(self):
        assert pitch_to_index(PITCH_MIN) == 0
        assert pitch_to_index(PITCH_MAX) == PITCH_VOCAB_SIZE - 1

    def test_interior_mapping(self):
        assert pitch_to_index(55) == 15
        assert pitch_to_index(64) == 24

    def test_out_of_range_clamps_to_boundary(self):
        """越界 pitch (Stage 6 GAPS 异常输出) 截断到词表边界而非崩溃。"""
        assert pitch_to_index(20) == 0
        assert pitch_to_index(39) == 0
        assert pitch_to_index(89) == PITCH_VOCAB_SIZE - 1
        assert pitch_to_index(120) == PITCH_VOCAB_SIZE - 1

    def test_float_pitch_rounds(self):
        assert pitch_to_index(51.0368) == pitch_to_index(51)
        assert pitch_to_index(51.6) == pitch_to_index(52)

    def test_invalid_falls_back_to_zero(self):
        for bad in [None, float("nan"), "x"]:
            assert pitch_to_index(bad) == 0


# ---------------------------------------------------------------
# 6. 特征布局 / 版本 / 规格
# ---------------------------------------------------------------

class TestFeatureLayout:
    def test_dims(self):
        assert PITCH_EMBED_DIM == 32
        assert CONTINUOUS_DIM == 4
        assert TOTAL_DIM == PITCH_EMBED_DIM + CONTINUOUS_DIM == 36
        assert CONTINUOUS_FEATURES == [
            "log_duration", "beat_sin", "beat_cos", "chord_size_norm",
        ]

    def test_feature_version(self):
        assert isinstance(FEATURE_VERSION, str) and FEATURE_VERSION

    def test_feature_spec_fields(self):
        spec = feature_spec()
        assert spec["feature_version"] == FEATURE_VERSION
        assert spec["used_fields"] == list(USED_FIELDS)
        assert spec["pitch_vocab"] == {"min": 40, "max": 88, "size": 49}
        assert spec["pitch_embed_dim"] == 32
        assert spec["continuous_features"] == CONTINUOUS_FEATURES
        assert spec["total_dim"] == 36


# ---------------------------------------------------------------
# 7. 批量特征化
# ---------------------------------------------------------------

class TestFeaturizeEvents:
    def test_shapes_and_dtypes(self):
        events = [
            {"pitch": 51, "duration": 0.4, "beat_phase": 0.1, "chord_size": 3},
            {"pitch": 65, "duration": 0.45, "beat_phase": 0.1071, "chord_size": 3},
            {"pitch": 40, "duration": 0.9, "beat_phase": 0.0, "chord_size": 1},
        ]
        out = featurize_events(events)
        assert out["pitch_index"].shape == (3,)
        assert out["pitch_index"].dtype == np.int64
        assert out["continuous"].shape == (3, 4)
        assert out["continuous"].dtype == np.float32

    def test_values_match_scalar_functions(self):
        events = [{"pitch": 60, "duration": 1.5, "beat_phase": 0.5, "chord_size": 4}]
        out = featurize_events(events)
        assert out["pitch_index"][0] == pitch_to_index(60)
        expected = event_continuous_features(events[0])
        np.testing.assert_allclose(out["continuous"][0], expected, atol=1e-6)

    def test_empty_input(self):
        out = featurize_events([])
        assert out["pitch_index"].shape == (0,)
        assert out["continuous"].shape == (0, 4)

    def test_real_first_record_finite(self):
        """数据文件存在时: 首条真实记录特征化为有限值。"""
        if not os.path.exists(EVENTS_PATH):
            pytest.skip("events_all.jsonl 不存在")
        with open(EVENTS_PATH, "r", encoding="utf-8") as f:
            first = json.loads(f.readline())
        feats = event_continuous_features(first)
        assert all(math.isfinite(v) for v in feats)


# ---------------------------------------------------------------
# 8. torch 编码器
# ---------------------------------------------------------------

class TestEventFeatureEncoder:
    def test_output_shape_and_dtype(self):
        torch.manual_seed(0)
        enc = EventFeatureEncoder()
        pitch_idx = torch.tensor([0, 15, 48], dtype=torch.int64)
        cont = torch.randn(3, CONTINUOUS_DIM)
        out = enc(pitch_idx, cont)
        assert out.shape == (3, TOTAL_DIM)
        assert out.dtype == torch.float32

    def test_concat_layout(self):
        """前 32 维来自 pitch embedding, 后 4 维为连续特征原样拼接。"""
        torch.manual_seed(0)
        enc = EventFeatureEncoder()
        pitch_idx = torch.tensor([7], dtype=torch.int64)
        cont = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
        out = enc(pitch_idx, cont)
        expected_emb = enc.pitch_embedding(pitch_idx)
        np.testing.assert_allclose(
            out[:, :PITCH_EMBED_DIM].detach().numpy(),
            expected_emb.detach().numpy(), atol=1e-6,
        )
        np.testing.assert_allclose(
            out[:, PITCH_EMBED_DIM:].detach().numpy(), cont.numpy(), atol=1e-6,
        )

    def test_different_pitches_different_embeddings(self):
        torch.manual_seed(0)
        enc = EventFeatureEncoder()
        cont = torch.zeros(2, CONTINUOUS_DIM)
        out = enc(torch.tensor([3, 40], dtype=torch.int64), cont)
        assert not torch.allclose(out[0, :PITCH_EMBED_DIM], out[1, :PITCH_EMBED_DIM])

    def test_rejects_wrong_continuous_dim(self):
        enc = EventFeatureEncoder()
        with pytest.raises(ValueError):
            enc(torch.zeros(1, dtype=torch.int64), torch.zeros(1, 3))

    def test_gradient_flows_to_embedding(self):
        enc = EventFeatureEncoder()
        out = enc(torch.tensor([5]), torch.randn(1, CONTINUOUS_DIM))
        out.sum().backward()
        assert enc.pitch_embedding.weight.grad is not None


# ---------------------------------------------------------------
# 9. 全量数据验证 (S4.1 判据: 62476 事件特征化无 NaN)
# ---------------------------------------------------------------

@pytest.mark.skipif(not os.path.exists(EVENTS_PATH), reason="events_all.jsonl 不存在")
class TestFullDataset:
    def test_all_62476_events_finite(self):
        events = []
        with open(EVENTS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    events.append(json.loads(line))
        assert len(events) == 62476
        out = featurize_events(events)
        assert np.isfinite(out["continuous"]).all(), "连续特征存在 NaN/Inf"
        assert out["pitch_index"].min() >= 0
        assert out["pitch_index"].max() < PITCH_VOCAB_SIZE

    def test_whitelist_fields_present_in_data(self):
        with open(EVENTS_PATH, "r", encoding="utf-8") as f:
            first = json.loads(f.readline())
        for field in USED_FIELDS:
            assert field in first, f"数据缺少白名单字段 {field}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
