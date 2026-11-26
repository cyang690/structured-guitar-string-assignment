"""S2.7: extract_events.py 的单元测试。

测试关键函数在边界情况下的正确性，防止未来修改代码引入回归:
- 弦编号映射 (GuitarSet data_source 0=低音E -> 我们的 string 5)
- fret 推导
- pitch 取整
- chord_group 聚类 (30ms 阈值 + 防链式效应)
- 异常检测 (fret 越界)
- beats 解析 (list 和 JAMS dict 两种格式)
- beat_phase 计算
"""
import json
import os
import sys

import pytest

# 将 src/data 加入 import 路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src", "data"))

import extract_events as ee  # noqa: E402


# ---------------------------------------------------------------
# 辅助函数: 构造合成 parquet row
# ---------------------------------------------------------------

def make_row(notes_by_string, beats_json=None):
    """构造合成 parquet row。

    notes_by_string: {我们的string编号 0-5: [(time, duration, value), ...]}
    beats_json: beats 列的原始字符串 (None 表示无节拍)
    """
    annotations = []
    for our_string, notes in notes_by_string.items():
        ds = str(5 - our_string)  # GuitarSet data_source 与我们编号相反
        data = [
            {"time": t, "duration": d, "value": v, "confidence": None}
            for t, d, v in notes
        ]
        annotations.append({
            "namespace": "note_midi",
            "annotation_metadata": {"data_source": ds},
            "sandbox": {},
            "data": data,
        })
    return {
        "track_id": "test_track",
        "player_id": "00",
        "mode": "solo",
        "style": "Test",
        "jams": json.dumps({
            "annotations": annotations,
            "file_metadata": {},
            "sandbox": {},
        }),
        "beats": beats_json if beats_json is not None else "",
    }


# ---------------------------------------------------------------
# 1. 基本常量
# ---------------------------------------------------------------

class TestConstants:
    def test_open_pitch_values(self):
        assert ee.OPEN_PITCH == [64, 59, 55, 50, 45, 40]

    def test_chord_tolerance_is_30ms(self):
        assert ee.CHORD_ONSET_TOLERANCE == 0.030

    def test_fret_range(self):
        assert ee.MIN_FRET == 0
        assert ee.MAX_FRET == 24


# ---------------------------------------------------------------
# 2. 弦编号映射
# ---------------------------------------------------------------

class TestStringMapping:
    def test_data_source_zero_maps_to_low_e(self):
        """GuitarSet data_source='0' 是低音 E，应映射为 string 5。"""
        row = make_row({5: [(1.0, 0.5, 40.0)]})  # 低音 E 空弦
        events, anomalies = ee.extract_events_from_row(row)
        assert len(events) == 1
        assert events[0]["string"] == 5

    def test_data_source_five_maps_to_high_e(self):
        """GuitarSet data_source='5' 是高音 E，应映射为 string 0。"""
        row = make_row({0: [(1.0, 0.5, 64.0)]})  # 高音 E 空弦
        events, _ = ee.extract_events_from_row(row)
        assert len(events) == 1
        assert events[0]["string"] == 0

    def test_all_six_strings_present(self):
        """6 根弦各一个空弦音，全部应正确映射。"""
        notes = {s: [(float(s), 0.5, float(ee.OPEN_PITCH[s]))] for s in range(6)}
        row = make_row(notes)
        events, _ = ee.extract_events_from_row(row)
        assert sorted(e["string"] for e in events) == [0, 1, 2, 3, 4, 5]


# ---------------------------------------------------------------
# 3. fret 推导
# ---------------------------------------------------------------

class TestFretComputation:
    def test_open_string_fret_zero(self):
        row = make_row({4: [(0.0, 0.5, 45.0)]})  # A 弦空弦
        events, _ = ee.extract_events_from_row(row)
        assert events[0]["fret"] == 0

    def test_known_fret(self):
        """pitch=51 在 A 弦(45)上是 6 品。"""
        row = make_row({4: [(0.0, 0.5, 51.0)]})
        events, _ = ee.extract_events_from_row(row)
        assert events[0]["fret"] == 6

    def test_high_fret(self):
        """pitch=59 在低音 E 弦(40)上是 19 品。"""
        row = make_row({5: [(0.0, 0.5, 59.0)]})
        events, _ = ee.extract_events_from_row(row)
        assert events[0]["fret"] == 19
        assert len(ee.extract_events_from_row(row)[1]) == 0  # 19 在 0-24 内，非异常


# ---------------------------------------------------------------
# 4. pitch 取整
# ---------------------------------------------------------------

class TestPitchRounding:
    def test_round_half_up(self):
        """pitch_float=51.6 应取整为 52。"""
        row = make_row({4: [(0.0, 0.5, 51.6)]})
        events, _ = ee.extract_events_from_row(row)
        assert events[0]["pitch"] == 52
        assert events[0]["fret"] == 7

    def test_round_half_down(self):
        """pitch_float=51.4 应取整为 51。"""
        row = make_row({4: [(0.0, 0.5, 51.4)]})
        events, _ = ee.extract_events_from_row(row)
        assert events[0]["pitch"] == 51
        assert events[0]["fret"] == 6

    def test_pitch_float_preserved(self):
        """原始连续音高应保留，不被取整覆盖。"""
        row = make_row({4: [(0.0, 0.5, 51.37)]})
        events, _ = ee.extract_events_from_row(row)
        assert events[0]["pitch_float"] == 51.37


# ---------------------------------------------------------------
# 5. chord_group 聚类
# ---------------------------------------------------------------

class TestChordGrouping:
    def test_simultaneous_notes_same_group(self):
        """onset 完全相同的两个音应同组。"""
        row = make_row({
            4: [(1.0, 0.5, 51.0)],
            2: [(1.0, 0.5, 58.0)],
        })
        events, _ = ee.extract_events_from_row(row)
        groups = {e["string"]: e["chord_group"] for e in events}
        assert groups[4] == groups[2]

    def test_exactly_30ms_threshold_same_group(self):
        """onset 差恰好等于 30ms 应同组（只有 > 30ms 才开新组）。"""
        row = make_row({
            4: [(1.000, 0.5, 51.0)],
            2: [(1.030, 0.5, 58.0)],
        })
        events, _ = ee.extract_events_from_row(row)
        groups = sorted(e["chord_group"] for e in events)
        assert groups[0] == groups[1]

    def test_over_30ms_new_group(self):
        """onset 差 31ms 应开新组。"""
        row = make_row({
            4: [(1.000, 0.5, 51.0)],
            2: [(1.031, 0.5, 58.0)],
        })
        events, _ = ee.extract_events_from_row(row)
        groups = sorted(e["chord_group"] for e in events)
        assert groups[0] != groups[1]

    def test_no_chain_effect(self):
        """防链式效应: onset=[0, .02, .04, .06]。

        若按"与前一个音比"，4 个音会全进同组（相邻差都是 20ms）。
        正确逻辑按"与组首音比": 第 3 个音(0.04)与首音(0)差 40ms > 30ms，
        应开新组。期望分组 [0,0,1,1]。
        """
        row = make_row({
            4: [(0.00, 0.3, 51.0)],
            3: [(0.02, 0.3, 52.0)],
            2: [(0.04, 0.3, 58.0)],
            1: [(0.06, 0.3, 65.0)],
        })
        events, _ = ee.extract_events_from_row(row)
        by_onset = {round(e["onset"], 2): e["chord_group"] for e in events}
        assert by_onset[0.00] == by_onset[0.02]       # 前两个同组
        assert by_onset[0.04] == by_onset[0.06]       # 后两个同组
        assert by_onset[0.00] != by_onset[0.04]       # 两组不同

    def test_chord_size_consistency(self):
        row = make_row({
            4: [(1.0, 0.5, 51.0)],
            2: [(1.01, 0.5, 58.0)],
            1: [(1.02, 0.5, 65.0)],
        })
        events, _ = ee.extract_events_from_row(row)
        assert all(e["chord_size"] == 3 for e in events)

    def test_single_note_group_size_one(self):
        row = make_row({4: [(1.0, 0.5, 51.0)]})
        events, _ = ee.extract_events_from_row(row)
        assert events[0]["chord_size"] == 1


# ---------------------------------------------------------------
# 6. 异常检测
# ---------------------------------------------------------------

class TestAnomalyDetection:
    def test_fret_above_24_flagged(self):
        """pitch 在该弦上需要 25 品，应被标记异常，且事件仍保留。"""
        # 低音 E(40) + 25 = 65
        row = make_row({5: [(0.0, 0.5, 65.0)]})
        events, anomalies = ee.extract_events_from_row(row)
        assert len(events) == 1          # 事件不静默删除
        assert len(anomalies) == 1
        assert anomalies[0]["anomaly_type"] == "fret_out_of_range"
        assert events[0]["fret"] == 25

    def test_negative_fret_flagged(self):
        """pitch 低于空弦音，fret 为负，应被标记。"""
        # pitch=39 在 A 弦(45)上是 -6 品
        row = make_row({4: [(0.0, 0.5, 39.0)]})
        events, anomalies = ee.extract_events_from_row(row)
        assert len(events) == 1
        assert len(anomalies) == 1
        assert events[0]["fret"] == -6

    def test_fret_24_is_legal(self):
        """恰好 24 品是边界合法值，不应报异常。"""
        row = make_row({5: [(0.0, 0.5, 64.0)]})  # 40+24
        events, anomalies = ee.extract_events_from_row(row)
        assert events[0]["fret"] == 24
        assert len(anomalies) == 0


# ---------------------------------------------------------------
# 7. beats 解析
# ---------------------------------------------------------------

class TestBeatsParsing:
    def test_list_format(self):
        """parquet 的 beats 列是 list 格式。"""
        beats = json.dumps([
            {"time": 0.0, "position": 1, "measure": 1},
            {"time": 0.5, "position": 2, "measure": 1},
            {"time": 1.0, "position": 3, "measure": 1},
        ])
        times = ee.extract_beats(beats)
        assert times == [0.0, 0.5, 1.0]

    def test_jams_dict_format(self):
        """JAMS dict 格式也应能解析。"""
        jams_beats = json.dumps({
            "annotations": [{
                "namespace": "beat_position",
                "data": [
                    {"time": 0.0, "duration": 0.0, "value": 1, "confidence": None},
                    {"time": 0.5, "duration": 0.0, "value": 2, "confidence": None},
                ],
            }]
        })
        times = ee.extract_beats(jams_beats)
        assert times == [0.0, 0.5]

    def test_empty_beats(self):
        assert ee.extract_beats("") == []
        assert ee.extract_beats(None) == []

    def test_beat_phase_midpoint(self):
        """onset 在两拍中间，phase 应约为 0.5。"""
        beats = [0.0, 1.0, 2.0]
        phase = ee.compute_beat_phase(0.5, beats)
        assert abs(phase - 0.5) < 0.001

    def test_beat_phase_at_beat(self):
        """onset 恰好在节拍上，phase 应为 0。"""
        beats = [0.0, 1.0, 2.0]
        assert ee.compute_beat_phase(1.0, beats) == 0.0

    def test_beat_phase_clamped(self):
        """phase 应被限制在 [0,1]。"""
        beats = [0.0, 1.0]
        assert 0.0 <= ee.compute_beat_phase(0.9, beats) <= 1.0

    def test_beat_phase_integration(self):
        """端到端: 带 beats 的 row 应产生非零 beat_phase。"""
        beats = json.dumps([
            {"time": 0.0, "position": 1, "measure": 1},
            {"time": 1.0, "position": 2, "measure": 1},
        ])
        row = make_row({4: [(0.5, 0.3, 51.0)]}, beats_json=beats)
        events, _ = ee.extract_events_from_row(row)
        assert abs(events[0]["beat_phase"] - 0.5) < 0.01


# ---------------------------------------------------------------
# 8. 事件排序与元信息
# ---------------------------------------------------------------

class TestEventOrdering:
    def test_events_sorted_by_onset(self):
        """不同弦的音符应按 onset 全局排序，而非按弦分组。"""
        row = make_row({
            4: [(2.0, 0.3, 51.0), (0.0, 0.3, 50.0)],
            2: [(1.0, 0.3, 58.0)],
        })
        events, _ = ee.extract_events_from_row(row)
        onsets = [e["onset"] for e in events]
        assert onsets == sorted(onsets)
        assert onsets == [0.0, 1.0, 2.0]

    def test_metadata_propagated(self):
        row = make_row({4: [(0.0, 0.5, 45.0)]})
        events, _ = ee.extract_events_from_row(row)
        ev = events[0]
        assert ev["track_id"] == "test_track"
        assert ev["player_id"] == "00"
        assert ev["mode"] == "solo"
        assert ev["style"] == "Test"

    def test_empty_annotations(self):
        """没有任何 note_midi annotation 时应返回空列表而非报错。"""
        row = make_row({})
        events, anomalies = ee.extract_events_from_row(row)
        assert events == []
        assert anomalies == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
