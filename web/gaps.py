"""Post-process frozen GAPS frame predictions and build decoder features."""

from collections import defaultdict

CHORD_ONSET_TOLERANCE = 0.030
EPS = 1e-9

def validate_events(events):
    """Empty is a valid full-run prediction, but cannot pass the smoke gate."""
    import math
    keys = []
    errors = []
    for i, e in enumerate(events):
        values = [e['pitch'], e['onset_sec'], e['offset_sec'], e['confidence']]
        if not all(math.isfinite(v) for v in values):
            errors.append([i, 'nonfinite'])
        if not (isinstance(e['pitch'], int) and 0 <= e['pitch'] <= 127):
            errors.append([i, 'invalid_pitch'])
        if not (0 <= e['onset_sec'] < e['offset_sec']):
            errors.append([i, 'invalid_time'])
        if not 0 <= e['confidence'] <= 1:
            errors.append([i, 'invalid_confidence'])
        keys.append((e['onset_sec'], e['pitch'], e['offset_sec']))
    return {'pass': not errors and len(keys) == len(set(keys)) and keys == sorted(keys),
            'empty': not events, 'errors': errors,
            'duplicates': len(keys) - len(set(keys)), 'sorted': keys == sorted(keys)}

def trim_and_reprocess(trans, result, audio_samples: int, sample_rate: int):
    """Remove padded frame predictions before event post-processing.

    The upstream library mistakenly slices frame arrays with a sample count. We
    retain its single forward pass, trim all frame arrays at the correct unit,
    then deterministically repeat only the event post-processing.
    """
    from piano_transcription_inference.utilities import RegressionPostProcessor

    import numpy as np

    valid_frames = max(1, int(audio_samples * trans.frames_per_second // sample_rate) + 1)
    trimmed = {}
    for key, value in result["output_dict"].items():
        if getattr(value, "ndim", 0) < 1:
            continue
        real = value[:valid_frames].copy()
        # The detector only emits an event after an active note closes. One zero
        # sentinel frame closes notes sustained through the final real frame.
        trimmed[key] = np.concatenate([real, np.zeros_like(real[:1])], axis=0)
    processor = RegressionPostProcessor(
        trans.frames_per_second, classes_num=trans.classes_num,
        onset_threshold=trans.onset_threshold, offset_threshold=trans.offset_threshod,
        frame_threshold=trans.frame_threshold,
        pedal_offset_threshold=trans.pedal_offset_threshold)
    note_events, pedal_events = processor.output_dict_to_midi_events(trimmed)
    return {"output_dict": trimmed, "est_note_events": note_events,
            "est_pedal_events": pedal_events, "valid_frames": valid_frames}

def convert_gaps_to_downstream(gaps_events: list[dict]) -> list[dict]:
    """将 GAPS 事件转为下游模型可消费的事件格式.

    GAPS 事件字段: pitch, onset_sec, offset_sec, event_id, raw_index, confidence
    下游需要: pitch, onset, duration, beat_phase, chord_group, chord_size,
              string (占位, 模型不用, 仅输出 schema 用), fret (占位)

    chord_group 用 30 ms 从头分组 (与  一致): 与组首音 onset 差
    > 30ms + EPS 开新组. chord_size = 组内事件数.
    beat_phase = 0.0 (GAPS 无节拍信息, 已知局限).
    duration = offset_sec - onset_sec (防御性处理 <=0 的情况).
    string = -1, fret = -1 (占位, 模型特征不使用).
    """
    events = []
    for ev in gaps_events:
        onset = float(ev["onset_sec"])
        offset = float(ev.get("offset_sec", onset))
        duration = max(offset - onset, 1e-3)
        events.append({
            "pitch": int(ev["pitch"]),
            "onset": onset,
            "duration": duration,
            "beat_phase": 0.0,
            "string": -1,        # 占位: GAPS 无真值弦
            "fret": -1,          # 占位
            "event_id": ev.get("event_id", ""),
        })

    # 按 onset 排序后分 chord_group (30 ms 从首音)
    events.sort(key=lambda e: e["onset"])
    if events:
        events[0]["chord_group"] = 0
        group_onset = events[0]["onset"]
        for i in range(1, len(events)):
            if events[i]["onset"] - group_onset > CHORD_ONSET_TOLERANCE + EPS:
                events[i]["chord_group"] = events[i - 1]["chord_group"] + 1
                group_onset = events[i]["onset"]
            else:
                events[i]["chord_group"] = events[i - 1]["chord_group"]
        group_sizes: dict[int, int] = defaultdict(int)
        for e in events:
            group_sizes[e["chord_group"]] += 1
        for e in events:
            e["chord_size"] = group_sizes[e["chord_group"]]
    return events
