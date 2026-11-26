"""Extract string-labeled note events from a GuitarSet annotation."""

import json
from collections import defaultdict

OPEN_PITCH = [64, 59, 55, 50, 45, 40]
CHORD_ONSET_TOLERANCE = 0.030
MIN_FRET, MAX_FRET = 0, 24

def extract_beats(beats_str):
    """从 parquet 的 beats 列解析节拍时间点列表。

    beats 列可能是两种格式:
    1. list of dict: [{"time": 0.0, "position": 1, "measure": 1}, ...]
    2. JAMS dict: {"annotations": [{"namespace": "beat_position", "data": [...]}]}

    返回按时间排序的节拍时间列表 [t0, t1, t2, ...]。
    """
    if not beats_str:
        return []
    try:
        beats = json.loads(beats_str) if isinstance(beats_str, str) else beats_str
    except (json.JSONDecodeError, TypeError):
        return []

    beat_times = []
    if isinstance(beats, list):
        # 格式 1: 直接是 list of {"time", "position", "measure"}
        for d in beats:
            if isinstance(d, dict) and "time" in d:
                beat_times.append(d["time"])
    elif isinstance(beats, dict):
        # 格式 2: JAMS dict
        annots = beats.get("annotations", [])
        for ann in annots:
            if ann.get("namespace") in ("beat_position", "beat"):
                for d in ann.get("data", []):
                    if isinstance(d, dict) and "time" in d:
                        beat_times.append(d["time"])
    beat_times.sort()
    return beat_times

def compute_beat_phase(onset, beat_times):
    """计算 onset 在当前节拍中的相对位置 (0-1)。

    beat_phase = (onset - prev_beat) / (next_beat - prev_beat)
    若无节拍信息返回 0.0。
    """
    if not beat_times or len(beat_times) < 2:
        return 0.0
    # 找 onset 前后的节拍
    prev_b = None
    next_b = None
    for i, bt in enumerate(beat_times):
        if bt <= onset:
            prev_b = bt
            next_b = beat_times[i + 1] if i + 1 < len(beat_times) else None
        elif bt > onset:
            if next_b is None or bt < next_b:
                next_b = bt
            break
    if prev_b is None:
        return 0.0  # 在第一个节拍之前
    if next_b is None:
        # 在最后一个节拍之后，用最后两个节拍的间距估算
        if len(beat_times) >= 2:
            interval = beat_times[-1] - beat_times[-2]
        else:
            return 0.0
    else:
        interval = next_b - prev_b
    if interval <= 0:
        return 0.0
    phase = (onset - prev_b) / interval
    return max(0.0, min(1.0, phase))

def extract_events_from_row(row):
    """从 parquet 的一行提取所有音符事件。

    返回 (events_list, anomalies_list)。
    events_list: 按时间排序的事件 dict 列表 (不含 chord_group/chord_size，后续填充)。
    anomalies_list: 异常事件 dict 列表。
    """
    track_id = row["track_id"]
    player_id = row["player_id"]
    mode = row["mode"]
    style = row["style"]
    jams_str = row["jams"]
    beats_str = row.get("beats", "")

    if not jams_str:
        return [], []

    jams = json.loads(jams_str)
    annots = jams.get("annotations", [])
    beat_times = extract_beats(beats_str)

    # 收集所有音符 (跨 6 根弦)，每条带 string 编号
    raw_notes = []
    anomalies = []
    for ann in annots:
        ns = ann.get("namespace", "")
        if ns != "note_midi":
            continue
        am = ann.get("annotation_metadata", {})
        data_source = am.get("data_source")
        # data_source 是字符串 "0"-"5"，转成 int
        # GuitarSet 编号: 0=低音E, 5=高音E (与我们的约定相反)
        # 我们的约定: string 0=高音E(64), 5=低音E(40)
        # 因此 string = 5 - data_source
        try:
            ds = int(data_source)
        except (TypeError, ValueError):
            continue
        if not (0 <= ds <= 5):
            continue
        string = 5 - ds
        for d in ann.get("data", []):
            if not isinstance(d, dict):
                continue
            pitch_float = d.get("value")
            onset = d.get("time")
            duration = d.get("duration")
            if pitch_float is None or onset is None or duration is None:
                continue
            pitch = int(round(pitch_float))
            fret = pitch - OPEN_PITCH[string]
            beat_phase = compute_beat_phase(onset, beat_times)

            event = {
                "track_id": track_id,
                "player_id": player_id,
                "mode": mode,
                "style": style,
                "pitch_float": round(pitch_float, 4),
                "pitch": pitch,
                "onset": round(onset, 6),
                "duration": round(duration, 6),
                "string": string,
                "fret": fret,
                "beat_phase": round(beat_phase, 4),
            }

            # 异常检测
            if fret < MIN_FRET or fret > MAX_FRET:
                anomaly = dict(event)
                anomaly["anomaly_type"] = "fret_out_of_range"
                anomaly["fret_range"] = f"[{MIN_FRET},{MAX_FRET}]"
                anomalies.append(anomaly)

            raw_notes.append(event)

    # 按 onset 排序
    raw_notes.sort(key=lambda x: x["onset"])

    # 聚类 chord_group: 与组内首音 onset 差 <=30ms 归同组
    # (不是与前一个音比, 否则链式效应会把 50ms 跨度的音串进同组)
    chord_group = 0
    # 1e-9 秒 epsilon: 消除浮点误差 (如 1.030-1.000 = 0.030000000000000027)
    # 30ms 是音乐学阈值，1 纳秒噪声不应改变分组
    EPS = 1e-9
    if raw_notes:
        raw_notes[0]["chord_group"] = 0
        group_onset = raw_notes[0]["onset"]  # 当前组首音 onset
        for i in range(1, len(raw_notes)):
            if raw_notes[i]["onset"] - group_onset > CHORD_ONSET_TOLERANCE + EPS:
                chord_group += 1
                group_onset = raw_notes[i]["onset"]
            raw_notes[i]["chord_group"] = chord_group

    # 计算 chord_size
    group_sizes = defaultdict(int)
    for ev in raw_notes:
        group_sizes[ev["chord_group"]] += 1
    for ev in raw_notes:
        ev["chord_size"] = group_sizes[ev["chord_group"]]

    return raw_notes, anomalies
