"""S2.3: 从 GuitarSet parquet 批量提取音符事件，生成 events_all.jsonl。

每个事件格式:
{
  "track_id", "player_id", "mode", "style",
  "pitch_float", "pitch", "onset", "duration",
  "string", "fret",
  "chord_group", "chord_size", "beat_phase"
}

处理流程:
1. 读 5 个 parquet shard，每行解析 jams 字段
2. 从 6 个 note_midi annotation (data_source 0-5 = 弦编号) 提取音符
3. pitch = round(pitch_float), fret = pitch - open_pitch[string]
4. onset 相差 <=30ms 的音符归入同一 chord_group
5. 从 beats 计算 beat_phase (在当前节拍中的相对位置 0-1)
6. 异常 (fret 不在 0-24) 写入 anomalies.csv，事件仍保留但标记 fret
"""
import pyarrow.parquet as pq
import json
import os
from pathlib import Path
import csv
from collections import defaultdict

# === 路径配置 ===
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
PARQUET_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "guitarset_parquet")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
ANOMALY_PATH = os.path.join(PROJECT_ROOT, "outputs", "stage2", "anomalies.csv")

# === 标准调弦: 弦 0-5 对应空弦 MIDI ===
# string 0=高音E4(64), 1=B3(59), 2=G3(55), 3=D3(50), 4=A2(45), 5=低音E2(40)
OPEN_PITCH = [64, 59, 55, 50, 45, 40]

# chord group 的 onset 容差 (秒)
CHORD_ONSET_TOLERANCE = 0.030  # 30ms

# 合法品位范围
MIN_FRET = 0
MAX_FRET = 24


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


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(ANOMALY_PATH), exist_ok=True)

    parquet_files = sorted(
        [f for f in os.listdir(PARQUET_DIR) if f.endswith(".parquet")]
    )
    print(f"找到 {len(parquet_files)} 个 parquet shard")

    all_events = []
    all_anomalies = []
    track_stats = []

    for pf_name in parquet_files:
        pf_path = os.path.join(PARQUET_DIR, pf_name)
        pf = pq.ParquetFile(pf_path)
        n_rows = pf.metadata.num_rows
        print(f"\n处理 {pf_name} ({n_rows} 行)...")

        table = pf.read()
        for i in range(n_rows):
            row = {col: table.column(col)[i].as_py() for col in table.column_names}
            events, anomalies = extract_events_from_row(row)

            all_events.extend(events)
            all_anomalies.extend(anomalies)
            track_stats.append({
                "track_id": row["track_id"],
                "player_id": row["player_id"],
                "mode": row["mode"],
                "n_events": len(events),
                "n_chords": len(set(e["chord_group"] for e in events)) if events else 0,
                "n_anomalies": len(anomalies),
            })

            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{n_rows}")

    # 写 events_all.jsonl
    events_path = os.path.join(OUTPUT_DIR, "events_all.jsonl")
    with open(events_path, "w", encoding="utf-8") as f:
        for ev in all_events:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    print(f"\n写入 {events_path}: {len(all_events)} 个事件")

    # 写 anomalies.csv
    anomaly_fields = ["track_id", "player_id", "mode", "pitch_float", "pitch",
                       "onset", "duration", "string", "fret", "anomaly_type", "fret_range"]
    with open(ANOMALY_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=anomaly_fields)
        writer.writeheader()
        for a in all_anomalies:
            writer.writerow({k: a.get(k, "") for k in anomaly_fields})
    print(f"写入 {ANOMALY_PATH}: {len(all_anomalies)} 个异常")

    # 打印汇总统计
    n_tracks = len(track_stats)
    n_events = len(all_events)
    n_anomalies = len(all_anomalies)
    n_players = len(set(ts["player_id"] for ts in track_stats))
    n_solo = len([ts for ts in track_stats if ts["mode"] == "solo"])
    n_comp = len([ts for ts in track_stats if ts["mode"] == "comp"])

    print("\n" + "=" * 60)
    print("S2.3 批量处理完成")
    print("=" * 60)
    print(f"总曲目数: {n_tracks} (solo={n_solo}, comp={n_comp})")
    print(f"总演奏者数: {n_players}")
    print(f"总事件数: {n_events}")
    print(f"总异常数: {n_anomalies}")
    print(f"平均每段事件数: {n_events / n_tracks:.1f}")

    # 弦分布
    string_dist = defaultdict(int)
    for ev in all_events:
        string_dist[ev["string"]] += 1
    print("\n弦分布:")
    for s in range(6):
        pct = string_dist[s] / n_events * 100 if n_events > 0 else 0
        print(f"  弦 {s} (空弦 {OPEN_PITCH[s]}): {string_dist[s]} ({pct:.1f}%)")

    # 品位分布
    fret_dist = defaultdict(int)
    for ev in all_events:
        fret_dist[ev["fret"]] += 1
    print(f"\n品位范围: {min(fret_dist.keys())}-{max(fret_dist.keys())}")
    print(f"  品位 0: {fret_dist.get(0, 0)} ({fret_dist.get(0,0)/n_events*100:.1f}%)") if n_events > 0 else print("  无事件")
    print(f"  品位 1-5: {sum(fret_dist.get(i,0) for i in range(1,6))} ({sum(fret_dist.get(i,0) for i in range(1,6))/n_events*100:.1f}%)") if n_events > 0 else None
    print(f"  品位 6-12: {sum(fret_dist.get(i,0) for i in range(6,13))} ({sum(fret_dist.get(i,0) for i in range(6,13))/n_events*100:.1f}%)") if n_events > 0 else None
    print(f"  品位 13-24: {sum(fret_dist.get(i,0) for i in range(13,25))} ({sum(fret_dist.get(i,0) for i in range(13,25))/n_events*100:.1f}%)") if n_events > 0 else None

    # 和弦比例
    chord_events = sum(1 for ev in all_events if ev["chord_size"] > 1)
    print(f"\n和弦音符比例: {chord_events}/{n_events} ({chord_events/n_events*100:.1f}%)") if n_events > 0 else print("\n和弦音符比例: 无事件")


if __name__ == "__main__":
    main()
