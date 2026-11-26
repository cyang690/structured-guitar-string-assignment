"""解包一段 Funk 音频供试听，并导出对应的 Stage 2 事件对照。

选曲: 00_Funk1-97-C_solo (Funk 风格独奏单音，适合听清单音)
另解: 00_Funk1-97-C_comp (同曲 comp 伴奏版，可对比和弦)
"""
import json
import os
from pathlib import Path
import io
import pyarrow.parquet as pq
from collections import defaultdict

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
PARQUET_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "guitarset_parquet")
EVENTS_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "events_all.jsonl")
OUT_DIR = os.path.join(PROJECT_ROOT, "data", "samples")
os.makedirs(OUT_DIR, exist_ok=True)

# 目标曲目 (Jazz)
TARGET_SOLO = "04_Jazz1-200-B_solo"
TARGET_COMP = "04_Jazz1-200-B_comp"

# 扫描所有 parquet 找到目标 track
def find_track(target_id):
    for fname in sorted(os.listdir(PARQUET_DIR)):
        if not fname.endswith(".parquet"):
            continue
        path = os.path.join(PARQUET_DIR, fname)
        table = pq.read_table(path)
        for i in range(table.num_rows):
            tid = table.column("track_id")[i].as_py()
            if tid == target_id:
                row = {col: table.column(col)[i].as_py() for col in table.column_names}
                return row
    return None


def save_audio(audio_bytes, out_path):
    """audio 可能是 dict {"bytes":..., "path":...} 或原始 bytes，判断格式后存 wav。"""
    # parquet Audio 字段通常是 dict {'bytes': b'...', 'path': None}
    if isinstance(audio_bytes, dict):
        raw = audio_bytes.get("bytes", b"")
    elif isinstance(audio_bytes, (bytes, bytearray)):
        raw = bytes(audio_bytes)
    else:
        return False, f"未知格式 {type(audio_bytes)}"

    # 检查魔数
    if raw[:4] == b"fLaC":
        fmt = "flac"
    elif raw[:4] == b"RIFF":
        fmt = "wav"
    elif raw[:3] == b"ID3" or raw[:2] == b"\xff\xfb":
        fmt = "mp3"
    else:
        fmt = "bin"

    # 直接写出 (若 wav/flac, 用对应扩展名)
    with open(out_path, "wb") as f:
        f.write(raw)
    return True, f"{fmt}, {len(raw)/1024/1024:.1f} MB"


def main():
    # 读事件
    events = []
    with open(EVENTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            events.append(json.loads(line))

    for target in [TARGET_SOLO, TARGET_COMP]:
        print("=" * 60)
        row = find_track(target)
        if row is None:
            print(f"未找到 {target}")
            continue

        print(f"曲目: {target}")
        print(f"  player={row['player_id']}, style={row['style']}, mode={row['mode']}, "
              f"tempo={row['tempo']}, key={row['key']}")

        # 解包音频
        audio = row.get("audio_mic")
        out_wav = os.path.join(OUT_DIR, f"{target}.wav")
        ok, info = save_audio(audio, out_wav)
        print(f"  音频: {out_wav}  ({info})")

        # 导出该曲的事件
        track_events = sorted([e for e in events if e["track_id"] == target],
                              key=lambda x: x["onset"])
        out_json = os.path.join(OUT_DIR, f"{target}_events.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(track_events, f, ensure_ascii=False, indent=2)

        n_events = len(track_events)
        n_groups = max(e["chord_group"] for e in track_events) + 1
        n_chords = sum(1 for e in track_events if e["chord_size"] > 1)
        duration = max(e["onset"] + e["duration"] for e in track_events)

        print(f"  事件数: {n_events}, 和弦组: {n_groups}, 和弦音符: {n_chords}, "
              f"时长≈{duration:.1f}s")
        print(f"  事件文件: {out_json}")

        # 打印前 15 个事件做对照
        print(f"\n  前 15 个事件 (onset / pitch / string / fret / chord_group):")
        OPEN = [64,59,55,50,45,40]
        SN = ["E4","B3","G3","D3","A2","E2"]
        for e in track_events[:15]:
            print(f"    t={e['onset']:6.3f}s  pitch={e['pitch']:2d}({e['pitch_float']:.1f})  "
                  f"弦{e['string']}({SN[e['string']]}) 品{e['fret']:2d}  "
                  f"cg={e['chord_group']}(size{e['chord_size']})")

if __name__ == "__main__":
    main()
