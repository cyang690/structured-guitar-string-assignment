"""S2.6: 人工核对 - 从原 parquet JAMS 抽样验证提取结果。

流程:
1. 扫描 5 个 parquet, 建立 track_id -> {data_source -> [raw notes]} 索引
2. 从 events_all.jsonl 随机抽 30 个单音 (chord_size=1)
3. 随机抽 20 个和弦组 (chord_size>=2)
4. 对每个事件, 在 JAMS 原文中按 (弦映射, onset) 找对应 note
5. 逐字段对比 pitch_float/onset/duration/string
6. 对和弦组, 验证组内所有音都能在 JAMS 找到, 且 onset 跨度 <=30ms
7. 输出 outputs/stage2/manual_check.md
"""
import json
import os
from pathlib import Path
import csv
import random
import pyarrow.parquet as pq
from collections import defaultdict

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
PARQUET_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "guitarset_parquet")
EVENTS_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "events_all.jsonl")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "outputs", "stage2", "manual_check.md")
OPEN_PITCH = [64, 59, 55, 50, 45, 40]

ONSET_MATCH_TOL = 0.002  # 2ms 容差（提取时有 round）
CHORD_TOLERANCE = 0.030  # 30ms
random.seed(42)


def build_jams_index():
    """扫描全部 parquet，建立 track_id -> {string -> [raw notes]}。

    返回 {track_id: {string: [{time, duration, value, data_source}, ...]}}。
    """
    index = {}
    files = sorted(f for f in os.listdir(PARQUET_DIR) if f.endswith(".parquet"))
    for fname in files:
        path = os.path.join(PARQUET_DIR, fname)
        pf = pq.ParquetFile(path)
        table = pf.read()
        n = table.num_rows
        for i in range(n):
            tid = table.column("track_id")[i].as_py()
            jams = json.loads(table.column("jams")[i].as_py())
            by_string = {}
            for ann in jams.get("annotations", []):
                if ann.get("namespace") != "note_midi":
                    continue
                ds = int(ann["annotation_metadata"]["data_source"])
                string = 5 - ds  # GuitarSet 0=低音E, 我们 5=低音E
                by_string[string] = ann.get("data", [])
            index[tid] = by_string
    return index


def find_raw_note(raw_by_string, event):
    """在 JAMS 原文中按 (string, onset 容差) 找对应 note，返回 dict 或 None。"""
    candidates = raw_by_string.get(event["string"], [])
    for raw in candidates:
        if abs(raw["time"] - event["onset"]) <= ONSET_MATCH_TOL:
            return raw
    return None


def check_single(event, raw_by_string):
    """核对单个事件，返回 (是否一致, 不一致原因, raw_note)。"""
    raw = find_raw_note(raw_by_string, event)
    if raw is None:
        return False, "JAMS 中找不到匹配 (string,onset) 的 note", None
    mismatches = []
    if abs(raw["value"] - event["pitch_float"]) > 0.01:
        mismatches.append(f"pitch_float: JAMS={raw['value']:.4f} vs 提取={event['pitch_float']}")
    if abs(raw["time"] - event["onset"]) > ONSET_MATCH_TOL:
        mismatches.append(f"onset: JAMS={raw['time']:.6f} vs 提取={event['onset']}")
    if abs(raw["duration"] - event["duration"]) > 0.01:
        mismatches.append(f"duration: JAMS={raw['duration']:.4f} vs 提取={event['duration']}")
    # fret 推导
    expected_fret = int(round(raw["value"])) - OPEN_PITCH[event["string"]]
    if expected_fret != event["fret"]:
        mismatches.append(f"fret: 推导={expected_fret} vs 提取={event['fret']}")
    if mismatches:
        return False, "; ".join(mismatches), raw
    return True, "", raw


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    print("扫描 parquet 建立 JAMS 原文索引...")
    jams_index = build_jams_index()
    print(f"  索引了 {len(jams_index)} 段")

    # 读事件
    events = []
    with open(EVENTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            events.append(json.loads(line))

    # 按 track 分组
    by_track = defaultdict(list)
    for ev in events:
        by_track[ev["track_id"]].append(ev)

    # 抽样: 30 单音
    singles = [ev for ev in events if ev["chord_size"] == 1]
    sample_singles = random.sample(singles, 30)

    # 抽样: 20 个和弦组（先选事件，再取整组）
    chord_events = [ev for ev in events if ev["chord_size"] >= 2]
    sampled_groups = set()
    sample_chord_groups = []
    random.shuffle(chord_events)
    for ev in chord_events:
        key = (ev["track_id"], ev["chord_group"])
        if key not in sampled_groups:
            sampled_groups.add(key)
            group_evs = sorted(
                [e for e in by_track[ev["track_id"]] if e["chord_group"] == ev["chord_group"]],
                key=lambda x: x["string"])
            sample_chord_groups.append((ev["track_id"], ev["chord_group"], group_evs))
            if len(sample_chord_groups) == 20:
                break

    # === 核对单音 ===
    single_results = []
    n_single_pass = 0
    for ev in sample_singles:
        ok, reason, raw = check_single(ev, jams_index[ev["track_id"]])
        single_results.append((ev, raw, ok, reason))
        if ok:
            n_single_pass += 1

    # === 核对和弦组 ===
    chord_results = []
    n_chord_pass = 0
    for tid, cg, group_evs in sample_chord_groups:
        raw_by_string = jams_index[tid]
        all_found = True
        reasons = []
        onset_span = max(e["onset"] for e in group_evs) - min(e["onset"] for e in group_evs)
        span_ok = onset_span <= CHORD_TOLERANCE
        strings = [e["string"] for e in group_evs]
        no_conflict = len(strings) == len(set(strings))

        for ev in group_evs:
            ok, reason, raw = check_single(ev, raw_by_string)
            if not ok:
                all_found = False
                reasons.append(f"string {ev['string']}: {reason}")

        group_ok = all_found and span_ok and no_conflict
        if group_ok:
            n_chord_pass += 1
        chord_results.append((tid, cg, group_evs, onset_span, all_found, span_ok, no_conflict, reasons))

    # === 写 Markdown 报告 ===
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write("# S2.6 人工核对记录\n\n")
        f.write(f"- 随机种子: 42\n")
        f.write(f"- 单音抽样: 30 个 (chord_size=1)\n")
        f.write(f"- 和弦组抽样: 20 个 (chord_size>=2)\n")
        f.write(f"- onset 匹配容差: {ONSET_MATCH_TOL*1000:.0f} ms\n")
        f.write(f"- 和弦组 onset 跨度阈值: {CHORD_TOLERANCE*1000:.0f} ms\n\n")
        f.write("## 汇总\n\n")
        f.write(f"| 类别 | 通过 | 总数 | 通过率 |\n|---|---|---|---|\n")
        f.write(f"| 单音事件 | {n_single_pass} | 30 | {n_single_pass/30*100:.0f}% |\n")
        f.write(f"| 和弦组 | {n_chord_pass} | 20 | {n_chord_pass/20*100:.0f}% |\n\n")
        overall = n_single_pass == 30 and n_chord_pass == 20
        f.write(f"**总体结论: {'全部通过 ✓' if overall else '存在不一致 ✗'}**\n\n")

        # 单音明细
        f.write("## 30 个单音事件核对\n\n")
        f.write("| # | track_id | string | JAMS ds | pitch_float | onset | duration | fret | 结果 |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for i, (ev, raw, ok, reason) in enumerate(single_results):
            ds = 5 - ev["string"] if raw is not None else "-"
            status = "✓" if ok else f"✗ {reason}"
            f.write(f"| {i+1} | {ev['track_id']} | {ev['string']} | {ds} | "
                    f"{ev['pitch_float']} | {ev['onset']:.4f} | {ev['duration']:.4f} | "
                    f"{ev['fret']} | {status} |\n")

        # 和弦组明细
        f.write("\n## 20 个和弦组核对\n\n")
        f.write("| # | track_id | cg | size | strings | onset跨度(ms) | 跨度≤30ms | 无同弦冲突 | 全部匹配 | 结果 |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for i, (tid, cg, evs, span, found, span_ok, no_conf, reasons) in enumerate(chord_results):
            strings_str = ",".join(str(e["string"]) for e in evs)
            status = "✓" if (found and span_ok and no_conf) else "✗ " + "; ".join(reasons)
            f.write(f"| {i+1} | {tid} | {cg} | {len(evs)} | {strings_str} | "
                    f"{span*1000:.1f} | {'✓' if span_ok else '✗'} | "
                    f"{'✓' if no_conf else '✗'} | {'✓' if found else '✗'} | {status} |\n")

    print(f"\n结果: 单音 {n_single_pass}/30, 和弦组 {n_chord_pass}/20")
    print(f"报告写入 {OUTPUT_PATH}")
    if overall:
        print("S2.6 全部通过 ✓")
    else:
        print("S2.6 存在不一致，需检查 ✗")


if __name__ == "__main__":
    main()
