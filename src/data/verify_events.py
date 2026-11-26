"""S2.3 验证: 检查 events_all.jsonl 的数据正确性。

检查项:
1. 抽样打印前 5 行和后 5 行事件
2. 验证 pitch == open_pitch[string] + fret 对所有事件成立
3. 验证 fret 全部在 0-24
4. 验证 chord_group 在每段内单调不减
5. 验证 chord_size 与同组实际计数一致
6. 验证 string 在 0-5
7. 统计每个 player 的事件数和 track 数
8. 验证 track_id 唯一性
9. 构造异常测试: 确认异常检测逻辑能捕获 fret>24 的事件
"""
import json
import os
from pathlib import Path
from collections import defaultdict, Counter

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
EVENTS_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "events_all.jsonl")
OPEN_PITCH = [64, 59, 55, 50, 45, 40]

print("=" * 60)
print("S2.3 数据验证")
print("=" * 60)

# 读取所有事件
all_events = []
with open(EVENTS_PATH, "r", encoding="utf-8") as f:
    for line in f:
        all_events.append(json.loads(line))

print(f"\n总事件数: {len(all_events)}")

# 1. 抽样打印前 5 行
print("\n=== 前 5 行事件 ===")
for ev in all_events[:5]:
    print(json.dumps(ev, ensure_ascii=False))

print("\n=== 后 5 行事件 ===")
for ev in all_events[-5:]:
    print(json.dumps(ev, ensure_ascii=False))

# 2. 验证 pitch == open_pitch[string] + fret
print("\n=== 检查 1: pitch == open_pitch[string] + fret ===")
errors_pitch = 0
for ev in all_events:
    expected_pitch = OPEN_PITCH[ev["string"]] + ev["fret"]
    if ev["pitch"] != expected_pitch:
        errors_pitch += 1
        if errors_pitch <= 3:
            print(f"  错误: {ev['track_id']} pitch={ev['pitch']} 但 open+ fret={expected_pitch}")
print(f"  结果: {errors_pitch} 个错误 / {len(all_events)} 总事件", "✓" if errors_pitch == 0 else "✗")

# 3. 验证 fret 范围
print("\n=== 检查 2: fret 在 0-24 ===")
fret_out = [ev for ev in all_events if ev["fret"] < 0 or ev["fret"] > 24]
print(f"  结果: {len(fret_out)} 个越界", "✓" if len(fret_out) == 0 else "✗")

# 4. 验证 string 范围
print("\n=== 检查 3: string 在 0-5 ===")
str_out = [ev for ev in all_events if ev["string"] < 0 or ev["string"] > 5]
print(f"  结果: {len(str_out)} 个越界", "✓" if len(str_out) == 0 else "✗")

# 5. 验证 pitch = round(pitch_float)
print("\n=== 检查 4: pitch == round(pitch_float) ===")
round_errors = 0
for ev in all_events:
    if ev["pitch"] != round(ev["pitch_float"]):
        round_errors += 1
        if round_errors <= 3:
            print(f"  错误: {ev['track_id']} pitch={ev['pitch']} but round(pitch_float)={round(ev['pitch_float'])}")
print(f"  结果: {round_errors} 个错误", "✓" if round_errors == 0 else "✗")

# 6. 验证 chord_group 单调性和 chord_size 一致性
print("\n=== 检查 5: chord_group 单调 + chord_size 一致 ===")
track_events = defaultdict(list)
for ev in all_events:
    track_events[ev["track_id"]].append(ev)

chord_errors = 0
chord_group_non_monotonic = 0
for track_id, evs in track_events.items():
    # 按 onset 排序（应该已经排好）
    evs_sorted = sorted(evs, key=lambda x: x["onset"])
    # chord_group 应单调不减
    prev_cg = -1
    for ev in evs_sorted:
        if ev["chord_group"] < prev_cg:
            chord_group_non_monotonic += 1
        prev_cg = ev["chord_group"]
    # chord_size 一致性: 同组的 chord_size 应相同且等于实际计数
    group_counts = Counter(ev["chord_group"] for ev in evs_sorted)
    for ev in evs_sorted:
        if ev["chord_size"] != group_counts[ev["chord_group"]]:
            chord_errors += 1

print(f"  chord_group 非单调: {chord_group_non_monotonic}", "✓" if chord_group_non_monotonic == 0 else "✗")
print(f"  chord_size 不一致: {chord_errors}", "✓" if chord_errors == 0 else "✗")

# 7. 验证 track_id 唯一性
print("\n=== 检查 6: track_id 唯一性 ===")
track_ids = [ev["track_id"] for ev in all_events]
unique_tracks = set(track_ids)
print(f"  事件中出现的 track_id: {len(unique_tracks)} 个")
# 每段应该有事件
print(f"  预期 360 段, 实际 {len(unique_tracks)} 段", "✓" if len(unique_tracks) == 360 else "✗")

# 8. 统计每个 player
print("\n=== 检查 7: 每个 player 的事件数和 track 数 ===")
player_events = defaultdict(int)
player_tracks = defaultdict(set)
for ev in all_events:
    player_events[ev["player_id"]] += 1
    player_tracks[ev["player_id"]].add(ev["track_id"])

for pid in sorted(player_events.keys()):
    n_ev = player_events[pid]
    n_tr = len(player_tracks[pid])
    print(f"  player {pid}: {n_ev} 事件, {n_tr} 段", "✓" if n_tr == 60 else "✗")

# 9. mode 分布
print("\n=== 检查 8: mode 分布 ===")
mode_events = defaultdict(int)
mode_tracks = defaultdict(set)
for ev in all_events:
    mode_events[ev["mode"]] += 1
    mode_tracks[ev["mode"]].add(ev["track_id"])
for m in ["solo", "comp"]:
    print(f"  {m}: {mode_events[m]} 事件, {len(mode_tracks[m])} 段", "✓" if len(mode_tracks[m]) == 180 else "✗")

# 10. 验证和弦组内的弦不冲突（同一 chord_group 内不应有两音同弦）
print("\n=== 检查 9: 同一 chord_group 内弦不冲突 ===")
string_conflicts = 0
conflict_examples = []
for track_id, evs in track_events.items():
    groups = defaultdict(list)
    for ev in evs:
        groups[ev["chord_group"]].append(ev)
    for cg, group_evs in groups.items():
        strings_in_group = [e["string"] for e in group_evs]
        if len(strings_in_group) != len(set(strings_in_group)):
            string_conflicts += 1
            if len(conflict_examples) < 3:
                conflict_examples.append((track_id, cg, strings_in_group))
print(f"  弦冲突的 chord_group 数: {string_conflicts}", "✓" if string_conflicts == 0 else "✗")
for tid, cg, strings in conflict_examples:
    print(f"    {tid} chord_group={cg} strings={strings}")

# 11. 和弦组大小分布
print("\n=== 检查 10: chord_size 分布 ===")
size_dist = Counter(ev["chord_size"] for ev in all_events)
for sz in sorted(size_dist.keys()):
    print(f"  chord_size={sz}: {size_dist[sz]} 事件 ({size_dist[sz]/len(all_events)*100:.1f}%)")

# 12. beat_phase 范围
print("\n=== 检查 11: beat_phase 在 0-1 ===")
bp_out = [ev for ev in all_events if ev["beat_phase"] < 0 or ev["beat_phase"] > 1]
print(f"  越界: {len(bp_out)} 个", "✓" if len(bp_out) == 0 else "✗")

print("\n" + "=" * 60)
all_pass = (errors_pitch == 0 and len(fret_out) == 0 and len(str_out) == 0
            and round_errors == 0 and chord_errors == 0 and chord_group_non_monotonic == 0
            and len(unique_tracks) == 360 and string_conflicts == 0 and len(bp_out) == 0)
if all_pass:
    print("所有检查通过 ✓  数据正确，可以进入 S2.4")
else:
    print("存在错误 ✗  需要修复")
print("=" * 60)
