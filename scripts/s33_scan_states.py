"""S3.3 全量 sanity 扫描: 对 events_all.jsonl 的所有 chord group 枚举状态,
统计状态数分布 / beam 触发情况 / 是否存在无解组。只打印, 不落盘。
"""
import json
from collections import Counter

import sys, os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.chord_dp import enumerate_states

EVENTS = os.path.join(PROJECT_ROOT, "data", "processed", "events_all.jsonl")

groups = {}
with open(EVENTS, encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        groups.setdefault((d["track_id"], d["chord_group"]), []).append(d["pitch"])

print(f"total chord groups: {len(groups)}")

counter = Counter()
max_states = 0
max_key = None
n_beam = 0
n_empty = 0
for (tid, cg), pitches in groups.items():
    states = enumerate_states(pitches)
    if not states:
        n_empty += 1
        print(f"  EMPTY GROUP: {tid} cg={cg} pitches={pitches}")
        continue
    counter[len(states)] += 1
    if len(states) > max_states:
        max_states, max_key = len(states), (tid, cg, pitches)
    if len(states) == 2000:  # 触顶即被 beam 截断
        n_beam += 1

sizes = sorted(counter)
n = sum(counter.values())
print(f"groups with 0 states: {n_empty}")
print(f"state count: min={sizes[0]}, median={sizes[len(sizes)//2]}, "
      f"p95={sizes[int(len(sizes)*0.95)]}, max={max_states}")
print(f"max group: {max_key}")
print(f"beam-triggered groups (==2000): {n_beam}")
