"""S3.4 抽查审计: 对 min_motion_pred.json 做正确性/有效性核查。

1. 全局性质: 预测数对齐 GT、每音合法 (fret=pitch-open[s], 0<=fret<=24)、
   组内单射、unison 同音异弦
2. 固定种子抽 5 段 track, 列出若干和弦组: DP vs GT vs lowest-fret
3. 抽一段 track 展示相邻组手位(median fret)移动序列 (minimum-motion 直观验证)
4. 确定性: 重跑一段 track 与存盘预测逐事件一致
"""
import json
import random
import sys, os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.data_io import load_tracks
from baselines.chord_dp import predict_track, DEFAULT_WEIGHTS

# 与存盘预测同权重: dp_weights.json 存在则用调定权重
_wpath = os.path.join(PROJECT_ROOT, "outputs/stage3/dp_weights.json")
if os.path.exists(_wpath):
    with open(_wpath, encoding="utf-8") as _f:
        WEIGHTS = json.load(_f)["best_weights"]
else:
    WEIGHTS = dict(DEFAULT_WEIGHTS)

OPEN = [64, 59, 55, 50, 45, 40]

with open(os.path.join(PROJECT_ROOT, "outputs/stage3/min_motion_pred.json"), encoding="utf-8") as f:
    DP = json.load(f)
with open(os.path.join(PROJECT_ROOT, "outputs/stage3/lowest_fret_pred.json"), encoding="utf-8") as f:
    LF = json.load(f)

# ---------- 1. 全局性质 ----------
n_bad_legal = n_bad_count = n_conflict = n_unison_same = 0
n_events = 0
gt_groups = {}
with open(os.path.join(PROJECT_ROOT, "data/processed/events_all.jsonl"), encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        gt_groups.setdefault(d["track_id"], []).append(d)

for tid, track in DP.items():
    preds = track["predictions"]
    gts = gt_groups[tid]
    n_events += len(preds)
    if len(preds) != len(gts):
        n_bad_count += 1
        print(f"[COUNT MISMATCH] {tid}: {len(preds)} vs {len(gts)}")
    by_cg = {}
    for p, g in zip(preds, gts):
        # 对齐校验: 预测行与 GT 行必须是同一事件
        if p["pitch"] != g["pitch"] or abs(p["onset"] - g["onset"]) > 1e-6:
            n_bad_count += 1
            print(f"[ALIGN MISMATCH] {tid} idx={p['event_idx']}")
        s, fr = p["pred_string"], p["pred_fret"]
        if not (0 <= s <= 5 and 0 <= fr <= 24) or fr != p["pitch"] - OPEN[s]:
            n_bad_legal += 1
            print(f"[ILLEGAL] {tid} idx={p['event_idx']} S{s}/F{fr} pitch={p['pitch']}")
        by_cg.setdefault(p["chord_group"], []).append(p)
    for cg, evs in by_cg.items():
        strings = [e["pred_string"] for e in evs]
        if len(strings) != len(set(strings)):
            n_conflict += 1
        # unison: 同音高必须异弦
        seen = {}
        for e in evs:
            if e["pitch"] in seen and seen[e["pitch"]] == e["pred_string"]:
                n_unison_same += 1
            seen[e["pitch"]] = e["pred_string"]

print("== 全局性质 ==")
print(f"events={n_events}, count/align mismatch={n_bad_count}, illegal={n_bad_legal}")
print(f"chord conflicts={n_conflict}, unison same-string={n_unison_same}")

# ---------- 2. 随机抽样展示 ----------
rng = random.Random(42)
sample_tids = sorted(rng.sample(sorted(DP.keys()), 5))
print("\n== 抽样 5 段 track 的和弦组对照 (DP / GT / lowest-fret) ==")
for tid in sample_tids:
    preds = DP[tid]["predictions"]
    lfs = {p["event_idx"]: p for p in LF[tid]["predictions"]}
    cgs = {}
    for p in preds:
        cgs.setdefault(p["chord_group"], []).append(p)
    cand = [cg for cg, evs in cgs.items() if len(evs) >= 2]
    if not cand:
        cand = list(cgs.keys())
    cg = rng.choice(cand)
    print(f"\n{tid} cg={cg}:")
    for p in cgs[cg]:
        l = lfs[p["event_idx"]]
        print(f"  pitch={p['pitch']:3d}  DP=S{p['pred_string']}/F{p['pred_fret']:2d}"
              f"  GT=S{p['true_string']}/F{p['true_fret']:2d}"
              f"  LF=S{l['pred_string']}/F{l['pred_fret']:2d}"
              f"  {'DP==GT' if p['pred_string']==p['true_string'] else 'DP!=GT'}")

# ---------- 3. 手位移动序列 (minimum-motion 直观验证) ----------
tid = sample_tids[0]
preds = DP[tid]["predictions"]
cgs = {}
for p in preds:
    cgs.setdefault(p["chord_group"], []).append(p)
medians = []
for cg in sorted(cgs):
    frets = [e["pred_fret"] for e in cgs[cg]]
    frets_sorted = sorted(frets)
    n = len(frets_sorted)
    med = frets_sorted[n // 2] if n % 2 else (frets_sorted[n // 2 - 1] + frets_sorted[n // 2]) / 2
    medians.append(med)
moves = [abs(b - a) for a, b in zip(medians, medians[1:])]
print(f"\n== 手位移动: {tid} ==")
print(f"相邻组中位品移动: mean={sum(moves)/len(moves):.2f}, "
      f"p50={sorted(moves)[len(moves)//2]}, max={max(moves)} (共 {len(moves)} 次转移)")

# ---------- 4. 确定性复跑 ----------
tid = sample_tids[1]
rerun = predict_track(load_tracks()[tid], WEIGHTS)
stored = DP[tid]["predictions"]
same = all(
    r["event_idx"] == s["event_idx"] and r["pred_string"] == s["pred_string"]
    and r["pred_fret"] == s["pred_fret"]
    for r, s in zip(rerun, stored)
) and len(rerun) == len(stored)
print(f"\n== 确定性: {tid} 复跑与存盘一致 = {same}")

# ---------- 5. 非官方快速准确率 (仅抽查用, 正式指标在 S3.7) ----------
acc_dp = acc_lf = n = 0
for tid in sample_tids:
    for p, l in zip(DP[tid]["predictions"], LF[tid]["predictions"]):
        acc_dp += p["pred_string"] == p["true_string"]
        acc_lf += l["pred_string"] == l["true_string"]
        n += 1
print(f"\n== 抽样段非官方 string accuracy (正式在 S3.7) ==")
print(f"DP: {acc_dp/n*100:.1f}%   lowest-fret: {acc_lf/n*100:.1f}%   (n={n})")
