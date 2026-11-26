"""Stage 3 收尾审计: S3.1-S3.6 全部交付物的准确性与相互一致性。

检查项:
  A. 交付物清单与大小
  B. 全部单元测试 (外部另行运行, 此处不重复)
  C. lowest_fret_pred.json: 全量重跑逐事件比对 (可复现性)
  D. min_motion_pred.json: 用 dp_weights.json 权重全量重跑逐事件比对
  E. dp_prior.npz: 形状/tau/log_p 重算/legal mask/概率和/非法弦
  F. 三份产物与 events_all.jsonl 逐事件对齐 (pitch/onset/chord_group)
  G. 可演奏性复核: 两规则的 conflict/invalid (与历史记录数值对照)
  H. val 指标复算: DP val string acc 应等于 dp_weights.json 记录值;
     lowest-fret val string acc 一并报告 (仅 val, 不触 test)
"""
import json
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import numpy as np

from baselines.data_io import load_tracks, load_player_split, OUTPUT_STAGE3
from baselines.legal_strings import legal_strings
from baselines.lowest_fret import predict_track as lf_predict
from baselines.chord_dp import predict_track as dp_predict

OPEN = [64, 59, 55, 50, 45, 40]
failures = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


# ---------- A. 交付物清单 ----------
print("== A. 交付物清单 ==")
expected = [
    "lowest_fret_pred.json", "min_motion_pred.json",
    "dp_weights.json", "dp_prior.npz",
]
for f in expected:
    p = os.path.join(OUTPUT_STAGE3, f)
    check(f, os.path.exists(p),
          f"{os.path.getsize(p)/1e6:.2f} MB" if os.path.exists(p) else "缺失")

with open(os.path.join(OUTPUT_STAGE3, "dp_weights.json"), encoding="utf-8") as f:
    DW = json.load(f)
W = DW["best_weights"]

# ---------- 加载数据 ----------
tracks = load_tracks()
with open(os.path.join(OUTPUT_STAGE3, "lowest_fret_pred.json"), encoding="utf-8") as f:
    LF = json.load(f)
with open(os.path.join(OUTPUT_STAGE3, "min_motion_pred.json"), encoding="utf-8") as f:
    DP = json.load(f)
npz = np.load(os.path.join(OUTPUT_STAGE3, "dp_prior.npz"))

# ---------- C. lowest-fret 可复现性 ----------
print("== C. lowest_fret_pred.json 复现性 ==")
t0 = time.time()
mism = 0
for tid, events in tracks.items():
    fresh = lf_predict(events)
    stored = LF[tid]["predictions"]
    for a, b in zip(fresh, stored):
        if (a["pred_string"], a["pred_fret"], a["event_idx"]) != \
           (b["pred_string"], b["pred_fret"], b["event_idx"]):
            mism += 1
check("全量重跑逐事件一致", mism == 0, f"{len(tracks)} tracks, {time.time()-t0:.1f}s")

# ---------- D. min-motion 可复现性 (用调定权重) ----------
print("== D. min_motion_pred.json 复现性 (调定权重) ==")
t0 = time.time()
mism = 0
for tid, events in tracks.items():
    fresh = dp_predict(events, W)
    stored = DP[tid]["predictions"]
    for a, b in zip(fresh, stored):
        if (a["pred_string"], a["pred_fret"], a["event_idx"]) != \
           (b["pred_string"], b["pred_fret"], b["event_idx"]):
            mism += 1
check("全量重跑逐事件一致", mism == 0, f"{time.time()-t0:.1f}s")

# ---------- E. dp_prior.npz 完整性 ----------
print("== E. dp_prior.npz ==")
check("形状 (62476, 6)", npz["costs"].shape == (62476, 6)
      and npz["log_p_dp"].shape == (62476, 6)
      and npz["legal_mask"].shape == (62476, 6))
check("tau = 1.0", float(npz["tau"]) == 1.0)
tau = float(npz["tau"])
# log_p 重算一致性
costs, lp = npz["costs"], npz["log_p_dp"]
recomputed = np.full_like(lp, -np.inf)
finite = np.isfinite(costs)
for i in range(costs.shape[0]):
    m = finite[i]
    row = -costs[i, m] / tau
    lse = np.log(np.exp(row - row.max()).sum()) + row.max()
    recomputed[i, m] = row - lse
check("log_p_dp = log_softmax(-C/tau) 重算一致", np.allclose(lp[finite], recomputed[finite]))
check("legal_mask == isfinite(costs)", (npz["legal_mask"] == finite).all())
ps = np.exp(lp[finite.any(axis=1)]).sum(axis=1)
check("合法弦概率和 = 1", np.allclose(ps, 1.0), f"min={ps.min():.12f}")
check("非法弦 = -inf", (lp[~finite] == -np.inf).all())
check("weights_json 与 dp_weights.json 一致",
      json.loads(str(npz["weights_json"])) == W)

# ---------- F. 与 events_all.jsonl 对齐 ----------
print("== F. 与 events_all.jsonl 对齐 ==")
gt = {}
with open(os.path.join(PROJECT_ROOT, "data/processed/events_all.jsonl"), encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        gt.setdefault(d["track_id"], []).append(d)
n_gt = sum(len(v) for v in gt.values())
ok_align = n_gt == 62476 == len(npz["track_ids"]) == len(npz["event_idx"])
for tid, gts in gt.items():
    dp_p, lf_p = DP[tid]["predictions"], LF[tid]["predictions"]
    if not (len(dp_p) == len(lf_p) == len(gts)):
        ok_align = False
        break
    for i, g in enumerate(gts):
        if (dp_p[i]["pitch"] != g["pitch"] or lf_p[i]["pitch"] != g["pitch"]
                or abs(dp_p[i]["onset"] - g["onset"]) > 1e-6
                or abs(lf_p[i]["onset"] - g["onset"]) > 1e-6
                or dp_p[i]["chord_group"] != g["chord_group"]):
            ok_align = False
            break
    if not ok_align:
        break
# npz 行与 GT 事件对齐
row = 0
for tid in sorted(gt):
    for i, g in enumerate(gt[tid]):
        if (npz["track_ids"][row] != tid or npz["event_idx"][row] != i
                or not np.isfinite(npz["costs"][row, g["string"]])):
            ok_align = False
            break  # GT 弦必合法 (stage2 验证) -> cost 应有限
        row += 1
    if not ok_align:
        break
check("62476 事件三产物逐行对齐 + GT 弦 cost 有限", ok_align)

# ---------- G. 可演奏性复核 ----------
print("== G. 可演奏性复核 ==")
def playability(PRED):
    n_ev = n_inv = n_cg = n_cf = 0
    for tid in PRED:
        preds = PRED[tid]["predictions"]
        n_ev += len(preds)
        groups = {}
        for p in preds:
            n_inv += (not p["legal"]) or \
                     (p["pred_fret"] != p["pitch"] - OPEN[p["pred_string"]])
            groups.setdefault(p["chord_group"], []).append(p["pred_string"])
        for cg, ss in groups.items():
            if len(ss) > 1:
                n_cg += 1
                n_cf += len(ss) != len(set(ss))
    return n_ev, n_inv, n_cg, n_cf

ev_lf, inv_lf, cg_lf, cf_lf = playability(LF)
ev_dp, inv_dp, cg_dp, cf_dp = playability(DP)
check("lowest-fret: invalid=0", inv_lf == 0, f"events={ev_lf}")
check("lowest-fret: conflict ≈ 28.4% (历史值)",
      abs(cf_lf / cg_lf - 0.284) < 0.01, f"{cf_lf}/{cg_lf} = {cf_lf/cg_lf:.3f}")
check("min-motion: invalid=0", inv_dp == 0, f"events={ev_dp}")
check("min-motion: conflict=0", cf_dp == 0, f"groups={cg_dp}")

# ---------- H. val 指标复算 ----------
print("== H. val 指标复算 (fold 0, 仅 val) ==")
split = load_player_split(0)
val = set(split["val"])
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src", "evaluation"))
from evaluation.metrics import confusion_strings, string_accuracy, macro_f1

def val_metrics(PRED):
    C = np.zeros((6, 6), dtype=np.int64)
    for tid in val:
        for p in PRED[tid]["predictions"]:
            C[p["true_string"], p["pred_string"]] += 1
    return string_accuracy(C), macro_f1(C)

acc_lf, f1_lf = val_metrics(LF)
acc_dp, f1_dp = val_metrics(DP)
print(f"  lowest-fret val: acc={acc_lf:.4f}, macro-F1={f1_lf:.4f}")
print(f"  min-motion val:  acc={acc_dp:.4f}, macro-F1={f1_dp:.4f}")
check("DP val acc == 搜索记录值", abs(acc_dp - DW["best_val_string_acc"]) < 1e-9,
      f"记录 {DW['best_val_string_acc']:.4f}")
check("DP val acc > lowest-fret", acc_dp > acc_lf)

print()
if failures:
    print(f"审计结论: {len(failures)} 项失败 -> {failures}")
    sys.exit(1)
print("审计结论: 全部通过")
