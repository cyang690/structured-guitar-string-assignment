"""S3.2/S3.7 例子可视化: GT vs lowest-fret vs DP(min-motion) 的 (string, fret) 琴弦-时间图。

用法: python scripts/visualize_example.py [track_id] [t_start] [t_end]
默认: 00_Rock3-117-Bb_solo  20.0  23.0
输出: outputs/stage3/example_<track>_<window>.png

若存在 external/guitarset/audio_mono-mic/<track>.wav, 顶部额外绘制波形图。
"""
import json
import sys
import wave
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJ = Path(__file__).resolve().parents[1]

track_id = sys.argv[1] if len(sys.argv) > 1 else "00_Rock3-117-Bb_solo"
t0 = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
t1 = float(sys.argv[3]) if len(sys.argv) > 3 else 23.0

# ---- 载入 GT ----
gt = []
with open(PROJ / "data" / "processed" / "events_all.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if d["track_id"] == track_id:
            gt.append(d)

# ---- 载入两种预测 (与 GT 逐事件对齐) ----
with open(PROJ / "outputs" / "stage3" / "lowest_fret_pred.json", encoding="utf-8") as f:
    lf = json.load(f)[track_id]["predictions"]
with open(PROJ / "outputs" / "stage3" / "min_motion_pred.json", encoding="utf-8") as f:
    dp = json.load(f)[track_id]["predictions"]

gt_win = [e for e in gt if t0 <= e["onset"] <= t1]
lf_win = [e for e in lf if t0 <= e["onset"] <= t1]
dp_win = [e for e in dp if t0 <= e["onset"] <= t1]
assert len(gt_win) == len(lf_win) == len(dp_win), "窗口内事件数不一致, 对齐被破坏"


def str_acc(pred_win):
    hit = sum(1 for g, p in zip(gt_win, pred_win) if g["string"] == p["pred_string"])
    return hit / max(len(gt_win), 1)


acc_lf, acc_dp = str_acc(lf_win), str_acc(dp_win)
full_lf = sum(1 for g, p in zip(gt, lf) if g["string"] == p["pred_string"]) / len(gt)
full_dp = sum(1 for g, p in zip(gt, dp) if g["string"] == p["pred_string"]) / len(dp)

# ---- 冲突和弦组 (lowest-fret 违反同弦不重复) ----
by_cg = {}
for p in lf:
    if p["chord_size"] >= 2 and t0 <= p["onset"] <= t1:
        by_cg.setdefault(p["chord_group"], []).append(p)
conflict_cgs = {cg for cg, evs in by_cg.items()
                if len({e["pred_string"] for e in evs}) != len(evs)}


def scatter(ax, events, title, string_key="string", fret_key="fret",
            edge="black", face="white"):
    events = sorted(events, key=lambda e: e["onset"])
    xs = [e["onset"] for e in events]
    ys = [e[string_key] for e in events]
    fs = [e[fret_key] for e in events]
    # 同一弦上时间相近(<0.12s)的音上下交替错开+细线连回所属弦, 避免圆圈重叠
    last_t: dict = {}
    last_dir: dict = {}
    off = []
    for x, y in zip(xs, ys):
        if y in last_t and x - last_t[y] < 0.12:
            d = -last_dir.get(y, 0) if last_dir.get(y) else 1  # 交替: 上/下
            off.append(0.38 * d)
            last_dir[y] = d
        else:
            off.append(0.0)
            last_dir[y] = 0
        last_t[y] = x
    for x, y, o in zip(xs, ys, off):
        if o:
            ax.plot([x, x], [y, y - o], color="gray", linewidth=0.7, zorder=2)
    ax.scatter(xs, [y - o for y, o in zip(ys, off)], s=280, facecolors=face,
               edgecolors=edge, linewidths=1.0, zorder=3)
    for x, y, f, o in zip(xs, ys, fs, off):
        ax.text(x, y - o, str(f), ha="center", va="center", fontsize=8,
                fontweight="bold", zorder=4)
    ax.set_ylim(5.6, -0.6)  # 弦0(高音E)在顶, 弦5(低音E)在底, 与真实持琴方向一致
    ax.set_yticks(range(6))
    ax.set_yticklabels(["0 (E4)", "1 (B3)", "2 (G3)", "3 (D3)", "4 (A2)", "5 (E2)"])
    ax.set_xlim(t0, t1)
    ax.set_ylabel("string")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3, zorder=0)


# ---- 波形 (可选) ----
wav_path = PROJ / "external" / "guitarset" / "audio_mono-mic" / f"{track_id}.wav"
waveform = None
if wav_path.exists():
    with wave.open(str(wav_path), "rb") as w:
        assert w.getnchannels() == 1
        rate = w.getframerate()
        n = w.getnframes()
        sig = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    step = max(1, n // 400000)
    waveform = (np.arange(0, n, step) / rate, sig[::step])

n_rows = 4 if waveform is not None else 3
fig, axes = plt.subplots(n_rows, 1, figsize=(11, 2.4 * n_rows), sharex=True,
                         gridspec_kw={"height_ratios": ([1] + [1.6] * 3) if waveform else [1.6] * 3})
if n_rows == 3:
    axes = list(axes)
else:
    axes = list(axes)

row = 0
if waveform is not None:
    axw = axes[0]
    wx, wy = waveform
    axw.plot(wx, wy, color="0.55", linewidth=0.3, zorder=2)
    axw.set_xlim(t0, t1)
    axw.set_ylim(-1.05, 1.05)
    axw.set_ylabel("amp")
    axw.set_title(f"{track_id}  audio waveform (audio_mono-mic)", fontsize=10)
    axw.grid(alpha=0.3, zorder=0)
    row = 1

# 冲突红带画在 lowest-fret 面板
for cg in conflict_cgs:
    cg_onset = next(p["onset"] for p in lf if p["chord_group"] == cg and p["chord_size"] >= 2)
    axes[row + 1].axvspan(cg_onset - 0.04, cg_onset + 0.12, color="red", alpha=0.15, zorder=1)

scatter(axes[row], gt_win, f"GROUND TRUTH (JAMS)   notes={len(gt_win)}")
scatter(axes[row + 1],
        lf_win,
        f"lowest-fret PREDICTION   string acc={acc_lf:.0%}   (red band = same-string conflict)",
        string_key="pred_string", fret_key="pred_fret")
scatter(axes[row + 2],
        dp_win,
        f"min-motion DP PREDICTION   string acc={acc_dp:.0%}   (chord-aware, 0 conflict)",
        string_key="pred_string", fret_key="pred_fret", edge="tab:blue")
axes[-1].set_xlabel("time (s)")

fig.suptitle(f"window {t0:.1f}-{t1:.1f}s  |  string acc (window): lowest-fret {acc_lf:.0%} vs DP {acc_dp:.0%}"
             f"  |  (full track: {full_lf:.0%} vs {full_dp:.0%})", y=0.995)
fig.tight_layout()
out = PROJ / "outputs" / "stage3" / f"example_{track_id}_{t0:g}-{t1:g}.png"
fig.savefig(out, dpi=150)
print("saved:", out)
print(f"window notes={len(gt_win)}  conflict_groups={len(conflict_cgs)}  "
      f"acc: lowest-fret={acc_lf:.2%}, DP={acc_dp:.2%}")
