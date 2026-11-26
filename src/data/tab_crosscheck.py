"""验证解包的 WAV 可正常加载，并生成六线谱对照图 (solo 版前 12 秒)。"""
import json
import os
from pathlib import Path
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
SAMPLE_DIR = os.path.join(PROJECT_ROOT, "data", "samples")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage2")

# 1. 验证 WAV
for name in ["04_Jazz1-200-B_solo", "04_Jazz1-200-B_comp"]:
    wav = os.path.join(SAMPLE_DIR, f"{name}.wav")
    y, sr = sf.read(wav)
    print(f"{name}.wav: sr={sr}Hz, 时长={len(y)/sr:.2f}s, 声道={y.ndim}, "
          f"振幅范围=[{y.min():.3f},{y.max():.3f}]")

# 2. 生成 solo 六线谱对照图
name = "04_Jazz1-200-B_solo"
events = json.load(open(os.path.join(SAMPLE_DIR, f"{name}_events.json"), encoding="utf-8"))

fig, ax = plt.subplots(figsize=(16, 5))
STRING_Y = {0: 5, 1: 4, 2: 3, 3: 2, 4: 1, 5: 0}  # 从上到下: 高音 E 到低音 E
STRING_NAMES = ["E4 str0", "B3 str1", "G3 str2", "D3 str3", "A2 str4", "E2 str5"]

# 画 6 条弦
for s in range(6):
    ax.axhline(STRING_Y[s], color="gray", linewidth=1, alpha=0.5)

# 画音符: 在对应弦位置标注品位数字
for e in events:
    y = STRING_Y[e["string"]]
    is_chord = e["chord_size"] > 1
    color = "red" if is_chord else "black"
    ax.plot(e["onset"], y, "o", color=color, markersize=8, alpha=0.7)
    ax.text(e["onset"], y, str(e["fret"]), ha="center", va="center",
            fontsize=8, color="white", fontweight="bold",
            bbox=dict(boxstyle="circle,pad=0.15", fc=color, ec=color))

ax.set_yticks([5,4,3,2,1,0])
ax.set_yticklabels(STRING_NAMES)
ax.set_xlabel("Time (s)")
ax.set_title(f"{name}  Tab crosscheck (number=fret, red=chord note)")
ax.set_xlim(-0.5, events[-1]["onset"] + 1)
ax.set_ylim(-0.5, 5.5)
ax.grid(axis="x", alpha=0.3)

out_png = os.path.join(OUT_DIR, "jazz_sample_tab.png")
plt.tight_layout()
plt.savefig(out_png, dpi=150, bbox_inches="tight")
print(f"\n六线谱对照图: {out_png}")
