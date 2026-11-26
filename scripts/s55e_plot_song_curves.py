"""Plot Stage 5.5-E validation learning curves from frozen JSON logs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CURVES = ROOT / "outputs/stage5_5/song_curves"

fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=160)
colors = {"mlp": "#C44E52", "transformer": "#6F4C9B"}
for ax, model in zip(axes, ("mlp", "transformer")):
    series = []
    for path in sorted(CURVES.glob(f"{model}_fold*_seed*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))["epochs"]
        epoch = np.asarray([row["epoch"] for row in data])
        f1 = np.asarray([row["val_macro_f1"] for row in data])
        series.append((epoch, f1))
        ax.plot(epoch, f1, color=colors[model], alpha=0.13, linewidth=0.8)
    longest = max(int(x[0][-1]) for x in series)
    grid = np.arange(1, longest + 1)
    matrix = np.full((len(series), longest), np.nan)
    for i, (epoch, f1) in enumerate(series):
        matrix[i, epoch - 1] = f1
    count = np.sum(~np.isnan(matrix), axis=0)
    mean = np.divide(np.nansum(matrix, axis=0), count,
                     out=np.full(longest, np.nan), where=count > 0)
    valid = count >= 3
    ax.plot(grid[valid], mean[valid], color=colors[model], linewidth=2.2,
            label=f"Mean ({len(series)} runs; ≥3 active)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation legacy macro-F1")
    ax.set_ylim(0.4, 0.84)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    ax.text(0.02, 0.96, "MLP" if model == "mlp" else "Transformer",
            transform=ax.transAxes, va="top", fontweight="bold")
fig.tight_layout()
out = ROOT / "outputs/stage5_5/song_learning_curves.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
plt.close(fig)
print(out)
