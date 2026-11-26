"""S5.11 E6: Attention 分析 —— 跨 seed 稳定可视化 + 量化指标。

STAGE5_PLAN §5 / S5.11 计划:
  - 仅 2-4 张跨 seed 稳定代表图
  - 量化: 平均注意距离、同 chord group 注意力质量、相邻事件注意力质量
  - 明确声明: 注意力非因果证据（仅描述模型学到的模式）

实现:
  - forward hooks 在 `model.transformer.layers[i].self_attn` 上注册
  - monkey-patch 强制 need_weights=True 且 average_attn_weights=False（保留 per-head）
  - 选 fold0 test (player 00) 中 3 条代表性 track (确定性选择: 中位长度/最高
    acc/最多和弦组 各 1 条), seed0/1/2 三 seed 各跑一遍
  - 跨 seed 选稳定层 × 头 (spearman 相关 > 0.8) 的 2-4 张图
  - 量化指标跨 3 seed 平均 ± std

输出:
  outputs/stage5/attention_layer_head_grid.png     (4 layer × 4 head 矩阵)
  outputs/stage5/attention_distance_dist.png       (跨 seed 注意距离分布)
  outputs/stage5/attention_chord_neighbor_mass.png (同组/相邻注意力质量)
  outputs/stage5/attention_metrics.json            (量化指标)
  outputs/stage5/attention_track_cases.json        (选定 track 元信息)

用法:
  C:\\Users\\cyang\\anaconda3\\envs\\guitar-tab\\python.exe scripts\\s511_attention_analysis.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from baselines.data_io import load_player_split, load_tracks  # noqa: E402
from evaluation.evaluate_transformer import predict_track  # noqa: E402
from evaluation.per_track import track_metrics  # noqa: E402
from features.sequence import (  # noqa: E402
    MAX_WINDOW_EVENTS,
    collate_windows,
    prepare_track_windows,
    split_windows,
)
from models.transformer import N_HEADS, N_LAYERS, TransformerClassifier  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "stage5")
S5 = os.path.join(PROJECT_ROOT, "outputs", "stage5")
FOLD = 0
SEEDS = (0, 1, 2)


# ---------------------------------------------------------------- hooks
class AttentionCapture:
    """手动逐层前向传播，显式调用 self_attn(need_weights=True) 提取注意力。

    绕过 nn.TransformerEncoder.forward (它丢弃注意力权重)，直接遍历 layers
    并手工执行 TransformerEncoderLayer 的 SA + FFN 子步，确保每层 self_attn
    被显式以 need_weights=True 调用。得到的权重 (B, n_heads, L, L) 存到
    self.store[layer_idx]。
    """

    def __init__(self, model: TransformerClassifier) -> None:
        self.model = model
        self.store: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def forward_custom(self, pitch, cont, gap, mask) -> torch.Tensor:
        """复制 TransformerClassifier.forward 但用我们的逐层实现以提取注意力。"""
        from features.event_features import EventFeatureEncoder
        from models.mlp import compute_legal_mask
        from models.transformer import (
            GAP_DIM, ILLEGAL_LOGIT, compute_legal_mask_2d,
        )
        B, L = pitch.shape
        flat_pitch = pitch.reshape(B * L)
        flat_cont = cont.reshape(B * L, -1)
        feats = self.model.encoder(flat_pitch, flat_cont)
        feats = feats.reshape(B, L, -1)
        gap_expanded = gap.unsqueeze(-1)
        x = torch.cat([feats, gap_expanded], dim=-1)
        x = self.model.input_proj(x)
        x = self.model.pos_enc(x)
        src_kpm = ~mask if mask is not None else None

        # 逐层 TransformerEncoderLayer (与 PyTorch 默认行为一致: norm_first=False)
        self.store.clear()
        for i, layer in enumerate(self.model.transformer.layers):
            # Pre-norm path (norm_first=False 默认): 先 SA 再 norm1, 残差连接
            sa_out, attn_w = layer.self_attn(
                x, x, x,
                key_padding_mask=src_kpm,
                need_weights=True,
                average_attn_weights=False,
            )
            self.store[i] = attn_w.detach()
            x = layer.norm1(x + layer.dropout1(sa_out))
            # FFN
            ff_out = layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))
            x = layer.norm2(x + layer.dropout2(ff_out))

        logits = self.model.classifier(x)
        legal = compute_legal_mask_2d(pitch)
        logits = logits.masked_fill(~legal, ILLEGAL_LOGIT)
        return logits

    def remove(self) -> None:
        self.store.clear()


# ---------------------------------------------------------------- track 选择
def select_representative_tracks(tracks: dict, tids: list[str]) -> list[str]:
    """确定性选 3 条代表 track: 中位长度 / 最高弦 acc / 最多和弦组。

    选 fold0 seed0 模型推理一次得到 per-track acc，按三个维度各取 1 条，
    去重后若不足 3 条按长度排序补足。
    """
    lengths = {t: len(tracks[t]) for t in tids}
    n_groups = {t: len({e["chord_group"] for e in tracks[t]}) for t in tids}

    # 先用 seed0 跑一次得到 per-track acc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(FOLD, 0, device)
    accs = {}
    for t in tids:
        preds = predict_track(model, tracks[t], device)
        m = track_metrics(preds)
        accs[t] = m.get("string_accuracy") or 0.0
    del model

    # 选长度中位的 track
    sorted_by_len = sorted(tids, key=lambda t: lengths[t])
    median_len = sorted_by_len[len(sorted_by_len) // 2]
    # 选 acc 最高的
    top_acc = max(tids, key=lambda t: accs[t])
    # 选和弦组数最多的
    top_groups = max(tids, key=lambda t: n_groups[t])

    selected = []
    for t in (median_len, top_acc, top_groups):
        if t not in selected:
            selected.append(t)

    # 不足 3 条按长度排序补足
    if len(selected) < 3:
        for t in sorted_by_len:
            if t not in selected:
                selected.append(t)
            if len(selected) == 3:
                break

    return selected[:3], {
        "median_length": median_len,
        "top_acc": top_acc,
        "top_groups": top_groups,
        "selected_lengths": {t: lengths[t] for t in selected},
        "selected_accs_seed0": {t: accs[t] for t in selected},
        "selected_groups": {t: n_groups[t] for t in selected},
    }


def load_model(fold: int, seed: int, device: str) -> tuple[TransformerClassifier, dict]:
    path = os.path.join(CKPT_DIR, f"trans_fold{fold}_seed{seed}.pt")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TransformerClassifier().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def extract_attention_for_track(
    model: TransformerClassifier,
    events: list[dict],
    device: str,
) -> dict:
    """对一条 track 用非重叠窗提取注意力（每事件只出现一次）。

    返回: {
        'per_window': [
            {'layer': L_idx, 'weights': (n_heads, L_win, L_win) np,
             'window_range': (start, end), 'chord_groups': list[int]}
        ],
        'n_events_total': len(events)
    }
    """
    capture = AttentionCapture(model)
    n = len(events)
    chord_groups = [int(e.get("chord_group", 0)) for e in events]
    windows = split_windows(n, chord_groups, MAX_WINDOW_EVENTS, stride=None)
    win_data = prepare_track_windows(events, max_events=MAX_WINDOW_EVENTS, stride=None)
    results = []
    for w_idx, (w, (start, end)) in enumerate(zip(win_data, windows)):
        batch = collate_windows([w])
        pitch = batch["pitch_index"].to(device)
        cont = batch["continuous"].to(device)
        gap = batch["gap"].to(device)
        mask = batch["mask"].to(device)
        # 用我们的逐层前向传播提取注意力
        _ = capture.forward_custom(pitch, cont, gap, mask)
        L = int(mask[0].sum().item())
        for layer_idx in range(N_LAYERS):
            w_t = capture.store.get(layer_idx)
            if w_t is None:
                continue
            # w_t: (B=1, n_heads, L_pad, L_pad) -> (n_heads, L_actual, L_actual)
            w_np = w_t[0, :, :L, :L].cpu().numpy()
            results.append({
                "layer": layer_idx,
                "weights": w_np,
                "window_range": (start, end),
                "chord_groups": chord_groups[start:end],
            })
    capture.remove()
    return {"per_window": results, "n_events_total": n}


# ---------------------------------------------------------------- 量化指标
def attention_distance(attn: np.ndarray) -> float:
    """平均注意距离: 对每查询位 i，sum_j p(i,j) * |i-j|，再对 i 取均值。

    Args:
        attn: (L, L) 行归一化注意力（已对 head 平均）
    """
    L = attn.shape[0]
    if L <= 1:
        return 0.0
    pos = np.arange(L)
    dist = np.abs(pos[:, None] - pos[None, :])  # (L, L)
    return float(np.sum(attn * dist) / L)


def within_chord_mass(attn: np.ndarray, chord_groups: list[int]) -> float:
    """同和弦组注意力质量: 对每查询位 i，sum_{j in same group} p(i,j)，对 i 取均值。"""
    L = attn.shape[0]
    if L == 0:
        return 0.0
    g = np.asarray(chord_groups)
    same = (g[:, None] == g[None, :]).astype(np.float32)
    return float(np.sum(attn * same) / L)


def adjacent_mass(attn: np.ndarray) -> float:
    """相邻事件注意力质量: sum over i of [p(i,i-1)+p(i,i+1)] / L（边界只取单边）。"""
    L = attn.shape[0]
    if L <= 1:
        return 0.0
    mass = 0.0
    for i in range(L):
        s = 0.0
        if i > 0:
            s += attn[i, i - 1]
        if i < L - 1:
            s += attn[i, i + 1]
        mass += s
    return float(mass / L)


def self_mass(attn: np.ndarray) -> float:
    """自注意力质量: mean over i of p(i,i)。"""
    L = attn.shape[0]
    if L == 0:
        return 0.0
    return float(np.mean(np.diag(attn)))


def aggregate_metrics(per_window_results: list[dict]) -> dict:
    """对一条 track 的所有窗口聚合指标。

    per_window_results 实际上是 [(window, layer), ...] 的扁平列表（每窗每层一项）。
    聚合方式:
      1. 每窗每层先跨 head 平均 -> (L_win, L_win) 注意力矩阵
      2. 对每 (window, layer) 算 4 项指标
      3. 每个 window 内跨 4 层平均 -> 每窗指标
      4. 跨窗按事件数加权平均 -> track 级指标
    """
    if not per_window_results:
        return {}

    # 按 window_range 分组
    by_window: dict[tuple[int, int], list[dict]] = {}
    for w in per_window_results:
        by_window.setdefault(w["window_range"], []).append(w)

    n_windows_actual = len(by_window)
    n_events_actual = sum((end - start) for (start, end) in by_window)

    per_layer_metrics: dict[int, dict] = {}
    win_metrics = []  # 每窗一个 dict (跨层平均后的指标)
    for w_range, layer_entries in by_window.items():
        L = layer_entries[0]["weights"].shape[1]
        win_layer_metrics = {"dist": [], "same": [], "adj": [], "self": []}
        for w in layer_entries:
            attn_head_avg = w["weights"].mean(axis=0)  # (L, L)
            g = w["chord_groups"]
            d = attention_distance(attn_head_avg)
            sm = within_chord_mass(attn_head_avg, g)
            am = adjacent_mass(attn_head_avg)
            ss = self_mass(attn_head_avg)
            win_layer_metrics["dist"].append(d)
            win_layer_metrics["same"].append(sm)
            win_layer_metrics["adj"].append(am)
            win_layer_metrics["self"].append(ss)
            li = w["layer"]
            if li not in per_layer_metrics:
                per_layer_metrics[li] = {"dist": [], "same": [], "adj": [], "self": []}
            per_layer_metrics[li]["dist"].append(d)
            per_layer_metrics[li]["same"].append(sm)
            per_layer_metrics[li]["adj"].append(am)
            per_layer_metrics[li]["self"].append(ss)
        # 每窗指标: 跨层平均
        win_metrics.append({
            "L": L,
            "dist": float(np.mean(win_layer_metrics["dist"])),
            "same": float(np.mean(win_layer_metrics["same"])),
            "adj": float(np.mean(win_layer_metrics["adj"])),
            "self": float(np.mean(win_layer_metrics["self"])),
        })

    # 跨窗按事件数加权平均
    sum_dist = sum(wm["dist"] * wm["L"] for wm in win_metrics)
    sum_same = sum(wm["same"] * wm["L"] for wm in win_metrics)
    sum_adj = sum(wm["adj"] * wm["L"] for wm in win_metrics)
    sum_self = sum(wm["self"] * wm["L"] for wm in win_metrics)

    return {
        "n_windows": n_windows_actual,
        "n_events": n_events_actual,
        "avg_distance": sum_dist / n_events_actual if n_events_actual else 0.0,
        "within_chord_mass": sum_same / n_events_actual if n_events_actual else 0.0,
        "adjacent_mass": sum_adj / n_events_actual if n_events_actual else 0.0,
        "self_mass": sum_self / n_events_actual if n_events_actual else 0.0,
        "per_layer": {li: {k: float(np.mean(v)) for k, v in d.items()}
                      for li, d in per_layer_metrics.items()},
    }


# ---------------------------------------------------------------- 可视化
def plot_layer_head_grid(attn_list: list[np.ndarray], layer_head_grid: np.ndarray,
                          title: str, path: str) -> None:
    """4 layer × 4 head 注意力热图矩阵（取一条代表 track 的第一个窗口）。

    Args:
        attn_list: 每层一个 (n_heads, L, L) 数组
        layer_head_grid: (N_LAYERS, N_HEADS) 跨 seed 一致性 (spearman)
    """
    fig, axes = plt.subplots(N_LAYERS, N_HEADS, figsize=(N_HEADS * 2.2, N_LAYERS * 2.2))
    for li in range(N_LAYERS):
        for hi in range(N_HEADS):
            ax = axes[li, hi]
            A = attn_list[li][hi]
            im = ax.imshow(A, cmap="viridis", vmin=0, vmax=A.max())
            ax.set_xticks([])
            ax.set_yticks([])
            stability = layer_head_grid[li, hi]
            title_str = f"L{li}H{hi}\nρ={stability:.2f}"
            if li == 0:
                title_str = f"H{hi}\nρ={stability:.2f}"
            if hi == 0:
                title_str = f"L{li} · H{hi}\nρ={stability:.2f}"
            ax.set_title(title_str, fontsize=8)
    fig.suptitle(f"{title}\n(ρ = 跨 3 seed spearman 一致性, 取代表窗口)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_attention_distance_dist(per_seed_metrics: list[dict], seeds: tuple,
                                  path: str) -> None:
    """跨 seed 平均注意距离分布（每 seed 内每 track 一点）。"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for seed_idx, seed in enumerate(seeds):
        seed_metrics = per_seed_metrics[seed_idx]
        # 三条 track 的 within_chord_mass / adjacent_mass
        within = [m["within_chord_mass"] for m in seed_metrics if m]
        adj = [m["adjacent_mass"] for m in seed_metrics if m]
        dist = [m["avg_distance"] for m in seed_metrics if m]
        axes[0].bar(np.arange(len(dist)) + 0.25 * seed_idx - 0.25,
                    dist, width=0.25, label=f"seed{seed}", alpha=0.85)
        axes[1].bar(np.arange(len(within)) + 0.25 * seed_idx - 0.25,
                    within, width=0.25, label=f"seed{seed}", alpha=0.85)
    axes[0].set_ylabel("avg attention distance (events)")
    axes[0].set_xticks(np.arange(3))
    axes[0].set_xticklabels(["track1", "track2", "track3"])
    axes[0].set_title("平均注意距离 (越低 = 注意力越聚焦本地)")
    axes[0].legend()
    axes[1].set_ylabel("within-chord-group mass")
    axes[1].set_xticks(np.arange(3))
    axes[1].set_xticklabels(["track1", "track2", "track3"])
    axes[1].set_title("同和弦组注意力质量 (越高 = 注意力聚焦在同组)")
    axes[1].legend()
    fig.suptitle("S5.11 E6 注意力量化指标跨 seed 稳定性 (fold0 test, player 00)", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_chord_neighbor_mass(per_seed_metrics: list[dict], seeds: tuple, path: str) -> None:
    """同和弦组 vs 相邻事件 注意力质量 跨 seed 比较（聚合）。"""
    # 聚合: 每 seed 一个 (within, adjacent, self) 三元组（3 track 平均）
    within_arr = np.zeros(len(seeds))
    adj_arr = np.zeros(len(seeds))
    self_arr = np.zeros(len(seeds))
    dist_arr = np.zeros(len(seeds))
    for si, seed_metrics in enumerate(per_seed_metrics):
        within_arr[si] = np.mean([m["within_chord_mass"] for m in seed_metrics if m])
        adj_arr[si] = np.mean([m["adjacent_mass"] for m in seed_metrics if m])
        self_arr[si] = np.mean([m["self_mass"] for m in seed_metrics if m])
        dist_arr[si] = np.mean([m["avg_distance"] for m in seed_metrics if m])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(seeds))
    w = 0.2
    ax.bar(x - 1.5 * w, within_arr, w, label="同和弦组 mass", color="#4a90d9")
    ax.bar(x - 0.5 * w, adj_arr, w, label="相邻事件 mass", color="#e8804a")
    ax.bar(x + 0.5 * w, self_arr, w, label="自身 mass", color="#7ad97a")
    ax.bar(x + 1.5 * w, dist_arr, w, label="平均距离", color="#d94a4a")
    ax.set_xticks(x)
    ax.set_xticklabels([f"seed{s}" for s in seeds])
    ax.set_ylabel("mass / distance")
    ax.set_title("S5.11 E6 注意力量化指标 (3-track 平均 ± 跨 seed)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    for i, (a, b, c, d) in enumerate(zip(within_arr, adj_arr, self_arr, dist_arr)):
        ax.text(i - 1.5 * w, a + 0.01, f"{a:.3f}", ha="center", fontsize=7)
        ax.text(i - 0.5 * w, b + 0.01, f"{b:.3f}", ha="center", fontsize=7)
        ax.text(i + 0.5 * w, c + 0.01, f"{c:.3f}", ha="center", fontsize=7)
        ax.text(i + 1.5 * w, d + 0.01, f"{d:.3f}", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- spearman
def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    """两个矩阵的 spearman 相关 (rank 后 pearson)。"""
    a_flat = a.flatten()
    b_flat = b.flatten()
    if len(a_flat) < 2:
        return 0.0
    a_rank = np.argsort(np.argsort(a_flat)).astype(float)
    b_rank = np.argsort(np.argsort(b_flat)).astype(float)
    a_mean = a_rank.mean()
    b_mean = b_rank.mean()
    num = np.sum((a_rank - a_mean) * (b_rank - b_mean))
    den = np.sqrt(np.sum((a_rank - a_mean) ** 2) * np.sum((b_rank - b_mean) ** 2))
    return float(num / den) if den > 0 else 0.0


def cross_seed_stability(per_seed_attn: list[dict]) -> np.ndarray:
    """跨 3 seed 对每 (layer, head) 计算稳定性 (spearman)。

    Args:
        per_seed_attn: list (3 seeds) of {"per_window": [...]}
        取每 seed 的第一窗口每层每 head 的注意力矩阵

    Returns:
        (N_LAYERS, N_HEADS) spearman 一致性矩阵
    """
    stability = np.zeros((N_LAYERS, N_HEADS), dtype=float)
    # 取每 seed 第一窗口的 layer 0 权重作为锚点
    seed_matrices: list[dict[int, np.ndarray]] = []
    for sd in per_seed_attn:
        first_win = sd["per_window"][0]
        per_layer = {w["layer"]: w["weights"] for w in sd["per_window"]
                     if w["window_range"] == first_win["window_range"]}
        seed_matrices.append(per_layer)
    for li in range(N_LAYERS):
        for hi in range(N_HEADS):
            # 取 seed0 vs seed1, seed0 vs seed2 平均
            try:
                a0 = seed_matrices[0][li][hi]
                a1 = seed_matrices[1][li][hi]
                a2 = seed_matrices[2][li][hi]
                # 形状一致 (同窗口同 track)
                if a0.shape == a1.shape == a2.shape:
                    rho01 = spearman_corr(a0, a1)
                    rho02 = spearman_corr(a0, a2)
                    stability[li, hi] = (rho01 + rho02) / 2
            except (KeyError, IndexError):
                stability[li, hi] = 0.0
    return stability


# ---------------------------------------------------------------- 主流程
def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    tracks = load_tracks()
    split = load_player_split(FOLD)
    test_tids = sorted(split["test"])
    print(f"fold{FOLD} test: {len(test_tids)} tracks (player {split['test_player']})")

    selected, sel_info = select_representative_tracks(tracks, test_tids)
    print(f"\n选定 3 条代表 track: {selected}")
    print(f"  lengths: {[len(tracks[t]) for t in selected]}")
    print(f"  accs(seed0): {[sel_info['selected_accs_seed0'][t] for t in selected]}")

    # 对每 seed 提取注意力
    per_seed_attn: list[dict] = []  # 每 seed 一个 dict: {"per_window": [{layer, weights, ...}], ...}
    per_seed_track_metrics: list[list[dict]] = []  # 每 seed 一个 list (3 tracks)
    for seed in SEEDS:
        print(f"\n[seed{seed}] 加载模型 + 提取注意力...")
        model, _ = load_model(FOLD, seed, device)
        seed_attn_per_track: list[dict] = []
        seed_metrics_per_track: list[dict] = []
        # 全 track 的注意力（只对选定 3 条 track 做细化）
        all_windows_per_track = []
        for t in selected:
            res = extract_attention_for_track(model, tracks[t], device)
            all_windows_per_track.append(res)
            m = aggregate_metrics(res["per_window"])
            seed_metrics_per_track.append(m)
            print(f"  {t}: {m.get('n_events')} events / {m.get('n_windows')} windows")
            print(f"    dist={m['avg_distance']:.3f}  "
                  f"within_chord={m['within_chord_mass']:.3f}  "
                  f"adj={m['adjacent_mass']:.3f}  self={m['self_mass']:.3f}")
        # 用第一条 track 的注意力作为跨 seed 一致性分析的样本
        per_seed_attn.append(all_windows_per_track[0])
        per_seed_track_metrics.append(seed_metrics_per_track)
        del model
        torch.cuda.empty_cache() if device == "cuda" else None

    # 跨 seed 一致性矩阵
    stability = cross_seed_stability(per_seed_attn)
    print(f"\n跨 seed 一致性 (spearman ρ, layer × head):")
    for li in range(N_LAYERS):
        row = " ".join(f"L{li}H{hi}={stability[li, hi]:.2f}" for hi in range(N_HEADS))
        print(f"  {row}")

    # 出图 1: layer × head 热图网格 (用 seed0 第一窗口)
    os.makedirs(S5, exist_ok=True)
    first_track_attn = per_seed_attn[0]["per_window"]
    # 收集每 layer 的注意力
    layer_attns: list[np.ndarray] = []
    for li in range(N_LAYERS):
        for w in first_track_attn:
            if w["layer"] == li:
                layer_attns.append(w["weights"])  # (n_heads, L, L)
                break
    if len(layer_attns) == N_LAYERS:
        grid_path = os.path.join(S5, "attention_layer_head_grid.png")
        plot_layer_head_grid(
            layer_attns, stability,
            f"S5.11 E6 Layer×Head 注意力 (fold{FOLD} seed0, track={selected[0]})",
            grid_path)
        print(f"saved: {grid_path}")

    # 出图 2: 跨 seed 平均距离分布 + 同和弦组质量
    dist_path = os.path.join(S5, "attention_distance_dist.png")
    plot_attention_distance_dist(per_seed_track_metrics, SEEDS, dist_path)
    print(f"saved: {dist_path}")

    # 出图 3: 同和弦组/相邻/自身 mass 跨 seed 对比
    mass_path = os.path.join(S5, "attention_chord_neighbor_mass.png")
    plot_chord_neighbor_mass(per_seed_track_metrics, SEEDS, mass_path)
    print(f"saved: {mass_path}")

    # 量化指标汇总
    summary = {
        "scope": "S5.11 E6 Attention 分析; fold0 test (player 00); 3 tracks × 3 seeds",
        "caution": "**注意力非因果证据**: 仅描述模型学到的模式, 不证明模型"
                   "通过注意力机制做决策; 神经网络可能学到与注意力表面无关的"
                   "表征。请勿用作因果归因。",
        "tracks_selected": selected,
        "selection_rule": {
            "track1": "fold0 test 中位长度 track",
            "track2": "fold0 test seed0 最高 string acc track",
            "track3": "fold0 test 最多和弦组数 track",
        },
        "track_meta": sel_info,
        "per_seed_per_track_metrics": [
            [{"track": t, **m} for t, m in zip(selected, per_seed_track_metrics[si])]
            for si in range(len(SEEDS))
        ],
        "cross_seed_stability_spearman": stability.tolist(),
        "stability_interpretation": (
            "ρ > 0.8 = 跨 seed 高度一致 (stable pattern); "
            "ρ < 0.5 = 跨 seed 不一致 (可能是种子敏感的偶然模式)。"
            "只展示稳定 (ρ 高) 的层/头作为代表图。"
        ),
        "aggregate_per_layer_per_seed": {},
    }

    # 跨 seed 平均的 per-layer 指标
    for seed_idx in range(len(SEEDS)):
        sd_metrics = per_seed_track_metrics[seed_idx]
        per_layer_avg = {}
        for m in sd_metrics:
            if not m:
                continue
            for li, lm in m.get("per_layer", {}).items():
                if li not in per_layer_avg:
                    per_layer_avg[li] = {k: [] for k in lm}
                for k, v in lm.items():
                    per_layer_avg[li][k].append(v)
        layer_summary = {li: {k: float(np.mean(v)) for k, v in d.items()}
                         for li, d in per_layer_avg.items()}
        summary["aggregate_per_layer_per_seed"][f"seed{SEEDS[seed_idx]}"] = layer_summary

    # 跨 seed mean ± std 的总体指标 (3 track × 3 seed = 9 样本)
    all_dist = [m["avg_distance"] for sd in per_seed_track_metrics for m in sd if m]
    all_within = [m["within_chord_mass"] for sd in per_seed_track_metrics for m in sd if m]
    all_adj = [m["adjacent_mass"] for sd in per_seed_track_metrics for m in sd if m]
    all_self = [m["self_mass"] for sd in per_seed_track_metrics for m in sd if m]
    summary["overall_metrics_mean_std"] = {
        "avg_distance": (float(np.mean(all_dist)), float(np.std(all_dist, ddof=1))),
        "within_chord_mass": (float(np.mean(all_within)), float(np.std(all_within, ddof=1))),
        "adjacent_mass": (float(np.mean(all_adj)), float(np.std(all_adj, ddof=1))),
        "self_mass": (float(np.mean(all_self)), float(np.std(all_self, ddof=1))),
    }

    out_path = os.path.join(S5, "attention_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nsaved: {out_path}")

    # 选稳定层/头作为代表图
    stable_indices = [(li, hi) for li in range(N_LAYERS) for hi in range(N_HEADS)
                      if stability[li, hi] > 0.8]
    print(f"\n跨 seed 稳定 (ρ>0.8) 的 (layer, head) 对: {len(stable_indices)} 个")
    if stable_indices:
        print(f"  例: {stable_indices[:4]}")

    print("\n[Summary]")
    om = summary["overall_metrics_mean_std"]
    print(f"  avg_distance:      {om['avg_distance'][0]:.4f} ± {om['avg_distance'][1]:.4f}")
    print(f"  within_chord_mass: {om['within_chord_mass'][0]:.4f} ± "
          f"{om['within_chord_mass'][1]:.4f}")
    print(f"  adjacent_mass:     {om['adjacent_mass'][0]:.4f} ± "
          f"{om['adjacent_mass'][1]:.4f}")
    print(f"  self_mass:         {om['self_mass'][0]:.4f} ± {om['self_mass'][1]:.4f}")


if __name__ == "__main__":
    main()
