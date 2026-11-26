"""S5.4c: Transformer 统一评测 (E1 对比表第 4 行) + Stage 5 test 门禁。

协议与 MLP / 规则基线逐项一致 (单一来源 src/evaluation/per_track.py):
  - per-track 指标 -> fold 内均值; 6 fold val/test 各覆盖 360 track 恰一次
  - Transformer 每 track 指标 = 3 seed 平均 (seed 0/1/2, 不加权, alpha=0 纯 Transformer)
  - 池化 bootstrap 95% CI (seed=0, n=10000)
  - 评价用重叠窗 (stride=64) + softmax 概率跨窗平均后 argmax (确定性合并)

test 门禁 (S5.4): --split test 要求
  1) frozen_config_fold{0..5}.yaml 全部存在
  2) outputs/stage5/freeze_audit.json 存在且 pass=true
  3) audit mtime >= 所有 config mtime (审计不早于冻结)
  4) alpha=0 (纯 Transformer; 先验融合产物不应存在)
违反任一条直接拒绝运行。

时序硬约束: 纯 Transformer test 必须在 S5.5 先验融合开发之前冻结。

用法:
  python -m evaluation.evaluate_transformer --split val    # 无门禁 (诊断)
  python -m evaluation.evaluate_transformer --split test   # 门禁后单次运行
（从 src/ 目录运行: python -m evaluation.evaluate_transformer --split test）
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.data_io import load_player_split, load_tracks  # noqa: E402
from evaluation.per_track import (  # noqa: E402
    METRICS, OPEN_PITCH, aggregate, fold_mean, track_metrics,
)
from features.sequence import (  # noqa: E402
    EVAL_STRIDE_EVENTS, MAX_WINDOW_EVENTS,
    collate_windows, merge_window_predictions, prepare_track_windows, split_windows,
)
from models.transformer import TransformerClassifier  # noqa: E402

OUTPUT_STAGE5 = os.path.join(PROJECT_ROOT, "outputs", "stage5")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "stage5")
CURVES_DIR = os.path.join(OUTPUT_STAGE5, "curves")
SEEDS = (0, 1, 2)
FOLDS = (0, 1, 2, 3, 4, 5)


# ---------------------------------------------------------------- 门禁
def check_test_gate() -> list[str]:
    problems: list[str] = []
    cfg_paths = [os.path.join(OUTPUT_STAGE5, f"frozen_config_fold{k}.yaml")
                 for k in FOLDS]
    missing = [p for p in cfg_paths if not os.path.exists(p)]
    if missing:
        problems.append(f"缺少冻结配置: {missing}")
        return problems
    audit_path = os.path.join(OUTPUT_STAGE5, "freeze_audit.json")
    if not os.path.exists(audit_path):
        problems.append("缺少 freeze_audit.json (先运行 scripts/audit_stage5_freeze.py)")
        return problems
    with open(audit_path, encoding="utf-8") as f:
        audit = json.load(f)
    if not audit.get("pass"):
        problems.append(f"freeze_audit.json pass != true: {audit.get('failures')}")
    audit_mtime = os.path.getmtime(audit_path)
    cfg_mtime = max(os.path.getmtime(p) for p in cfg_paths)
    if audit_mtime < cfg_mtime:
        problems.append("freeze_audit.json 早于最新 frozen_config (审计过期, 请重跑审计)")
    # 时序硬约束: S5.5 先验融合产物不应先于本 test 存在
    prior_artifacts = []
    for name in ("prior_fusion.py", "neural_dp.py"):
        p = os.path.join(PROJECT_ROOT, "src", "models", name)
        if os.path.exists(p):
            prior_artifacts.append(p)
    for name in ("alpha_tau_grid.json", "transdp_pred.json", "transdp_metrics.json"):
        p = os.path.join(OUTPUT_STAGE5, name)
        if os.path.exists(p):
            prior_artifacts.append(p)
    if prior_artifacts:
        problems.append(
            f"S5.5 先验融合产物已存在 ({len(prior_artifacts)} 项): "
            f"{[os.path.relpath(p, PROJECT_ROOT) for p in prior_artifacts]}。"
            "纯 Transformer test 必须先于 S5.5 先验融合开发冻结；请检查时序合规。"
        )
    return problems


# ---------------------------------------------------------------- 预测
def load_model(fold: int, seed: int, device: str) -> tuple[TransformerClassifier, dict]:
    path = os.path.join(CHECKPOINT_DIR, f"trans_fold{fold}_seed{seed}.pt")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TransformerClassifier().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_track(model: TransformerClassifier, events: list[dict],
                  device: str) -> list[dict]:
    """单 track 预测，输出 schema 与 Stage 3/4 预测文件一致。

    评价用重叠窗 (stride=64, group 对齐) + softmax 概率跨窗平均后 argmax。
    """
    if not events:
        return []
    windows = prepare_track_windows(events, max_events=MAX_WINDOW_EVENTS,
                                    stride=EVAL_STRIDE_EVENTS)
    if not windows:
        return []
    probs_list = []
    for w in windows:
        batch = collate_windows([w])
        pitch = batch["pitch_index"].to(device)
        cont = batch["continuous"].to(device)
        gap = batch["gap"].to(device)
        mask = batch["mask"].to(device)
        logits = model(pitch, cont, gap, mask)
        probs = torch.softmax(logits, dim=-1)
        probs_list.append(probs[0, :len(w["pitch_index"])].cpu().numpy())
    n_ev = len(events)
    chord_groups = [int(e.get("chord_group", 0)) for e in events]
    win_ranges = split_windows(n_ev, chord_groups, MAX_WINDOW_EVENTS, EVAL_STRIDE_EVENTS)
    merged = merge_window_predictions(probs_list, win_ranges, n_ev)
    preds = merged.argmax(axis=-1)
    return [{
        "event_idx": i,
        "chord_group": e["chord_group"],
        "pitch": e["pitch"],
        "true_string": e["string"],
        "pred_string": int(s),
        "pred_fret": int(e["pitch"] - OPEN_PITCH[s]),
    } for i, (e, s) in enumerate(zip(events, preds))]


# ---------------------------------------------------------------- 聚合辅助
def seed_mean(per_seed: list[dict]) -> dict:
    return {m: (float(np.mean(vals)) if (vals := [sd[m] for sd in per_seed
                                                 if sd[m] is not None]) else None)
            for m in METRICS}


def collect_transformer(split: str, device: str) -> tuple[list[dict], list[dict], dict]:
    """返回 (池化 per-track 指标 seed-mean, 每 fold 均值, seed0 预测)。"""
    tracks = load_tracks()
    pooled, per_fold, preds_seed0 = [], [], {}
    for fold in FOLDS:
        sp = load_player_split(fold)
        tids = sorted(sp[split])
        per_seed_track = {tid: [] for tid in tids}
        for seed in SEEDS:
            model, _ = load_model(fold, seed, device)
            for tid in tids:
                preds = predict_track(model, tracks[tid], device)
                if seed == 0:
                    preds_seed0[tid] = preds
                per_seed_track[tid].append(track_metrics(preds))
        tm = [seed_mean(per_seed_track[tid]) for tid in tids]
        pooled.extend(tm)
        per_fold.append(fold_mean(tm))
        print(f"  fold {fold} ({split}): acc "
              f"{per_fold[-1]['string_accuracy']:.4f}, mF1 {per_fold[-1]['macro_f1']:.4f}")
    return pooled, per_fold, preds_seed0


# ---------------------------------------------------------------- 图
def _setup_cjk_font() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def plot_learning_curves(path: str) -> None:
    _setup_cjk_font()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for fold in FOLDS:
        curves = [json.load(open(os.path.join(CURVES_DIR, f"fold{fold}_seed{s}_curves.json"),
                                 encoding="utf-8")) for s in SEEDS]
        n = min(len(c["epoch"]) for c in curves)
        f1_seeds = np.array([[c["val_macro_f1"][i] for i in range(n)] for c in curves])
        loss_seeds = np.array([[c["val_loss"][i] for i in range(n)] for c in curves])
        f1_m, f1_sd = f1_seeds.mean(axis=0), f1_seeds.std(axis=0, ddof=1)
        loss_m, loss_sd = loss_seeds.mean(axis=0), loss_seeds.std(axis=0, ddof=1)
        epochs = np.arange(1, n + 1)
        line, = axes[0].plot(epochs, f1_m, label=f"fold {fold}")
        axes[0].fill_between(epochs, f1_m - f1_sd, f1_m + f1_sd,
                             color=line.get_color(), alpha=0.12, linewidth=0)
        line, = axes[1].plot(epochs, loss_m, label=f"fold {fold}")
        axes[1].fill_between(epochs, loss_m - loss_sd, loss_m + loss_sd,
                             color=line.get_color(), alpha=0.12, linewidth=0)
    axes[0].set_ylabel("val macro-F1")
    axes[0].set_title("val macro-F1 (3-seed 均值 ± std 带)")
    axes[1].set_ylabel("val loss")
    axes[1].set_title("val loss (不加权; 3-seed 均值 ± std 带)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("S5.4 Transformer 学习曲线 (6 fold)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(C: np.ndarray, path: str) -> None:
    _setup_cjk_font()
    import matplotlib.pyplot as plt

    row = C / np.clip(C.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(row, vmin=0, vmax=1, cmap="Blues")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{row[i, j]:.2f}", ha="center", va="center",
                    color="white" if row[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("pred string")
    ax.set_ylabel("true string")
    ax.set_title("Transformer 混淆矩阵 (test 池化, 行归一化, seed 0)")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def per_string_f1(C: np.ndarray) -> list[dict]:
    rows = []
    for s in range(6):
        tp = float(C[s, s])
        fp = float(C[:, s].sum() - C[s, s])
        fn = float(C[s, :].sum() - C[s, s])
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        f1 = 2 * prec * rec / (prec + rec) if prec and rec else None
        rows.append({"string": s, "support": int(C[s, :].sum()),
                     "precision": prec, "recall": rec, "f1": f1})
    return rows


def player_of(tid: str) -> str:
    return tid[:2]


def mode_of(tid: str) -> str:
    return "solo" if "_solo" in tid else "comp"


def group_mean(tm_by_tid: dict[str, dict], tids: list[str], metric: str) -> float | None:
    vals = [tm_by_tid[t][metric] for t in tids if tm_by_tid[t][metric] is not None]
    return float(np.mean(vals)) if vals else None


def breakdown_table(tm_by_tid: dict[str, dict], tids: list[str]) -> list[dict]:
    rows = []
    players = sorted({player_of(t) for t in tids})
    for player in players + ["ALL"]:
        ptids = [t for t in tids if player == "ALL" or player_of(t) == player]
        for mode in ("all", "solo", "comp"):
            mtids = [t for t in ptids if mode == "all" or mode_of(t) == mode]
            if not mtids:
                continue
            rows.append({
                "player": player, "mode": mode, "n_tracks": len(mtids),
                "string_accuracy": group_mean(tm_by_tid, mtids, "string_accuracy"),
                "macro_f1": group_mean(tm_by_tid, mtids, "macro_f1"),
            })
    return rows


# ---------------------------------------------------------------- 主流程
def run(split: str, device: str) -> dict:
    print(f"[{split}] 评测 Transformer (3 seed, alpha=0 纯 Transformer) ...")
    trans_pooled, trans_per_fold, preds_seed0 = collect_transformer(split, device)
    tracks = load_tracks()
    tids_all = sorted(tracks)

    tm_by_tid = {t: m for t, m in zip(tids_all, trans_pooled)}

    result = {
        "split": split,
        "method": "transformer",
        "alpha": 0.0,
        "protocol": "per-track metric -> fold 均值; 6-fold mean±std; 池化 bootstrap 95% CI "
                    "(seed=0); Transformer 每 track = seed 0/1/2 平均 (不加权, alpha=0)",
        "checkpoints": [f"trans_fold{k}_seed{s}.pt" for k in FOLDS for s in SEEDS],
    }
    agg = aggregate(trans_pooled)
    for m in METRICS:
        vv = [x[m] for x in trans_per_fold if x[m] is not None]
        agg[m]["fold_mean"] = float(np.mean(vv))
        agg[m]["fold_std"] = float(np.std(vv))
    result["transformer"] = {"aggregate": agg, "per_fold": trans_per_fold}

    C = np.zeros((6, 6), dtype=np.int64)
    for tid in tids_all:
        for p in preds_seed0[tid]:
            C[p["true_string"], p["pred_string"]] += 1
    result["confusion_matrix_seed0"] = C.tolist()
    result["per_string_f1_seed0"] = per_string_f1(C)
    result["per_player_breakdown"] = breakdown_table(tm_by_tid, tids_all)

    os.makedirs(OUTPUT_STAGE5, exist_ok=True)
    suffix = "" if split == "test" else "_val"
    pred_path = os.path.join(OUTPUT_STAGE5, f"trans_pred{suffix}.json")
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump({tid: {"method": "transformer_seed0_alpha0",
                         "predictions": preds_seed0[tid]}
                   for tid in tids_all}, f)
    metrics_path = os.path.join(OUTPUT_STAGE5, f"trans_metrics{suffix}.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # CSV 导出
    import csv
    bp = os.path.join(OUTPUT_STAGE5, f"per_player_breakdown{suffix}.csv")
    with open(bp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["player", "mode", "n_tracks",
                                          "string_accuracy", "macro_f1"])
        w.writeheader()
        w.writerows(result["per_player_breakdown"])
    sp = os.path.join(OUTPUT_STAGE5, f"per_string_f1{suffix}.csv")
    with open(sp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["string", "support", "precision", "recall", "f1"])
        w.writeheader()
        w.writerows(result["per_string_f1_seed0"])

    if split == "test":
        plot_confusion(C, os.path.join(OUTPUT_STAGE5, "confusion_matrix.png"))
    else:
        plot_learning_curves(os.path.join(OUTPUT_STAGE5, "learning_curves.png"))

    print(f"saved: {pred_path}\nsaved: {metrics_path}")
    a = result["transformer"]["aggregate"]
    print(f"[{split}] Transformer: acc {a['string_accuracy']['mean']:.4f} "
          f"[{a['string_accuracy']['ci95'][0]:.4f}, {a['string_accuracy']['ci95'][1]:.4f}]  "
          f"mF1 {a['macro_f1']['mean']:.4f} "
          f"[{a['macro_f1']['ci95'][0]:.4f}, {a['macro_f1']['ci95'][1]:.4f}]")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="S5.4 Transformer 统一评测")
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.split == "test":
        problems = check_test_gate()
        if problems:
            print("test 门禁未通过, 拒绝运行:")
            for p in problems:
                print(f"  - {p}")
            sys.exit(2)
        print("test 门禁通过 (6 个 frozen config + freeze_audit PASS + 时序约束 OK)\n")
    run(args.split, args.device)


if __name__ == "__main__":
    main()
