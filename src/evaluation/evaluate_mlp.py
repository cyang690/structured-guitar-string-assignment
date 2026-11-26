"""S4.6: MLP baseline 统一评测 (E1 对比表第 3 行) + S4.7 test 门禁。

协议与规则基线逐项一致 (单一来源 src/evaluation/per_track.py):
  - per-track 指标 -> fold 内均值; 6 fold val/test 各覆盖 360 track 恰一次
  - MLP 每 track 指标 = 3 seed 平均 (seed 0/1/2, 不加权, S4.4 决策)
  - 池化 bootstrap 95% CI (seed=0, n=10000)

test 门禁 (S4.7): --split test 要求
  1) frozen_config_fold{0..5}.yaml 全部存在
  2) outputs/stage4/freeze_audit.json 存在且 pass=true
  3) audit mtime >= 所有 config mtime (审计不早于冻结)
违反任一条直接拒绝运行。

用法:
  python src/evaluation/evaluate_mlp.py --split val    # 无门禁 (诊断)
  python src/evaluation/evaluate_mlp.py --split test   # 门禁后单次运行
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

from baselines.data_io import OUTPUT_STAGE3, load_player_split, load_tracks  # noqa: E402
from evaluation.per_track import (  # noqa: E402
    METRICS, OPEN_PITCH, aggregate, fold_mean, track_metrics,
)
from features.event_features import featurize_events  # noqa: E402
from models.mlp import MLPModel  # noqa: E402

OUTPUT_STAGE4 = os.path.join(PROJECT_ROOT, "outputs", "stage4")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "stage4")
CURVES_DIR = os.path.join(OUTPUT_STAGE4, "curves")
SEEDS = (0, 1, 2)
FOLDS = (0, 1, 2, 3, 4, 5)


# ---------------------------------------------------------------- 门禁 (S4.7)
def check_test_gate() -> list[str]:
    problems: list[str] = []
    cfg_paths = [os.path.join(OUTPUT_STAGE4, f"frozen_config_fold{k}.yaml")
                 for k in FOLDS]
    missing = [p for p in cfg_paths if not os.path.exists(p)]
    if missing:
        problems.append(f"缺少冻结配置: {missing}")
        return problems
    audit_path = os.path.join(OUTPUT_STAGE4, "freeze_audit.json")
    if not os.path.exists(audit_path):
        problems.append("缺少 freeze_audit.json (先运行 scripts/audit_stage4_freeze.py)")
        return problems
    with open(audit_path, encoding="utf-8") as f:
        audit = json.load(f)
    if not audit.get("pass"):
        problems.append(f"freeze_audit.json pass != true: {audit.get('failures')}")
    audit_mtime = os.path.getmtime(audit_path)
    cfg_mtime = max(os.path.getmtime(p) for p in cfg_paths)
    if audit_mtime < cfg_mtime:
        problems.append("freeze_audit.json 早于最新 frozen_config (审计过期, 请重跑审计)")
    return problems


# ---------------------------------------------------------------- 预测
def load_model(fold: int, seed: int, device: str) -> tuple[MLPModel, dict]:
    path = os.path.join(CHECKPOINT_DIR, f"mlp_fold{fold}_seed{seed}.pt")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = MLPModel().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_track(model: MLPModel, events: list[dict], device: str) -> list[dict]:
    """单 track 预测, 输出 schema 与 Stage 3 预测文件一致。"""
    feats = featurize_events(events)
    pitch = torch.from_numpy(feats["pitch_index"]).to(device)
    cont = torch.from_numpy(feats["continuous"]).to(device)
    pred_s = model(pitch, cont).argmax(dim=-1).cpu().tolist()
    return [{
        "event_idx": i,
        "chord_group": e["chord_group"],
        "pitch": e["pitch"],
        "true_string": e["string"],
        "pred_string": s,
        "pred_fret": e["pitch"] - OPEN_PITCH[s],
    } for i, (e, s) in enumerate(zip(events, pred_s))]


# ---------------------------------------------------------------- 聚合辅助
def seed_mean(per_seed: list[dict]) -> dict:
    """同一 track 3 个 seed 的指标平均 (None 跳过)。"""
    return {m: (float(np.mean(vals)) if (vals := [sd[m] for sd in per_seed
                                                   if sd[m] is not None]) else None)
            for m in METRICS}


def collect_mlp(split: str, device: str) -> tuple[list[dict], list[dict], dict]:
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


def load_rules_split(split: str) -> dict[str, list[dict]]:
    """读 Stage 3 两规则预测文件, 返回 {method: {tid: predictions}}。"""
    out = {}
    for name, fname in [("lowest_fret", "lowest_fret_pred.json"),
                        ("min_motion", "min_motion_pred.json")]:
        with open(os.path.join(OUTPUT_STAGE3, fname), encoding="utf-8") as f:
            data = json.load(f)
        out[name] = {tid: d["predictions"] for tid, d in data.items()}
    return out


def player_of(tid: str) -> str:
    return tid[:2]


def mode_of(tid: str) -> str:
    return "solo" if "_solo" in tid else "comp"


def group_mean(tm_by_tid: dict[str, dict], tids: list[str], metric: str) -> float | None:
    vals = [tm_by_tid[t][metric] for t in tids if tm_by_tid[t][metric] is not None]
    return float(np.mean(vals)) if vals else None


def breakdown_table(tm_by_method: dict[str, dict[str, dict]], tids: list[str]) -> list[dict]:
    """per-player × per-mode × method 的 acc/mF1 均值表。"""
    rows = []
    players = sorted({player_of(t) for t in tids})
    for player in players + ["ALL"]:
        ptids = [t for t in tids if player == "ALL" or player_of(t) == player]
        for mode in ("all", "solo", "comp"):
            mtids = [t for t in ptids if mode == "all" or mode_of(t) == mode]
            if not mtids:
                continue
            for method, tm_by_tid in tm_by_method.items():
                rows.append({
                    "player": player, "mode": mode, "method": method,
                    "n_tracks": len(mtids),
                    "string_accuracy": group_mean(tm_by_tid, mtids, "string_accuracy"),
                    "macro_f1": group_mean(tm_by_tid, mtids, "macro_f1"),
                })
    return rows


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


def counterexample_report(tm_mlp: dict[str, dict], tm_lf: dict[str, dict],
                          tm_dp: dict[str, dict], tids: list[str]) -> dict:
    """MLP 反例统计: 与两规则逐 track 对比 (指标 = string_accuracy)。"""
    worse_both, worse_dp, beats_dp = [], [], []
    for t in tids:
        a, lf, dp = (tm_mlp[t]["string_accuracy"], tm_lf[t]["string_accuracy"],
                     tm_dp[t]["string_accuracy"])
        if a < dp:
            worse_dp.append(t)
            if a < lf:
                worse_both.append(t)
        else:
            beats_dp.append(t)
    gap = sorted(tids, key=lambda t: tm_mlp[t]["string_accuracy"]
                 - max(tm_lf[t]["string_accuracy"], tm_dp[t]["string_accuracy"]))
    return {
        "metric": "string_accuracy (per-track, MLP=3-seed mean)",
        "n_tracks": len(tids),
        "n_mlp_worse_than_both_rules": len(worse_both),
        "n_mlp_worse_than_dp": len(worse_dp),
        "n_mlp_beats_or_ties_dp": len(beats_dp),
        "dp_losing_tracks_recovered_by_mlp":
            sum(1 for t in tids if tm_dp[t]["string_accuracy"] < tm_lf[t]["string_accuracy"]
                and tm_mlp[t]["string_accuracy"] >= tm_dp[t]["string_accuracy"]),
        "worst_15": [{
            "track": t,
            "mlp_acc": round(tm_mlp[t]["string_accuracy"], 4),
            "lf_acc": round(tm_lf[t]["string_accuracy"], 4),
            "dp_acc": round(tm_dp[t]["string_accuracy"], 4),
            "player": player_of(t), "mode": mode_of(t),
        } for t in gap[:15]],
        "worse_than_both_tracks": sorted(worse_both),
    }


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
    fig.suptitle("S4.5 MLP 学习曲线 (6 fold)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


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
    ax.set_xlabel("pred string"); ax.set_ylabel("true string")
    ax.set_title("MLP 混淆矩阵 (test 池化, 行归一化, seed 0)")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- 主流程
def run(split: str, device: str) -> dict:
    print(f"[{split}] 评测 MLP (3 seed) + 两规则 ...")
    mlp_pooled, mlp_per_fold, preds_seed0 = collect_mlp(split, device)
    rules = load_rules_split(split)
    tracks = load_tracks()
    tids_all = sorted(tracks)

    def per_track_of(preds_by_track):
        return {tid: track_metrics(preds_by_track[tid]) for tid in tids_all}

    tm_by_method = {"mlp": {t: m for t, m in zip(tids_all, mlp_pooled)}}
    for name, data in rules.items():
        tm_by_method[name] = per_track_of(data)
    tm_lf, tm_dp = tm_by_method["lowest_fret"], tm_by_method["min_motion"]

    result = {
        "split": split,
        "protocol": "per-track metric -> fold 均值; 6-fold mean±std; 池化 bootstrap 95% CI "
                    "(seed=0); MLP 每 track = seed 0/1/2 平均 (不加权)",
        "mlp_checkpoints": [f"mlp_fold{k}_seed{s}.pt" for k in FOLDS for s in SEEDS],
    }
    methods_pooled = {"mlp": mlp_pooled}
    for name in ("lowest_fret", "min_motion"):
        methods_pooled[name] = [tm_by_method[name][t] for t in tids_all]
    for name, pooled in methods_pooled.items():
        agg = aggregate(pooled)
        if name == "mlp":
            pf = mlp_per_fold
        else:
            pf = [fold_mean([tm_by_method[name][t] for t in sorted(load_player_split(f)[split])])
                  for f in FOLDS]
        for m in METRICS:
            vv = [x[m] for x in pf if x[m] is not None]
            agg[m]["fold_mean"] = float(np.mean(vv))
            agg[m]["fold_std"] = float(np.std(vv))
        result[name] = {"aggregate": agg, "per_fold": pf}

    C = np.zeros((6, 6), dtype=np.int64)
    for tid in tids_all:
        for p in preds_seed0[tid]:
            C[p["true_string"], p["pred_string"]] += 1
    result["confusion_matrix_seed0"] = C.tolist()
    result["per_string_f1_seed0"] = per_string_f1(C)
    result["per_player_breakdown"] = breakdown_table(tm_by_method, tids_all)
    if split == "test":
        result["counterexamples"] = counterexample_report(tm_by_method["mlp"], tm_lf, tm_dp, tids_all)

    os.makedirs(OUTPUT_STAGE4, exist_ok=True)
    suffix = "" if split == "test" else "_val"
    pred_path = os.path.join(OUTPUT_STAGE4, f"mlp_pred{suffix}.json")
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump({tid: {"method": "mlp_seed0", "predictions": preds_seed0[tid]}
                   for tid in tids_all}, f)
    metrics_path = os.path.join(OUTPUT_STAGE4, f"mlp_metrics{suffix}.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # CSV 导出
    import csv
    bp = os.path.join(OUTPUT_STAGE4, f"per_player_breakdown{suffix}.csv")
    with open(bp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["player", "mode", "method", "n_tracks",
                                          "string_accuracy", "macro_f1"])
        w.writeheader()
        w.writerows(result["per_player_breakdown"])
    sp = os.path.join(OUTPUT_STAGE4, f"per_string_f1{suffix}.csv")
    with open(sp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["string", "support", "precision", "recall", "f1"])
        w.writeheader()
        w.writerows(result["per_string_f1_seed0"])

    if split == "test":
        plot_confusion(C, os.path.join(OUTPUT_STAGE4, "confusion_matrix.png"))
        with open(os.path.join(OUTPUT_STAGE4, "counterexamples.md"), "w", encoding="utf-8") as f:
            ce = result["counterexamples"]
            f.write(f"# MLP 反例清单 ({ce['metric']})\n\n")
            f.write(f"- track 总数: {ce['n_tracks']}\n")
            f.write(f"- MLP 劣于 DP: {ce['n_mlp_worse_than_dp']}; "
                    f"劣于两条规则: {ce['n_mlp_worse_than_both_rules']}; "
                    f"持平或优于 DP: {ce['n_mlp_beats_or_ties_dp']}\n")
            f.write(f"- DP 反例 (DP<LF) 中被 MLP 修复: {ce['dp_losing_tracks_recovered_by_mlp']}\n\n")
            f.write("## 最差 15 track (MLP acc - max(LF, DP))\n\n")
            f.write("| track | player | mode | MLP | LF | DP |\n|---|---|---|---|---|---|\n")
            for r in ce["worst_15"]:
                f.write(f"| {r['track']} | {r['player']} | {r['mode']} | "
                        f"{r['mlp_acc']:.3f} | {r['lf_acc']:.3f} | {r['dp_acc']:.3f} |\n")
    else:
        plot_learning_curves(os.path.join(OUTPUT_STAGE4, "learning_curves.png"))

    print(f"saved: {pred_path}\nsaved: {metrics_path}")
    a = result["mlp"]["aggregate"]
    print(f"[{split}] MLP: acc {a['string_accuracy']['mean']:.4f} "
          f"[{a['string_accuracy']['ci95'][0]:.4f}, {a['string_accuracy']['ci95'][1]:.4f}]  "
          f"mF1 {a['macro_f1']['mean']:.4f} "
          f"[{a['macro_f1']['ci95'][0]:.4f}, {a['macro_f1']['ci95'][1]:.4f}]")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="S4.6 MLP 统一评测")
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
        print("test 门禁通过 (6 个 frozen config + freeze_audit PASS)\n")
    run(args.split, args.device)


if __name__ == "__main__":
    main()
