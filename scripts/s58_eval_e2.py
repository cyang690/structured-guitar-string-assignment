"""S5.8 (3/4): E2 各档 test 评测（纯 Transformer + Trans+DP hard, seed0）。

- 10/25/50%: checkpoints/stage5/e2/trans_fold{k}_seed0_p{level}.pt
- 100%: 复用 S5.4 冻结 checkpoints/stage5/trans_fold{k}_seed0.pt（不重训），
  并逐事件断言重算预测 == 冻结 trans_pred.json / transdp_pred.json（管线自检）
- 口径与 E1 完全一致: 重叠窗(stride=64)概率平均; per-track 指标 -> 池化
  bootstrap 95% CI (seed=0, METRICS 顺序); 6 fold 并集恰 360 track
- DP 参照: outputs/stage3/min_motion_pred.json（不随训练数据变化的水平线）

输出:
  outputs/stage5/e2/preds/p{level}_{trans,hard}.json
  outputs/stage5/e2/e2_results.json
  outputs/stage5/e2/e2_curves.png
用法: python scripts/s58_eval_e2.py
"""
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
from baselines.neural_dp import predict_with_hard_fusion  # noqa: E402
from evaluation.evaluate_transformer import predict_track  # noqa: E402
from evaluation.per_track import METRICS, aggregate, fold_mean, track_metrics  # noqa: E402
from models.transformer import TransformerClassifier  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

S3 = os.path.join(PROJECT_ROOT, "outputs", "stage3")
S5 = os.path.join(PROJECT_ROOT, "outputs", "stage5")
E2 = os.path.join(S5, "e2")
PRED_DIR = os.path.join(E2, "preds")
E2_CKPT = os.path.join(PROJECT_ROOT, "checkpoints", "stage5", "e2")
FROZEN_CKPT = os.path.join(PROJECT_ROOT, "checkpoints", "stage5")
LEVELS = [10, 25, 50, 100]


def load_model(level, fold, device):
    if level == 100:
        path = os.path.join(FROZEN_CKPT, f"trans_fold{fold}_seed0.pt")
    else:
        path = os.path.join(E2_CKPT, f"trans_fold{fold}_seed0_p{level}.pt")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TransformerClassifier().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def load_pred_file(path):
    d = json.load(open(path, encoding="utf-8"))
    return {t: v["predictions"] for t, v in d.items()}


def preds_equal(a, b):
    if len(a) != len(b):
        return False
    return all(x["pred_string"] == y["pred_string"] and x["pred_fret"] == y["pred_fret"]
               for x, y in zip(a, b))


def paired_wtl(tm_a, tm_b, tids, m):
    d = np.array([tm_a[t][m] - tm_b[t][m] for t in tids
                  if tm_a[t][m] is not None and tm_b[t][m] is not None])
    return {"mean_diff": float(d.mean()),
            "win": int((d > 1e-9).sum()), "tie": int((np.abs(d) <= 1e-9).sum()),
            "lose": int((d < -1e-9).sum())}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device = {device}")
    tracks = load_tracks()
    with open(os.path.join(S3, "dp_weights.json"), encoding="utf-8") as f:
        w = json.load(f)["best_weights"]

    frozen_trans = load_pred_file(os.path.join(S5, "trans_pred.json"))
    frozen_hard = load_pred_file(os.path.join(S5, "transdp_pred.json"))
    dp_pred = load_pred_file(os.path.join(S3, "min_motion_pred.json"))
    dp_tids = sorted(dp_pred)
    dp_tm = {t: track_metrics(dp_pred[t]) for t in dp_tids}

    os.makedirs(PRED_DIR, exist_ok=True)
    results = {}
    for level in LEVELS:
        print(f"\n=== level {level}% ===")
        trans_preds, hard_preds = {}, {}
        per_fold_t, per_fold_h = [], []
        val_infos = []
        for fold in range(6):
            sp = load_player_split(fold)
            model, ckpt = load_model(level, fold, device)
            val_infos.append({"fold": fold, "best_epoch": ckpt["best_epoch"],
                              "val_macro_f1": ckpt["val_metrics"]["val_macro_f1"],
                              "val_acc": ckpt["val_metrics"]["val_acc"]})
            ftm, htm = [], []
            for tid in sorted(sp["test"]):
                tp = predict_track(model, tracks[tid], device)
                hp = predict_with_hard_fusion(model, tracks[tid], w, device)
                trans_preds[tid] = tp
                hard_preds[tid] = hp
                ftm.append(track_metrics(tp))
                htm.append(track_metrics(hp))
            per_fold_t.append(fold_mean(ftm))
            per_fold_h.append(fold_mean(htm))
            print(f"  fold{fold}: trans acc {per_fold_t[-1]['string_accuracy']:.4f} "
                  f"mF1 {per_fold_t[-1]['macro_f1']:.4f} | "
                  f"hard acc {per_fold_h[-1]['string_accuracy']:.4f} "
                  f"mF1 {per_fold_h[-1]['macro_f1']:.4f} "
                  f"conflict {per_fold_h[-1]['conflict_rate']}")

        tids = sorted(trans_preds)
        tm_t = {t: track_metrics(trans_preds[t]) for t in tids}
        tm_h = {t: track_metrics(hard_preds[t]) for t in tids}
        pooled_t = [tm_t[t] for t in tids]
        pooled_h = [tm_h[t] for t in tids]

        # 结构断言
        hard_conf = [x["conflict_rate"] for x in pooled_h if x["conflict_rate"] is not None]
        assert all(c == 0.0 for c in hard_conf), "hard conflict 非 0!"

        # 100% 自检：重算 == 冻结预测
        selfcheck = None
        if level == 100:
            mis_t = [t for t in tids if not preds_equal(trans_preds[t], frozen_trans[t])]
            mis_h = [t for t in tids if not preds_equal(hard_preds[t], frozen_hard[t])]
            selfcheck = {"trans_mismatch_tracks": mis_t,
                         "hard_mismatch_tracks": mis_h,
                         "pass": not mis_t and not mis_h}
            print(f"  100% 自检 vs 冻结预测: trans {len(mis_t)} 不一致, "
                  f"hard {len(mis_h)} 不一致 -> {'PASS' if selfcheck['pass'] else 'FAIL'}")
            if not selfcheck["pass"]:
                raise AssertionError("100% 重算与冻结预测不一致")

        for method, preds in (("trans", trans_preds), ("hard", hard_preds)):
            with open(os.path.join(PRED_DIR, f"p{level}_{method}.json"), "w",
                      encoding="utf-8") as f:
                json.dump({t: {"method": f"e2_p{level}_{method}",
                               "predictions": preds[t]} for t in tids}, f)

        gap = {m: paired_wtl(tm_h, tm_t, tids, m)
               for m in ("string_accuracy", "macro_f1", "chord_exact_acc",
                         "conflict_rate", "span_violation_rate", "mean_hand_shift")}
        results[str(level)] = {
            "checkpoints": (
                [f"e2/trans_fold{k}_seed0_p{level}.pt" for k in range(6)]
                if level < 100 else
                [f"trans_fold{k}_seed0.pt (S5.4 frozen)" for k in range(6)]),
            "val": val_infos,
            "transformer": {"aggregate": aggregate(pooled_t),
                            "per_fold": per_fold_t},
            "transdp_hard": {"aggregate": aggregate(pooled_h),
                             "per_fold": per_fold_h},
            "hard_minus_trans": gap,
            "selfcheck_vs_frozen": selfcheck,
        }

    # DP 参照（与数据量无关）
    dp_pooled = [dp_tm[t] for t in dp_tids]
    results["dp_reference"] = {"aggregate": aggregate(dp_pooled),
                               "note": "min-motion DP, 不使用神经模型, 各档水平相同"}

    # ---- H2 判读 ----
    h2 = {"gaps_hard_minus_trans": {}, "monotonic_note": ""}
    for m in ("string_accuracy", "macro_f1"):
        gaps = [results[str(lv)]["hard_minus_trans"][m]["mean_diff"] for lv in LEVELS]
        h2["gaps_hard_minus_trans"][m] = dict(zip(map(str, LEVELS),
                                                  [round(g, 4) for g in gaps]))
        h2["gaps_hard_minus_trans"][m + "_wtl"] = {
            str(lv): [results[str(lv)]["hard_minus_trans"][m][k]
                      for k in ("win", "tie", "lose")] for lv in LEVELS}
    h2["trans_conflict_by_level"] = {
        str(lv): round(results[str(lv)]["transformer"]["aggregate"]
                       ["conflict_rate"]["mean"], 4) for lv in LEVELS}
    gaps_mf1 = [results[str(lv)]["hard_minus_trans"]["macro_f1"]["mean_diff"]
                for lv in LEVELS]
    h2["H2_judgement"] = (
        "先验增益（hard−Trans mF1）随数据量变化 10%%→100%%: %s；"
        "若 10%% 档增益最大则支持 H2（先验主要帮助低数据）；"
        "H2 为趋势性假设, 1 seed 不做显著性检验, 负结果照报。"
        % " → ".join(f"{g:+.4f}" for g in gaps_mf1))
    results["H2"] = h2

    out_path = os.path.join(E2, "e2_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # ---- 曲线 ----
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    panels = [("string_accuracy", "弦准确率 string acc"),
              ("macro_f1", "宏 F1 macro-F1"),
              ("conflict_rate", "同弦冲突率 conflict"),
              ("chord_exact_acc", "整组精确 chord-exact")]
    xs = np.array(LEVELS)
    dp_ref = results["dp_reference"]["aggregate"]
    for ax, (m, title) in zip(axes.flat, panels):
        yt = np.array([results[str(lv)]["transformer"]["aggregate"][m]["mean"]
                       for lv in LEVELS])
        yh = np.array([results[str(lv)]["transdp_hard"]["aggregate"][m]["mean"]
                       for lv in LEVELS])
        lo_t = np.array([results[str(lv)]["transformer"]["aggregate"][m]["ci95"][0]
                         for lv in LEVELS])
        hi_t = np.array([results[str(lv)]["transformer"]["aggregate"][m]["ci95"][1]
                         for lv in LEVELS])
        lo_h = np.array([results[str(lv)]["transdp_hard"]["aggregate"][m]["ci95"][0]
                         for lv in LEVELS])
        hi_h = np.array([results[str(lv)]["transdp_hard"]["aggregate"][m]["ci95"][1]
                         for lv in LEVELS])
        ax.fill_between(xs, lo_t, hi_t, color="#4C72B0", alpha=0.12)
        ax.fill_between(xs, lo_h, hi_h, color="#2CA02C", alpha=0.12)
        ax.plot(xs, yt, "o-", color="#4C72B0", lw=2, ms=7, label="Transformer")
        ax.plot(xs, yh, "s-", color="#2CA02C", lw=2, ms=7, label="Trans+DP (hard)")
        ax.axhline(dp_ref[m]["mean"], color="0.5", ls="--", lw=1.3,
                   label="最小移动 DP（参照）")
        for x, y in zip(xs, yt):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                        xytext=(0, -14), ha="center", fontsize=8, color="#33507a")
        for x, y in zip(xs, yh):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8, color="#1e6b1e")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{lv}%" for lv in LEVELS])
        ax.set_xlabel("训练数据比例（track 数 24/60/120/240 per fold）")
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5, loc="best")
    fig.suptitle("S5.8 E2 数据效率：6-fold leave-one-player-out · seed0 · 360 test tracks",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig_path = os.path.join(E2, "e2_curves.png")
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    print(f"\nsaved: {out_path}\nsaved: {fig_path}")
    print("\n水平     | Trans acc/mF1/conf | Hard acc/mF1/conf | ΔmF1 (W/T/L)")
    for lv in LEVELS:
        ta = results[str(lv)]["transformer"]["aggregate"]
        ha = results[str(lv)]["transdp_hard"]["aggregate"]
        g = results[str(lv)]["hard_minus_trans"]["macro_f1"]
        print(f"{lv:4d}%  | {ta['string_accuracy']['mean']:.4f} "
              f"{ta['macro_f1']['mean']:.4f} {ta['conflict_rate']['mean']:.3f} | "
              f"{ha['string_accuracy']['mean']:.4f} {ha['macro_f1']['mean']:.4f} "
              f"{ha['conflict_rate']['mean']:.3f} | "
              f"{g['mean_diff']:+.4f} ({g['win']}/{g['tie']}/{g['lose']})")
    print("\n" + h2["H2_judgement"])


if __name__ == "__main__":
    main()
