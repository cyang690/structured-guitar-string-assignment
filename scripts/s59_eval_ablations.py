"""S5.9 E3 消融评测：fold0 test (60 tracks, player 00), seed0。

四项消融 + full model 参照:
  A1: 去 context     = MLP (冻结 mlp_pred.json)
  A2: 去 chord_size   = 新训练 checkpoint (chord_size 置零)
  A3: 去 DP prior     = 纯 Transformer (冻结 trans_pred.json)
  A4: 可学习 alpha    = 新训练 checkpoint (soft fusion, alpha 随训练优化)
  Full: Trans+DP hard  = 冻结 transdp_pred.json (S5.6)
  Fixed alpha ref:    = S5.5 最优 soft (alpha=0.25, tau=0.5, 纯 Trans ckpt)

每项评测: Trans 路线 (soft/纯) + hard 路线 (如有)
输出: outputs/stage5/e3/e3_results.json + e3_summary.png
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
from evaluation.per_track import track_metrics  # noqa: E402
from models.transformer import TransformerClassifier  # noqa: E402
from models.prior_fusion import (  # noqa: E402
    predict_with_soft_fusion, load_dp_prior_for_track,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

S3 = os.path.join(PROJECT_ROOT, "outputs", "stage3")
S4 = os.path.join(PROJECT_ROOT, "outputs", "stage4")
S5 = os.path.join(PROJECT_ROOT, "outputs", "stage5")
E3_DIR = os.path.join(S5, "e3")
E3_CKPT = os.path.join(PROJECT_ROOT, "checkpoints", "stage5", "e3")


def load_dp_prior():
    """加载 Stage 3 dp_prior.npz。"""
    path = os.path.join(S3, "dp_prior.npz")
    data = np.load(path, allow_pickle=True)
    return {
        "track_ids": data["track_ids"],
        "event_idx": data["event_idx"],
        "costs": data["costs"],
        "log_p_dp": data["log_p_dp"],
        "legal_mask": data["legal_mask"],
        "tau": float(data["tau"]),
    }


def load_pred_file(path):
    d = json.load(open(path, encoding="utf-8"))
    return {t: v["predictions"] for t, v in d.items()}


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TransformerClassifier().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def eval_preds(preds_by_tid, tids):
    tms = [track_metrics(preds_by_tid[t]) for t in tids]
    agg = {}
    for m in ["string_accuracy", "macro_f1", "chord_exact_acc", "conflict_rate",
              "span_violation_rate", "mean_hand_shift"]:
        vals = [x[m] for x in tms if x[m] is not None]
        agg[m] = {"mean": float(np.mean(vals)) if vals else None,
                  "n": len(vals)}
    return agg


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tracks = load_tracks()
    split = load_player_split(0)
    test_tids = sorted(split["test"])
    print(f"fold0 test: {len(test_tids)} tracks (player {split['test_player']})")

    with open(os.path.join(S3, "dp_weights.json"), encoding="utf-8") as f:
        w = json.load(f)["best_weights"]

    results = {}

    # ---- A1: MLP (no context) ----
    print("\n[A1] MLP (no sequence context)")
    mlp_preds = load_pred_file(os.path.join(S4, "mlp_pred.json"))
    a1 = eval_preds(mlp_preds, test_tids)
    results["A1_no_context_MLP"] = a1
    print(f"  acc {a1['string_accuracy']['mean']:.4f}  mF1 {a1['macro_f1']['mean']:.4f}  "
          f"conflict {a1['conflict_rate']['mean']:.4f}  chord-exact {a1['chord_exact_acc']['mean']:.4f}")

    # ---- A2: ablate chord_size (wrapper model that zeros chord_size[:, 3]) ----
    print("\n[A2] Transformer (chord_size ablated)")
    from torch import nn
    class ChordSizeAblatedModel(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
        def forward(self, pitch, cont, gap, mask):
            cont = cont.clone()
            cont[:, :, 3] = 0.0
            return self.base(pitch, cont, gap, mask)
    model_a2_raw, ckpt_a2 = load_model(
        os.path.join(E3_CKPT, "trans_fold0_seed0_ablate_chordsize.pt"), device)
    model_a2 = ChordSizeAblatedModel(model_a2_raw).to(device)
    model_a2.eval()
    a2_preds, a2_hard_preds = {}, {}
    with torch.no_grad():
        for tid in test_tids:
            events = tracks[tid]
            a2_preds[tid] = predict_track(model_a2, events, device)
            a2_hard_preds[tid] = predict_with_hard_fusion(model_a2, events, w, device)
    a2 = eval_preds(a2_preds, test_tids)
    a2h = eval_preds(a2_hard_preds, test_tids)
    results["A2_no_chordsize"] = {"trans": a2, "hard": a2h}
    print(f"  trans: acc {a2['string_accuracy']['mean']:.4f}  mF1 {a2['macro_f1']['mean']:.4f}  "
          f"conflict {a2['conflict_rate']['mean']:.4f}")
    print(f"  hard:  acc {a2h['string_accuracy']['mean']:.4f}  mF1 {a2h['macro_f1']['mean']:.4f}  "
          f"conflict {a2h['conflict_rate']['mean']:.4f}  "
          f"chord-exact {a2h['chord_exact_acc']['mean']:.4f}")

    # ---- A3: pure Transformer (no DP prior) ----
    print("\n[A3] Pure Transformer (no DP prior)")
    trans_preds = load_pred_file(os.path.join(S5, "trans_pred.json"))
    a3 = eval_preds(trans_preds, test_tids)
    results["A3_no_dp_prior"] = a3
    print(f"  acc {a3['string_accuracy']['mean']:.4f}  mF1 {a3['macro_f1']['mean']:.4f}  "
          f"conflict {a3['conflict_rate']['mean']:.4f}")

    # ---- A4: learnable alpha (soft fusion) ----
    print("\n[A4] Learnable alpha (soft fusion, trained with prior)")
    model_a4, ckpt_a4 = load_model(
        os.path.join(E3_CKPT, "trans_fold0_seed0_learnable_alpha.pt"), device)
    learned_alpha = ckpt_a4["alpha"]
    print(f"  learned alpha = {learned_alpha:.4f}")
    dp_prior = load_dp_prior()
    a4_soft_preds, a4_hard_preds = {}, {}
    for tid in test_tids:
        events = tracks[tid]
        log_p, legal = load_dp_prior_for_track(dp_prior, tid, events)
        a4_soft_preds[tid] = predict_with_soft_fusion(
            model_a4, events, log_p, legal, learned_alpha, device)
        a4_hard_preds[tid] = predict_with_hard_fusion(model_a4, events, w, device)
    a4s = eval_preds(a4_soft_preds, test_tids)
    a4h = eval_preds(a4_hard_preds, test_tids)
    results["A4_learnable_alpha"] = {"soft_learned": a4s, "hard": a4h,
                                      "learned_alpha": learned_alpha}
    print(f"  soft(α={learned_alpha:.3f}): acc {a4s['string_accuracy']['mean']:.4f}  "
          f"mF1 {a4s['macro_f1']['mean']:.4f}  conflict {a4s['conflict_rate']['mean']:.4f}")
    print(f"  hard:  acc {a4h['string_accuracy']['mean']:.4f}  "
          f"mF1 {a4h['macro_f1']['mean']:.4f}  "
          f"conflict {a4h['conflict_rate']['mean']:.4f}  "
          f"chord-exact {a4h['chord_exact_acc']['mean']:.4f}")

    # ---- Fixed alpha reference (S5.5 best soft, alpha=0.25, tau=0.5) ----
    print("\n[Ref] Fixed alpha=0.25 tau=0.5 (S5.5 best soft, pure Trans ckpt)")
    model_full, _ = load_model(
        os.path.join(PROJECT_ROOT, "checkpoints", "stage5", "trans_fold0_seed0.pt"), device)
    from baselines.dp_marginal import costs_to_log_p_dp
    log_p_all, legal_all = costs_to_log_p_dp(dp_prior["costs"], 0.5), dp_prior["legal_mask"]
    tid_arr = dp_prior["track_ids"]
    eidx_arr = dp_prior["event_idx"]
    fixed_soft_preds = {}
    for tid in test_tids:
        events = tracks[tid]
        sel = np.where(tid_arr == tid)[0]
        sel = sel[np.argsort(eidx_arr[sel])]
        lp = log_p_all[sel]
        lm = legal_all[sel]
        fixed_soft_preds[tid] = predict_with_soft_fusion(
            model_full, events, lp, lm, 0.25, device)
    fixed_soft = eval_preds(fixed_soft_preds, test_tids)
    results["ref_fixed_alpha0.25_tau0.5"] = fixed_soft
    print(f"  soft(α=0.25,τ=0.5): acc {fixed_soft['string_accuracy']['mean']:.4f}  "
          f"mF1 {fixed_soft['macro_f1']['mean']:.4f}  "
          f"conflict {fixed_soft['conflict_rate']['mean']:.4f}")

    # ---- Full model (Trans+DP hard, frozen) ----
    print("\n[Full] Trans+DP hard (frozen S5.6)")
    hard_preds = load_pred_file(os.path.join(S5, "transdp_pred.json"))
    full = eval_preds(hard_preds, test_tids)
    results["full_transdp_hard"] = full
    print(f"  acc {full['string_accuracy']['mean']:.4f}  mF1 {full['macro_f1']['mean']:.4f}  "
          f"conflict {full['conflict_rate']['mean']:.4f}  "
          f"chord-exact {full['chord_exact_acc']['mean']:.4f}")

    # ---- Save ----
    out_path = os.path.join(E3_DIR, "e3_results.json")
    os.makedirs(E3_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nsaved: {out_path}")

    # ---- Summary table ----
    print(f"\n{'ablation':28s} {'route':8s} {'acc':>7} {'mF1':>7} {'conf':>6} {'c-exact':>8}")
    print("-" * 70)
    for key, label in [
        ("A1_no_context_MLP", "A1: no context (MLP)"),
        ("A2_no_chordsize", "A2: no chord_size"),
        ("A3_no_dp_prior", "A3: no DP prior"),
        ("A4_learnable_alpha", "A4: learnable α"),
        ("ref_fixed_alpha0.25_tau0.5", "Ref: fixed α=0.25"),
        ("full_transdp_hard", "Full: Trans+DP hard"),
    ]:
        r = results[key]
        if "trans" in r:
            for sub, route in [("trans", "trans"), ("hard", "hard")]:
                if sub in r:
                    m = r[sub]
                    print(f"{label:28s} {route:8s} "
                          f"{m['string_accuracy']['mean']:7.4f} "
                          f"{m['macro_f1']['mean']:7.4f} "
                          f"{m['conflict_rate']['mean']:6.3f} "
                          f"{m['chord_exact_acc']['mean']:8.4f}")
        elif "soft_learned" in r:
            m = r["soft_learned"]
            print(f"{label:28s} {'soft':8s} "
                  f"{m['string_accuracy']['mean']:7.4f} "
                  f"{m['macro_f1']['mean']:7.4f} "
                  f"{m['conflict_rate']['mean']:6.3f} "
                  f"{m['chord_exact_acc']['mean']:8.4f}")
            m = r["hard"]
            print(f"{'':28s} {'hard':8s} "
                  f"{m['string_accuracy']['mean']:7.4f} "
                  f"{m['macro_f1']['mean']:7.4f} "
                  f"{m['conflict_rate']['mean']:6.3f} "
                  f"{m['chord_exact_acc']['mean']:8.4f}")
        else:
            print(f"{label:28s} {'-':8s} "
                  f"{r['string_accuracy']['mean']:7.4f} "
                  f"{r['macro_f1']['mean']:7.4f} "
                  f"{r['conflict_rate']['mean']:6.3f} "
                  f"{r['chord_exact_acc']['mean']:8.4f}")

    # ---- Summary figure ----
    plot_summary(results, os.path.join(E3_DIR, "e3_summary.png"))


def plot_summary(results, out_path):
    """E3 汇总图: 每项消融的 acc/mF1 柱 + conflict 标注。"""
    rows = [
        ("A1 no context\n(MLP)", "A1_no_context_MLP", "-"),
        ("A2 no chord_size\n(trans)", "A2_no_chordsize", "trans"),
        ("A2 no chord_size\n(hard)", "A2_no_chordsize", "hard"),
        ("A3 no DP prior\n(Trans)", "A3_no_dp_prior", "-"),
        ("A4 learnable α\n(soft)", "A4_learnable_alpha", "soft_learned"),
        ("A4 learnable α\n(hard)", "A4_learnable_alpha", "hard"),
        ("Ref fixed α=0.25\n(soft)", "ref_fixed_alpha0.25_tau0.5", "-"),
        ("Full Trans+DP\n(hard)", "full_transdp_hard", "-"),
    ]
    labels = [r[0] for r in rows]
    accs, mf1s, confs = [], [], []
    for _, key, sub in rows:
        r = results[key]
        m = r[sub] if sub != "-" and sub in r else r
        accs.append(m["string_accuracy"]["mean"])
        mf1s.append(m["macro_f1"]["mean"])
        confs.append(m["conflict_rate"]["mean"])

    x = np.arange(len(labels))
    w = 0.35
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), height_ratios=[3, 1.5])

    bars1 = ax1.bar(x - w/2, accs, w, label="acc", color="#4a90d9", edgecolor="black", linewidth=0.5)
    bars2 = ax1.bar(x + w/2, mf1s, w, label="mF1", color="#e8804a", edgecolor="black", linewidth=0.5)
    ax1.set_ylabel("Score")
    ax1.set_title("S5.9 E3 Ablation Study (fold0 test, 60 tracks, player 00)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8, rotation=20, ha="right")
    ax1.legend(loc="lower right")
    ax1.set_ylim(0.55, 0.76)
    ax1.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars1, accs):
        ax1.text(bar.get_x() + bar.get_width()/2, v + 0.002, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=7)
    for bar, v in zip(bars2, mf1s):
        ax1.text(bar.get_x() + bar.get_width()/2, v + 0.002, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=7)

    colors = ["#d94a4a" if c > 0.05 else "#4ad97a" for c in confs]
    ax2.bar(x, confs, 0.6, color=colors, edgecolor="black", linewidth=0.5)
    ax2.set_ylabel("Conflict rate")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8, rotation=20, ha="right")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.grid(axis="y", alpha=0.3)
    for i, c in enumerate(confs):
        ax2.text(i, c + 0.005, f"{c:.3f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
