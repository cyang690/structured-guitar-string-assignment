"""S5.10 E4 先验干预：测试时替换先验，验证 H4（模型确实使用先验）。

两条路线 × 多先验条件:
  Soft fusion (alpha=0.25, tau=0.5, 纯 Trans ckpt):
    扰动 log_p_dp —— normal / shuffled / random / noisy(σ=1,2) / zero
  Hard decoding (Trans+DP, Stage 3 权重):
    扰动转移权重 —— normal / shuffled / random / noisy(σ=0.5) / zero

优化: 每 track 预计算一次 neural log prob, 所有条件复用。
6 fold × seed0, 每条件评 fold test (60 tracks)。
判据: normal 显著优于退化条件 → 支持先验利用; 不敏感 → 照报"忽略先验"。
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
from baselines.neural_dp import neural_viterbi  # noqa: E402
from baselines.dp_marginal import costs_to_log_p_dp  # noqa: E402
from evaluation.per_track import track_metrics, OPEN_PITCH  # noqa: E402
from models.transformer import TransformerClassifier  # noqa: E402
from models.prior_fusion import (  # noqa: E402
    compute_neural_log_prob, soft_fuse, load_dp_prior_for_track,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

S3 = os.path.join(PROJECT_ROOT, "outputs", "stage3")
S5 = os.path.join(PROJECT_ROOT, "outputs", "stage5")
CKPT = os.path.join(PROJECT_ROOT, "checkpoints", "stage5")
OUT = os.path.join(S5, "e4")

ALPHA = 0.25
TAU = 0.5
SEED = 0
RNG = np.random.RandomState(42)

SOFT_CONDITIONS = ["normal", "shuffled", "random", "noisy_1.0", "noisy_2.0", "zero"]
HARD_CONDITIONS = ["normal", "shuffled", "random", "noisy_0.5", "zero"]


# ─── 先验扰动 ───

def perturb_log_p_dp(log_p, legal, condition):
    N = len(log_p)
    if condition == "normal":
        return log_p.copy(), legal.copy()
    if condition == "shuffled":
        perm = RNG.permutation(N)
        return log_p[perm], legal[perm]
    if condition == "random":
        out = np.full_like(log_p, -np.inf)
        for i in range(N):
            n = legal[i].sum()
            if n > 0:
                out[i, legal[i]] = np.log(1.0 / n)
        return out, legal.copy()
    if condition.startswith("noisy_"):
        sigma = float(condition.split("_")[1])
        noise = RNG.normal(0, sigma, size=log_p.shape)
        out = np.where(legal, log_p + noise, -np.inf)
        for i in range(N):
            if legal[i].any():
                vals = out[i, legal[i]]
                vals = vals - vals.max()
                out[i, legal[i]] = vals - np.log(np.sum(np.exp(vals)))
        return out, legal.copy()
    if condition == "zero":
        return np.zeros_like(log_p), legal.copy()
    raise ValueError(condition)


def load_best_weights():
    with open(os.path.join(S3, "dp_weights.json"), encoding="utf-8") as f:
        return json.load(f)["best_weights"]


def perturb_weights(w, condition):
    if condition == "normal":
        return dict(w)
    cost_keys = ["w_move", "w_span", "w_high", "w_open", "w_jump", "w_string"]
    vals = [w[k] for k in cost_keys]
    if condition == "shuffled":
        perm = RNG.permutation(len(cost_keys))
        out = dict(w)
        for k, v in zip(cost_keys, [vals[i] for i in perm]):
            out[k] = v
        return out
    if condition == "random":
        out = dict(w)
        for k in cost_keys:
            out[k] = float(RNG.uniform(0, 2.0))
        return out
    if condition.startswith("noisy_"):
        sigma = float(condition.split("_")[1])
        out = dict(w)
        for k in cost_keys:
            out[k] = float(w[k] + RNG.normal(0, sigma))
        return out
    if condition == "zero":
        out = dict(w)
        for k in cost_keys:
            out[k] = 0.0
        return out
    raise ValueError(condition)


# ─── 评测 ───

def eval_preds(preds_by_tid, tids):
    tms = [track_metrics(preds_by_tid[t]) for t in tids]
    agg = {}
    for m in ["string_accuracy", "macro_f1", "chord_exact_acc", "conflict_rate",
              "span_violation_rate", "mean_hand_shift"]:
        vals = [x[m] for x in tms if x[m] is not None]
        agg[m] = {"mean": float(np.mean(vals)) if vals else None, "n": len(vals)}
    return agg


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TransformerClassifier().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def make_preds_from_argmax(events, preds_idx):
    return [{"event_idx": i, "chord_group": e["chord_group"], "pitch": e["pitch"],
             "true_string": e["string"], "pred_string": int(s),
             "pred_fret": int(e["pitch"] - OPEN_PITCH[s])}
            for i, (e, s) in enumerate(zip(events, preds_idx))]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tracks = load_tracks()

    # 加载 DP prior (tau=0.5 重算)
    print("loading dp_prior.npz and recomputing with tau=0.5 ...")
    prior_npz = np.load(os.path.join(S3, "dp_prior.npz"), allow_pickle=True)
    dp_prior = {
        "track_ids": prior_npz["track_ids"],
        "event_idx": prior_npz["event_idx"],
        "costs": prior_npz["costs"],
        "log_p_dp": costs_to_log_p_dp(prior_npz["costs"], TAU),
        "legal_mask": prior_npz["legal_mask"],
        "tau": TAU,
    }
    best_w = load_best_weights()
    print(f"  best_w: {best_w}")

    all_results = {"soft": {}, "hard": {}}

    for fold in range(6):
        split = load_player_split(fold)
        test_tids = sorted(split["test"])
        print(f"\n=== Fold {fold} (player {split['test_player']}, {len(test_tids)} tracks) ===")

        model = load_model(os.path.join(CKPT, f"trans_fold{fold}_seed{SEED}.pt"), device)

        # 预计算每 track 的 neural log prob + DP prior
        cache = {}
        with torch.no_grad():
            for tid in test_tids:
                events = tracks[tid]
                log_p_neural = compute_neural_log_prob(model, events, device)
                log_p_dp, legal = load_dp_prior_for_track(dp_prior, tid, events)
                cache[tid] = {"events": events, "log_p_neural": log_p_neural,
                              "log_p_dp": log_p_dp, "legal": legal}

        # --- Soft fusion 路线 ---
        for cond in SOFT_CONDITIONS:
            preds_by_tid = {}
            for tid in test_tids:
                c = cache[tid]
                lp_p, legal_p = perturb_log_p_dp(c["log_p_dp"], c["legal"], cond)
                fused = soft_fuse(c["log_p_neural"], lp_p, ALPHA, legal_p)
                preds_idx = fused.argmax(axis=-1)
                preds_by_tid[tid] = make_preds_from_argmax(c["events"], preds_idx)
            agg = eval_preds(preds_by_tid, test_tids)
            all_results["soft"][f"fold{fold}_{cond}"] = agg
            print(f"  soft {cond:12s}  acc {agg['string_accuracy']['mean']:.4f}  "
                  f"mF1 {agg['macro_f1']['mean']:.4f}  conf {agg['conflict_rate']['mean']:.3f}")

        # --- Hard decoding 路线 ---
        for cond in HARD_CONDITIONS:
            preds_by_tid = {}
            for tid in test_tids:
                c = cache[tid]
                w_p = perturb_weights(best_w, cond)
                preds = neural_viterbi(c["events"], c["log_p_neural"], w_p)
                preds_by_tid[tid] = preds
            agg = eval_preds(preds_by_tid, test_tids)
            all_results["hard"][f"fold{fold}_{cond}"] = agg
            print(f"  hard {cond:12s}  acc {agg['string_accuracy']['mean']:.4f}  "
                  f"mF1 {agg['macro_f1']['mean']:.4f}  conf {agg['conflict_rate']['mean']:.3f}  "
                  f"c-exact {agg['chord_exact_acc']['mean']:.4f}")

    # ─── 6 fold 聚合 ───
    summary = {"soft": {}, "hard": {}}
    for route, conds in [("soft", SOFT_CONDITIONS), ("hard", HARD_CONDITIONS)]:
        for cond in conds:
            fv = {m: [] for m in ["string_accuracy", "macro_f1", "chord_exact_acc",
                                  "conflict_rate", "span_violation_rate", "mean_hand_shift"]}
            for fold in range(6):
                r = all_results[route][f"fold{fold}_{cond}"]
                for m in fv:
                    if r[m]["mean"] is not None:
                        fv[m].append(r[m]["mean"])
            summary[route][cond] = {
                m: {"mean": float(np.mean(v)) if v else None,
                    "std": float(np.std(v)) if v else None, "n": len(v)}
                for m, v in fv.items()}

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "e4_results.json"), "w", encoding="utf-8") as f:
        json.dump({"per_fold": all_results, "summary": summary, "config": {
            "alpha": ALPHA, "tau": TAU, "seed": SEED,
            "soft_conditions": SOFT_CONDITIONS,
            "hard_conditions": HARD_CONDITIONS,
        }}, f, ensure_ascii=False, indent=2)
    print(f"\nsaved: {os.path.join(OUT, 'e4_results.json')}")

    # ─── 汇总表 ───
    print(f"\n{'='*90}")
    print("6-fold summary (mean ± std)")
    for route, conds in [("soft", SOFT_CONDITIONS), ("hard", HARD_CONDITIONS)]:
        header = f"SOFT fusion (α={ALPHA}, τ={TAU})" if route == "soft" else "HARD decoding"
        print(f"\n[{header}]")
        print(f"{'condition':14s} {'acc':>14s} {'mF1':>14s} {'conflict':>14s} {'chord-exact':>14s}")
        print("-" * 72)
        for cond in conds:
            s = summary[route][cond]
            def fmt(m):
                if s[m]["mean"] is None:
                    return "    N/A    "
                return f"{s[m]['mean']:.4f}±{s[m]['std']:.4f}"
            print(f"{cond:14s} {fmt('string_accuracy'):>14s} {fmt('macro_f1'):>14s} "
                  f"{fmt('conflict_rate'):>14s} {fmt('chord_exact_acc'):>14s}")

    # ─── Δ vs normal ───
    print(f"\n{'='*60}")
    print("Δ vs normal (positive = degradation)")
    for route, conds in [("soft", SOFT_CONDITIONS), ("hard", HARD_CONDITIONS)]:
        print(f"\n[{route.upper()}]")
        n = summary[route]["normal"]
        for cond in conds:
            if cond == "normal":
                continue
            c = summary[route][cond]
            d_acc = (n["string_accuracy"]["mean"] - c["string_accuracy"]["mean"]) * 100
            d_f1 = (n["macro_f1"]["mean"] - c["macro_f1"]["mean"]) * 100
            print(f"  {cond:12s}  Δacc {d_acc:+.2f}pt  ΔmF1 {d_f1:+.2f}pt")

    plot_intervention(summary, os.path.join(OUT, "e4_intervention.png"))
    print(f"\nsaved: {os.path.join(OUT, 'e4_intervention.png')}")


def plot_intervention(summary, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax_idx, (route, conds, title) in enumerate([
        ("soft", SOFT_CONDITIONS, f"Soft fusion (α={ALPHA}, τ={TAU})"),
        ("hard", HARD_CONDITIONS, "Hard decoding (Trans+DP)"),
    ]):
        ax = axes[0, ax_idx]
        accs, f1s, ea, ef = [], [], [], []
        for cond in conds:
            s = summary[route][cond]
            accs.append(s["string_accuracy"]["mean"])
            f1s.append(s["macro_f1"]["mean"])
            ea.append(s["string_accuracy"]["std"])
            ef.append(s["macro_f1"]["std"])
        x = np.arange(len(conds))
        ax.errorbar(x, accs, yerr=ea, marker="o", label="acc", color="#4a90d9", capsize=3, linewidth=2)
        ax.errorbar(x, f1s, yerr=ef, marker="s", label="mF1", color="#e8804a", capsize=3, linewidth=2)
        ax.set_xticks(x)
        ax.set_xticklabels(conds, rotation=25, ha="right", fontsize=9)
        ax.set_ylabel("Score")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.3)
        ax.axhline(accs[0], color="#4a90d9", ls="--", alpha=0.3)
        ax.axhline(f1s[0], color="#e8804a", ls="--", alpha=0.3)

        ax2 = axes[1, ax_idx]
        confs = [summary[route][c]["conflict_rate"]["mean"] for c in conds]
        colors = ["#4ad97a" if c < 0.05 else "#d94a4a" for c in confs]
        ax2.bar(x, confs, 0.5, color=colors, edgecolor="black", linewidth=0.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels(conds, rotation=25, ha="right", fontsize=9)
        ax2.set_ylabel("Conflict rate")
        ax2.set_title(f"Conflict rate ({route})")
        ax2.grid(axis="y", alpha=0.3)
        for i, c in enumerate(confs):
            ax2.text(i, c + 0.005, f"{c:.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
