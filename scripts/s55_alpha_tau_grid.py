"""S5.5: fold0 val 先验融合决策（soft alpha×tau 网格 + hard 解码）。

STAGE5_PLAN §4.5:
  (A) soft 融合: final_logits = neural_logits + alpha * log_p_dp
      alpha 网格 {0.1, 0.25, 0.5, 1.0, 2.0}, tau 网格 {0.5, 1.0, 2.0}
      在 fold0 val、用 S5.4 冻结 checkpoint 扫描（不重新训练）
      按 val macro-F1 选最优；同时记录 conflict/chord-exact（防偷换标准）
  (B) hard 解码 (neuralized DP): 用神经 logits 作一元代价, 复用 Stage 3
      transition_cost_matrix + viterbi, conflict=0 结构保证
      不加 alpha·log_p_dp（min-marginal 已含转移代价, 叠加=双重计数）

预注册选择规则:
  val mF1 高者进 E1 第 5 行；差值 ±0.002 内则选 hard（可演奏性保证）
  无论谁进 E1, 两条路线的全部数字都报告

DP 先验来源: outputs/stage3/dp_prior.npz (冻结, 逐事件 C_i(s) + log_p_dp)
  - 用 build_track_prior 运行时重算首次断言与 npz 一致（防两套先验漂移）
  - tau 网格重算用 npz 中的 costs (任何 tau 都可重算, 不需重跑 forward-backward)

用法: python scripts/s55_alpha_tau_grid.py
输出: outputs/stage5/alpha_tau_grid.json + 控制台决策表
"""
import json
import os
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.data_io import load_player_split, load_tracks  # noqa: E402
from baselines.chord_dp import DEFAULT_WEIGHTS  # noqa: E402
from baselines.dp_marginal import build_track_prior, costs_to_log_p_dp  # noqa: E402
from baselines.neural_dp import predict_with_hard_fusion  # noqa: E402
from evaluation.metrics import confusion_strings, macro_f1, string_accuracy  # noqa: E402
from evaluation.per_track import track_metrics, OPEN_PITCH  # noqa: E402
from models.prior_fusion import (  # noqa: E402
    predict_with_soft_fusion, load_dp_prior_for_track,
)

OUTPUT_STAGE3 = os.path.join(PROJECT_ROOT, "outputs", "stage3")
OUTPUT_STAGE5 = os.path.join(PROJECT_ROOT, "outputs", "stage5")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "stage5")
FOLD = 0
SEED = 0  # 用 seed0 的 fold0 checkpoint（E1 第 4 行的 frozen seed0 预测同口径）
ALPHA_GRID = [0.1, 0.25, 0.5, 1.0, 2.0]
TAU_GRID = [0.5, 1.0, 2.0]
HARD_TAU_DEFAULT = 1.0  # hard 路线不扫 tau（一元用神经 log p, tau 不参与）


def load_dp_prior() -> dict:
    """加载 Stage 3 dp_prior.npz, 返回含 track_ids/event_idx/log_p_dp/legal_mask/costs 的 dict。"""
    path = os.path.join(OUTPUT_STAGE3, "dp_prior.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"缺少 {path}, 先运行 scripts/run_dp_prior.py")
    data = np.load(path, allow_pickle=True)
    return {
        "track_ids": data["track_ids"],
        "event_idx": data["event_idx"],
        "costs": data["costs"],
        "log_p_dp": data["log_p_dp"],
        "legal_mask": data["legal_mask"],
        "tau": float(data["tau"]),
        "weights_json": str(data["weights_json"]),
    }


def assert_dp_prior_consistency(dp_prior: dict, w: dict) -> None:
    """首次运行时逐事件断言 log_p_dp 与 build_track_prior 一致（防两套先验漂移）。

    抽 3 个 track 验证（全量太慢）；用 npz 的 tau 重算。
    """
    tracks = load_tracks()
    tids = sorted(tracks)
    sample_tids = [tids[0], tids[len(tids) // 2], tids[-1]]
    tau = dp_prior["tau"]
    n_checked = 0
    for tid in sample_tids:
        events = tracks[tid]
        prior = build_track_prior(events, w, tau)
        log_p_npz, _ = load_dp_prior_for_track(dp_prior, tid, events)
        # 逐事件对比（允许浮点误差）；只比合法弦（非法 -inf 双方一致）
        legal = np.isfinite(prior["log_p_dp"]) & np.isfinite(log_p_npz)
        diff = np.abs(prior["log_p_dp"][legal] - log_p_npz[legal])
        max_diff = float(diff.max()) if diff.size else 0.0
        # 非法弦集合应一致
        illegal_match = (np.isfinite(prior["log_p_dp"]) == np.isfinite(log_p_npz)).all()
        if max_diff > 1e-6 or not illegal_match:
            raise AssertionError(
                f"track {tid}: log_p_dp 与 npz 不一致 "
                f"(max diff {max_diff:.2e}, illegal match {illegal_match})"
            )
        n_checked += len(events)
    print(f"  先验一致性自检 PASS: 抽样 {len(sample_tids)} track / {n_checked} 事件, "
          f"max diff < 1e-6 (tau={tau})")


def recompute_log_p_dp(dp_prior: dict, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """用 npz 中的 costs 重算任意 tau 的 log_p_dp（不需重跑 forward-backward）。"""
    costs = dp_prior["costs"]
    log_p = costs_to_log_p_dp(costs, tau)
    legal = dp_prior["legal_mask"]
    return log_p, legal


def load_model(fold: int, seed: int, device: str):
    from models.transformer import TransformerClassifier
    path = os.path.join(CHECKPOINT_DIR, f"trans_fold{fold}_seed{seed}.pt")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TransformerClassifier().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def evaluate_soft(model, tracks, tids, dp_prior, alpha, tau, w, device):
    """soft 融合 val 评估（per-track mF1 + acc + conflict + chord_exact）。"""
    # 用指定 tau 重算 log_p_dp（npz 存的是 tau=1.0 的版本）
    log_p_dp_all, legal_all = recompute_log_p_dp(dp_prior, tau)
    # 构造按 (track_id, event_idx) 索引的字典
    tid_arr = dp_prior["track_ids"]
    eidx_arr = dp_prior["event_idx"]

    all_preds, all_labels = [], []
    per_track_metrics = []
    for tid in tids:
        events = tracks[tid]
        # 提取该 track 的 log_p_dp 和 legal_mask（按 event_idx 排序）
        sel = np.where(tid_arr == tid)[0]
        sel = sel[np.argsort(eidx_arr[sel])]
        log_p = log_p_dp_all[sel]
        legal = legal_all[sel]
        preds = predict_with_soft_fusion(model, events, log_p, legal, alpha, device)
        labels = [e["string"] for e in events]
        all_preds.extend(p["pred_string"] for p in preds)
        all_labels.extend(labels)
        per_track_metrics.append(track_metrics(preds))

    # 全局 acc/mF1（逐事件）
    C = confusion_strings(all_labels, all_preds)
    acc = string_accuracy(C)
    f1 = macro_f1(C)
    # per-track 均值（与 evaluate_transformer 同口径）
    tm_mean = {m: float(np.mean([t[m] for t in per_track_metrics if t[m] is not None]))
               for m in ["chord_exact_acc", "conflict_rate", "mean_hand_shift"]}
    return {
        "val_acc": acc, "val_macro_f1": f1,
        "val_chord_exact_acc": tm_mean["chord_exact_acc"],
        "val_conflict_rate": tm_mean["conflict_rate"],
        "val_mean_hand_shift": tm_mean["mean_hand_shift"],
    }


def evaluate_hard(model, tracks, tids, w, device):
    """hard 解码 val 评估。"""
    all_preds, all_labels = [], []
    per_track_metrics = []
    for tid in tids:
        events = tracks[tid]
        preds = predict_with_hard_fusion(model, events, w, device)
        all_preds.extend(p["pred_string"] for p in preds)
        all_labels.extend(e["string"] for e in events)
        per_track_metrics.append(track_metrics(preds))
    C = confusion_strings(all_labels, all_preds)
    acc = string_accuracy(C)
    f1 = macro_f1(C)
    tm_mean = {m: float(np.mean([t[m] for t in per_track_metrics if t[m] is not None]))
               for m in ["chord_exact_acc", "conflict_rate", "mean_hand_shift"]}
    return {
        "val_acc": acc, "val_macro_f1": f1,
        "val_chord_exact_acc": tm_mean["chord_exact_acc"],
        "val_conflict_rate": tm_mean["conflict_rate"],
        "val_mean_hand_shift": tm_mean["mean_hand_shift"],
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device = {device}")

    # 加载 Stage 3 冻结权重
    with open(os.path.join(OUTPUT_STAGE3, "dp_weights.json"), encoding="utf-8") as f:
        w = json.load(f)["best_weights"]
    print(f"Stage 3 冻结权重: {w}")

    dp_prior = load_dp_prior()
    print(f"dp_prior.npz: {len(dp_prior['track_ids'])} 事件, tau={dp_prior['tau']}")
    assert_dp_prior_consistency(dp_prior, w)

    # fold0 val 数据
    split = load_player_split(FOLD)
    tracks = load_tracks()
    val_tids = sorted(split["val"])
    print(f"fold {FOLD} val: {len(val_tids)} tracks (player {split['val_player']})")

    # 加载 S5.4 冻结 checkpoint (seed 0)
    model, ckpt = load_model(FOLD, SEED, device)
    print(f"checkpoint: trans_fold{FOLD}_seed{SEED}.pt "
          f"(best_epoch {ckpt['best_epoch']}, val mF1 {ckpt['val_metrics']['val_macro_f1']:.4f})")

    # === 基线: alpha=0 (纯 Transformer, 用 soft_fuse 路径重算, 验证与 S5.4 一致) ===
    print("\n=== 基线: alpha=0 (纯 Transformer, soft 路径) ===")
    t0 = time.time()
    baseline = evaluate_soft(model, tracks, val_tids, dp_prior, alpha=0.0,
                            tau=HARD_TAU_DEFAULT, w=w, device=device)
    print(f"  acc {baseline['val_acc']:.4f}  mF1 {baseline['val_macro_f1']:.4f}  "
          f"conflict {baseline['val_conflict_rate']:.4f}  "
          f"chord_exact {baseline['val_chord_exact_acc']:.4f}  "
          f"shift {baseline['val_mean_hand_shift']:.3f}  ({time.time()-t0:.0f}s)")

    # === (A) soft 融合: alpha × tau 网格 ===
    print("\n=== (A) soft 融合 alpha × tau 网格 ===")
    soft_results = []
    for tau in TAU_GRID:
        for alpha in ALPHA_GRID:
            t0 = time.time()
            r = evaluate_soft(model, tracks, val_tids, dp_prior,
                              alpha=alpha, tau=tau, w=w, device=device)
            r["alpha"] = alpha
            r["tau"] = tau
            r["route"] = "soft"
            soft_results.append(r)
            print(f"  alpha={alpha:<4} tau={tau:<3}  acc {r['val_acc']:.4f}  "
                  f"mF1 {r['val_macro_f1']:.4f}  conflict {r['val_conflict_rate']:.4f}  "
                  f"chord_exact {r['val_chord_exact_acc']:.4f}  "
                  f"shift {r['val_mean_hand_shift']:.3f}  ({time.time()-t0:.0f}s)")

    # === (B) hard 解码 (neuralized DP) ===
    print("\n=== (B) hard 解码 (neuralized DP, 无 alpha/tau) ===")
    t0 = time.time()
    hard = evaluate_hard(model, tracks, val_tids, w, device)
    hard["alpha"] = None
    hard["tau"] = None
    hard["route"] = "hard"
    print(f"  hard           acc {hard['val_acc']:.4f}  mF1 {hard['val_macro_f1']:.4f}  "
          f"conflict {hard['val_conflict_rate']:.4f}  "
          f"chord_exact {hard['val_chord_exact_acc']:.4f}  "
          f"shift {hard['val_mean_hand_shift']:.3f}  ({time.time()-t0:.0f}s)")

    # === 决策 ===
    all_results = [{"alpha": 0.0, "tau": HARD_TAU_DEFAULT, "route": "baseline",
                    **baseline}] + soft_results + [hard]
    # 找 soft 最优
    soft_best = max(soft_results, key=lambda r: r["val_macro_f1"])
    # soft vs hard
    diff = soft_best["val_macro_f1"] - hard["val_macro_f1"]
    if diff > 0.002:
        chosen = soft_best
        chosen_route = "soft"
        reason = f"soft mF1 {soft_best['val_macro_f1']:.4f} > hard {hard['val_macro_f1']:.4f} " \
                 f"(差 +{diff:.4f} > 0.002)"
    elif diff < -0.002:
        chosen = hard
        chosen_route = "hard"
        reason = f"hard mF1 {hard['val_macro_f1']:.4f} > soft {soft_best['val_macro_f1']:.4f} " \
                 f"(差 {diff:.4f} < -0.002)"
    else:
        chosen = hard
        chosen_route = "hard"
        reason = f"soft mF1 {soft_best['val_macro_f1']:.4f} vs hard {hard['val_macro_f1']:.4f} " \
                 f"差 {diff:+.4f} 在 ±0.002 内, 选 hard (可演奏性保证)"

    print("\n=== 决策 ===")
    print(f"  soft 最优: alpha={soft_best['alpha']} tau={soft_best['tau']} "
          f"mF1 {soft_best['val_macro_f1']:.4f} conflict {soft_best['val_conflict_rate']:.4f}")
    print(f"  hard:      mF1 {hard['val_macro_f1']:.4f} conflict {hard['val_conflict_rate']:.4f}")
    print(f"  选择: {chosen_route} ({reason})")
    print(f"  baseline (alpha=0): mF1 {baseline['val_macro_f1']:.4f} "
          f"conflict {baseline['val_conflict_rate']:.4f}")

    out = {
        "fold": FOLD, "seed": SEED,
        "checkpoint": f"trans_fold{FOLD}_seed{SEED}.pt",
        "dp_prior_source": "outputs/stage3/dp_prior.npz",
        "dp_weights": w,
        "dp_tau_frozen": dp_prior["tau"],
        "alpha_grid": ALPHA_GRID, "tau_grid": TAU_GRID,
        "baseline_alpha0": baseline,
        "soft_results": soft_results,
        "hard_result": hard,
        "soft_best": soft_best,
        "chosen_route": chosen_route,
        "chosen_config": chosen,
        "decision_reason": reason,
        "protocol": "val macro-F1 选最优; 差 ±0.002 内选 hard (可演奏性保证); "
                     "soft 不加 alpha·log_p_dp 之外的项; hard 不加 log_p_dp (避免双重计数)",
    }
    out_path = os.path.join(OUTPUT_STAGE5, "alpha_tau_grid.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nsaved: {out_path}")


if __name__ == "__main__":
    main()
