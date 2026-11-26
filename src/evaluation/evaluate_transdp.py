"""S5.6: Transformer+DP 统一评测 (E1 对比表第 5 行) + Stage 5b test 门禁。

路线 (STAGE5_PLAN §4.5, S5.5 fold0 val 决策见 alpha_tau_grid.json):
  - hard (主, 进 E1 第 5 行): neuralized chord-aware DP
      一元代价 = -神经 log p; 转移代价原样复用 Stage 3 冻结权重;
      单射状态结构性保证 conflict=0; 不含 alpha/tau; 不叠加 log_p_dp (避免双重计数)
  - soft (同时完整报告): final = log_p_neural + alpha*log_p_dp
      alpha/tau 取自 S5.5 fold0 val 决策 (soft_best), 六折统一, 不逐折重选

神经 checkpoint 与 S5.4 纯 Transformer 完全相同 (每 fold 同 3 seed),
保证 Trans+DP vs Trans 的差异仅来自解码/先验, 可配对归因。

协议 (与 evaluate_transformer / evaluate_mlp 逐项一致):
  per-track 指标 -> fold 均值; 6 fold val/test 各覆盖 360 track 恰一次;
  每 track = 3 seed 平均; 池化 bootstrap 95% CI (seed=0, n=10000)。

test 门禁: --split test 要求
  1) frozen_config_transdp_fold{0..5}.yaml 全部存在
  2) outputs/stage5/transdp_freeze_audit.json 存在且 pass=true
  3) audit mtime >= 所有 config mtime

用法:
  cd src; python -m evaluation.evaluate_transdp --split val
  cd src; python -m evaluation.evaluate_transdp --split test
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
from baselines.dp_marginal import costs_to_log_p_dp  # noqa: E402
from baselines.neural_dp import neural_viterbi  # noqa: E402
from evaluation.per_track import (  # noqa: E402
    METRICS, aggregate, fold_mean, track_metrics,
)
from models.prior_fusion import soft_fuse  # noqa: E402
from models.transformer import TransformerClassifier  # noqa: E402

OUTPUT_STAGE3 = os.path.join(PROJECT_ROOT, "outputs", "stage3")
OUTPUT_STAGE5 = os.path.join(PROJECT_ROOT, "outputs", "stage5")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "stage5")
SEEDS = (0, 1, 2)
FOLDS = (0, 1, 2, 3, 4, 5)


# ---------------------------------------------------------------- 决策加载
def load_s55_decision() -> dict:
    """读 S5.5 fold0 val 决策 (alpha/tau/route 单一来源)。"""
    path = os.path.join(OUTPUT_STAGE5, "alpha_tau_grid.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"缺少 {path}, 先运行 scripts/s55_alpha_tau_grid.py")
    with open(path, encoding="utf-8") as f:
        dec = json.load(f)
    return dec


def load_dp_weights() -> dict:
    with open(os.path.join(OUTPUT_STAGE3, "dp_weights.json"), encoding="utf-8") as f:
        return json.load(f)["best_weights"]


def load_dp_prior_logp(tau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """从 dp_prior.npz 用 costs 重算指定 tau 的 log_p_dp。

    返回 (track_ids, event_idx, log_p_dp(N,6), legal_mask(N,6))。
    """
    data = np.load(os.path.join(OUTPUT_STAGE3, "dp_prior.npz"), allow_pickle=True)
    log_p = costs_to_log_p_dp(data["costs"], tau)
    return data["track_ids"], data["event_idx"], log_p, data["legal_mask"]


# ---------------------------------------------------------------- 门禁
def check_test_gate() -> list[str]:
    problems: list[str] = []
    cfg_paths = [os.path.join(OUTPUT_STAGE5, f"frozen_config_transdp_fold{k}.yaml")
                 for k in FOLDS]
    missing = [p for p in cfg_paths if not os.path.exists(p)]
    if missing:
        problems.append(f"缺少 Trans+DP 冻结配置: {missing}")
        return problems
    audit_path = os.path.join(OUTPUT_STAGE5, "transdp_freeze_audit.json")
    if not os.path.exists(audit_path):
        problems.append("缺少 transdp_freeze_audit.json "
                        "(先运行 scripts/audit_stage5_transdp_freeze.py)")
        return problems
    with open(audit_path, encoding="utf-8") as f:
        audit = json.load(f)
    if not audit.get("pass"):
        problems.append(f"transdp_freeze_audit.json pass != true: {audit.get('failures')}")
    if os.path.getmtime(audit_path) < max(os.path.getmtime(p) for p in cfg_paths):
        problems.append("transdp_freeze_audit.json 早于最新 frozen_config (审计过期)")
    return problems


# ---------------------------------------------------------------- 预测
def load_model(fold: int, seed: int, device: str) -> TransformerClassifier:
    path = os.path.join(CHECKPOINT_DIR, f"trans_fold{fold}_seed{seed}.pt")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TransformerClassifier().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


@torch.no_grad()
def neural_log_prob_track(model: TransformerClassifier, events: list[dict],
                          device: str) -> np.ndarray:
    """单 track 逐事件神经 log 概率 (与 S5.5 同口径: 重叠窗概率合并后 log)。"""
    from models.prior_fusion import compute_neural_log_prob
    return compute_neural_log_prob(model, events, device)


def track_prior_rows(tid_arr, eidx_arr, log_p_all, legal_all,
                     track_id: str, n_events: int) -> tuple[np.ndarray, np.ndarray]:
    sel = np.where(tid_arr == track_id)[0]
    sel = sel[np.argsort(eidx_arr[sel])]
    if len(sel) != n_events:
        raise ValueError(f"track {track_id}: prior {len(sel)} != events {n_events}")
    return log_p_all[sel], legal_all[sel]


def predict_hard(log_p_neural, events, w) -> list[dict]:
    return neural_viterbi(events, log_p_neural, w)


def predict_soft(log_p_neural, log_p_dp, legal, alpha, events) -> list[dict]:
    from evaluation.per_track import OPEN_PITCH
    fused = soft_fuse(log_p_neural, log_p_dp, alpha, legal)
    pred_s = fused.argmax(axis=-1)
    return [{
        "event_idx": i,
        "chord_group": e["chord_group"],
        "pitch": e["pitch"],
        "true_string": e["string"],
        "pred_string": int(s),
        "pred_fret": int(e["pitch"] - OPEN_PITCH[s]),
    } for i, (e, s) in enumerate(zip(events, pred_s))]


def seed_mean(per_seed: list[dict]) -> dict:
    return {m: (float(np.mean(vals)) if (vals := [sd[m] for sd in per_seed
                                                 if sd[m] is not None]) else None)
            for m in METRICS}


def collect(split: str, device: str, dec: dict, w: dict):
    """池化 per-track (hard 主, soft 副) + seed0 hard 预测 + per-fold 均值。"""
    tracks = load_tracks()
    soft_alpha = dec["soft_best"]["alpha"]
    soft_tau = dec["soft_best"]["tau"]
    tid_arr, eidx_arr, log_p_dp_all, legal_all = load_dp_prior_logp(soft_tau)

    pooled_hard, pooled_soft, per_fold_hard, per_fold_soft = [], [], [], []
    preds_hard_seed0: dict[str, list[dict]] = {}
    for fold in FOLDS:
        sp = load_player_split(fold)
        tids = sorted(sp[split])
        per_seed_hard = {tid: [] for tid in tids}
        per_seed_soft = {tid: [] for tid in tids}
        for seed in SEEDS:
            model = load_model(fold, seed, device)
            for tid in tids:
                events = tracks[tid]
                log_p_neural = neural_log_prob_track(model, events, device)
                log_p_dp, legal = track_prior_rows(
                    tid_arr, eidx_arr, log_p_dp_all, legal_all, tid, len(events))
                ph = predict_hard(log_p_neural, events, w)
                ps = predict_soft(log_p_neural, log_p_dp, legal, soft_alpha, events)
                if seed == 0:
                    preds_hard_seed0[tid] = ph
                per_seed_hard[tid].append(track_metrics(ph))
                per_seed_soft[tid].append(track_metrics(ps))
        tm_h = [seed_mean(per_seed_hard[tid]) for tid in tids]
        tm_s = [seed_mean(per_seed_soft[tid]) for tid in tids]
        pooled_hard.extend(tm_h)
        pooled_soft.extend(tm_s)
        per_fold_hard.append(fold_mean(tm_h))
        per_fold_soft.append(fold_mean(tm_s))
        print(f"  fold {fold} ({split}) hard: acc {per_fold_hard[-1]['string_accuracy']:.4f} "
              f"mF1 {per_fold_hard[-1]['macro_f1']:.4f} "
              f"conflict {per_fold_hard[-1]['conflict_rate']:.4f} | "
              f"soft: acc {per_fold_soft[-1]['string_accuracy']:.4f} "
              f"mF1 {per_fold_soft[-1]['macro_f1']:.4f} "
              f"conflict {per_fold_soft[-1]['conflict_rate']:.4f}")
    return (pooled_hard, pooled_soft, per_fold_hard, per_fold_soft,
            preds_hard_seed0, soft_alpha, soft_tau)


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


def run(split: str, device: str) -> None:
    dec = load_s55_decision()
    w = load_dp_weights()
    print(f"[{split}] Trans+DP 评测: 主路线={dec['chosen_route']} "
          f"(soft 副报告 alpha={dec['soft_best']['alpha']} tau={dec['soft_best']['tau']})")
    print(f"DP 权重: {w}")

    (pooled_hard, pooled_soft, per_fold_hard, per_fold_soft,
     preds_seed0, soft_alpha, soft_tau) = collect(split, device, dec, w)
    tracks = load_tracks()
    tids_all = sorted(tracks)

    def build_result(route, pooled, per_fold):
        agg = aggregate(pooled)
        for m in METRICS:
            vv = [x[m] for x in per_fold if x[m] is not None]
            agg[m]["fold_mean"] = float(np.mean(vv))
            agg[m]["fold_std"] = float(np.std(vv))
        return {"aggregate": agg, "per_fold": per_fold}

    result = {
        "split": split,
        "method": "transformer+dp",
        "chosen_route": dec["chosen_route"],
        "decision_source": "outputs/stage5/alpha_tau_grid.json (S5.5 fold0 val, 六折统一)",
        "dp_weights": w,
        "soft_alpha": soft_alpha,
        "soft_tau": soft_tau,
        "protocol": "hard=neuralized chord-aware DP (一元=-神经log p, Stage3 冻结转移权重, "
                    "conflict=0 结构保证, 不叠加 log_p_dp); soft=log_p_neural+alpha*log_p_dp; "
                    "per-track 3-seed 均值; 6-fold mean±std; bootstrap 95% CI (seed=0)",
        "hard": build_result("hard", pooled_hard, per_fold_hard),
        "soft": build_result("soft", pooled_soft, per_fold_soft),
    }

    # seed0 hard 预测的混淆矩阵 / 逐弦 F1 (E1 第 5 行主预测)
    C = np.zeros((6, 6), dtype=np.int64)
    for tid in tids_all:
        for p in preds_seed0[tid]:
            C[p["true_string"], p["pred_string"]] += 1
    result["confusion_matrix_hard_seed0"] = C.tolist()
    result["per_string_f1_hard_seed0"] = per_string_f1(C)

    os.makedirs(OUTPUT_STAGE5, exist_ok=True)
    suffix = "" if split == "test" else "_val"
    pred_path = os.path.join(OUTPUT_STAGE5, f"transdp_pred{suffix}.json")
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump({tid: {"method": "transdp_hard_seed0", "predictions": preds_seed0[tid]}
                   for tid in tids_all}, f)
    metrics_path = os.path.join(OUTPUT_STAGE5, f"transdp_metrics{suffix}.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"saved: {pred_path}\nsaved: {metrics_path}")

    for route in ("hard", "soft"):
        a = result[route]["aggregate"]
        print(f"[{split}] Trans+DP {route}: acc {a['string_accuracy']['mean']:.4f} "
              f"[{a['string_accuracy']['ci95'][0]:.4f}, {a['string_accuracy']['ci95'][1]:.4f}]  "
              f"mF1 {a['macro_f1']['mean']:.4f} "
              f"[{a['macro_f1']['ci95'][0]:.4f}, {a['macro_f1']['ci95'][1]:.4f}]  "
              f"conflict {a['conflict_rate']['mean']:.4f}  "
              f"chord_exact {a['chord_exact_acc']['mean']:.4f}  "
              f"shift {a['mean_hand_shift']['mean']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="S5.6 Transformer+DP 统一评测")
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
        print("test 门禁通过 (6 个 transdp frozen config + freeze_audit PASS)\n")
    run(args.split, args.device)


if __name__ == "__main__":
    main()
