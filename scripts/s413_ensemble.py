"""S4.13b: 3-seed softmax 概率平均集成 (test, 全部 6 折留出玩家)。

STAGE4_PLAN §10 S4.13（已获确认的补充实验）：
  - 对每折 test tracks，3 个冻结 checkpoint 的 softmax 概率逐事件平均后 argmax，
    得到单一连贯事件级预测（区别于 E1 冻结行的"3 seed 指标平均/seed0 事件预测"）
  - 重算: per-track 全套指标 + 95% CI、池化混淆矩阵、逐弦 F1、等价把位 Δ 分解
    （遵守 R1-R3: label+contour_r 联读, contour 汇总用全精度）
  - E1 冻结行 (mlp_pred.json / mlp_metrics.json, seed-0 事件预测) 原样不动；
    本脚本产物隔离在 outputs/stage4/ensemble/，仅作佐证
  - 运行前强制 test 门禁 (frozen configs + freeze_audit PASS)
"""
import json
import os
import sys
from collections import Counter

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.data_io import load_player_split, load_tracks  # noqa: E402
from evaluation.evaluate_mlp import (  # noqa: E402
    FOLDS, SEEDS, check_test_gate, load_model, per_string_f1,
)
from evaluation.metrics import confusion_strings, macro_f1, string_accuracy  # noqa: E402
from evaluation.per_track import (  # noqa: E402
    METRICS, OPEN_PITCH, aggregate, fold_mean, track_metrics,
)
from evaluation.position_analysis import track_position_report  # noqa: E402
from features.event_features import featurize_events  # noqa: E402

OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage4", "ensemble")


@torch.no_grad()
def predict_ensemble(models, events, device):
    """3 模型 softmax 概率平均后 argmax; 输出 schema 同 evaluate_mlp.predict_track。"""
    feats = featurize_events(events)
    pitch = torch.from_numpy(feats["pitch_index"]).to(device)
    cont = torch.from_numpy(feats["continuous"]).to(device)
    probs = sum(torch.softmax(m(pitch, cont), dim=-1) for m in models) / len(models)
    pred_s = probs.argmax(dim=-1).cpu().tolist()
    return [{
        "event_idx": i, "chord_group": e["chord_group"], "pitch": e["pitch"],
        "true_string": e["string"], "pred_string": s,
        "pred_fret": e["pitch"] - OPEN_PITCH[s],
    } for i, (e, s) in enumerate(zip(events, pred_s))]


def contour_full(reports, key="contour_r"):
    rs = [r[key] for r in reports if r[key] is not None]
    srt = sorted(rs)
    n = len(srt)
    med = srt[n // 2] if n % 2 else (srt[n // 2 - 1] + srt[n // 2]) / 2
    return {"n": n, "median": round(med, 4), "mean": round(sum(rs) / n, 4),
            "frac_r_ge_0.8": round(sum(1 for x in rs if x >= 0.8) / n, 4),
            "frac_r_lt_0.3": round(sum(1 for x in rs if x < 0.3) / n, 4)}


def main():
    problems = check_test_gate()
    if problems:
        raise SystemExit("test 门禁未通过:\n  - " + "\n  - ".join(problems))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT_DIR, exist_ok=True)
    tracks = load_tracks()

    preds_all, tm_all, per_fold = {}, [], []
    for fold in FOLDS:
        tids = sorted(load_player_split(fold)["test"])
        models = [load_model(fold, s, device)[0] for s in SEEDS]
        for m in models:
            m.eval()
        fold_tm = []
        for tid in tids:
            preds = predict_ensemble(models, tracks[tid], device)
            preds_all[tid] = {"predictions": preds}
            fold_tm.append(track_metrics(preds))
        tm_all.extend(fold_tm)
        per_fold.append(fold_mean(fold_tm))
        print(f"fold {fold} test ({len(tids)} tracks): "
              f"acc {per_fold[-1]['string_accuracy']:.4f} mF1 {per_fold[-1]['macro_f1']:.4f}")

    tids = sorted(preds_all)
    # ---- 池化事件级混淆矩阵 / 逐弦 F1
    y_true = [p["true_string"] for t in tids for p in preds_all[t]["predictions"]]
    y_pred = [p["pred_string"] for t in tids for p in preds_all[t]["predictions"]]
    C = confusion_strings(y_true, y_pred)
    # ---- Δ 分解 (R1-R3)
    reports = []
    for t in tids:
        ps = [dict(p, true_fret=p["pitch"] - OPEN_PITCH[p["true_string"]])
              for p in preds_all[t]["predictions"]]
        reports.append(track_position_report(ps))
    label_dist = dict(Counter(r["label"] for r in reports))

    out = {
        "scope": "S4.13b 佐证实验 (非 E1 冻结行): 3-seed softmax 概率平均集成, test 360 tracks",
        "frozen_e1_row": "outputs/stage4/mlp_pred.json + mlp_metrics.json (seed0 事件预测) 保持不变",
        "method": "argmax(mean_seed softmax)",
        "aggregate": aggregate(tm_all),
        "per_fold_mean": per_fold,
        "pooled_event_string_accuracy": string_accuracy(C),
        "pooled_event_macro_f1": macro_f1(C),
        "per_string_f1": per_string_f1(C),
        "confusion_matrix": C.tolist(),
        "position": {
            "label_distribution": label_dist,
            "contour_r": contour_full(reports),
            "interpretation": "按 R1/R2: dominant_shift 标签须与 contour_r 联读, "
                              "Δf=±4/5 为定弦恒等式不作证据",
        },
    }
    pred_path = os.path.join(OUT_DIR, "mlp_pred_ensemble.json")
    met_path = os.path.join(OUT_DIR, "mlp_metrics_ensemble.json")
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(preds_all, f)
    with open(met_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\nsaved: {pred_path}\nsaved: {met_path}")
    print(f"集成 test: acc {out['aggregate']['string_accuracy']['mean']:.4f} "
          f"CI {out['aggregate']['string_accuracy']['ci95']}, "
          f"mF1 {out['aggregate']['macro_f1']['mean']:.4f}, "
          f"conflict {out['aggregate']['conflict_rate']['mean']:.4f}, "
          f"chord-exact {out['aggregate']['chord_exact_acc']['mean']:.4f}, "
          f"invalid {out['aggregate']['invalid_rate']['mean']:.4f}")
    print("position:", label_dist, out["position"]["contour_r"])


if __name__ == "__main__":
    main()
