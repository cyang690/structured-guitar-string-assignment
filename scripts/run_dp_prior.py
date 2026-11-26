"""S3.6: 全量生成 dp_prior.npz (forward-backward min-marginal 先验)。

流程:
  1. 读取 S3.5 调定权重 (dp_weights.json);
  2. 对全部 360 段 track 计算 C_i(s) (min_marginal_costs);
  3. tau 在 fold 0 val (player 01) 上选择: 最小化真值弦的 NLL
     (总计划 §4.3 "tau 由 validation 选择"; argmax 与 tau 无关,
      tau 只控制先验锐度, Stage 5b 可用 npz 中的 cost 重算任意 tau);
  4. 外部一致性核查: 每个事件 C_i(viterbi弦) == min_s C_i(s);
  5. 落盘 outputs/stage3/dp_prior.npz:
     track_ids / event_idx / costs / log_p_dp / legal_mask / tau。

全程只用 pitch (Oracle MIDI 输入) 与 val 真值弦 (仅 tau 选择),
不接触 test 真值弦。
"""
import json
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import numpy as np

from baselines.data_io import load_tracks, load_player_split, OUTPUT_STAGE3
from baselines.chord_dp import predict_track
from baselines.dp_marginal import min_marginal_costs, costs_to_log_p_dp

TAU_GRID = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


def main():
    with open(os.path.join(OUTPUT_STAGE3, "dp_weights.json"), encoding="utf-8") as f:
        w = json.load(f)["best_weights"]
    print(f"权重 (S3.5): {w}")

    tracks = load_tracks()
    split = load_player_split(0)
    val_tids = set(split["val"])

    # ---- 1. 全量 min-marginal ----
    t0 = time.time()
    rows = []  # (track_id, event_idx, costs_row)
    for tid in sorted(tracks):
        costs, legal, c_total = min_marginal_costs(tracks[tid], w)
        for i in range(len(tracks[tid])):
            rows.append((tid, i, costs[i]))
    print(f"min-marginal 完成: {len(rows)} 事件, {time.time()-t0:.1f}s")

    track_ids = np.array([r[0] for r in rows])
    event_idx = np.array([r[1] for r in rows], dtype=np.int64)
    costs = np.stack([r[2] for r in rows])
    legal_mask = np.isfinite(costs)

    # ---- 2. 外部一致性: C_i(viterbi弦) == min_s C_i(s) ----
    n_mismatch = n_tie = 0
    for tid in sorted(tracks):
        events = tracks[tid]
        preds = predict_track(events, w)
        sel = np.where(track_ids == tid)[0]
        for p, row in zip(preds, sel):
            c_row = costs[row]
            if c_row[p["pred_string"]] > c_row.min() + 1e-6:
                n_mismatch += 1
            if (c_row == c_row.min()).sum() > 1:
                n_tie += 1
    print(f"外部一致性: argmax≠viterbi 的事件 = {n_mismatch} "
          f"(并列最优事件 = {n_tie}, 并列时两弦同为最优, 不算不一致)")

    # ---- 3. tau 选择 (val only, NLL 最小) ----
    val_sel = np.array([tid in val_tids for tid in track_ids])
    gt = np.array([tracks[tid][i]["string"] for tid, i in zip(track_ids, event_idx)])
    print(f"tau 选择: val 事件 {val_sel.sum()} 个")
    tau_report = []
    for tau in TAU_GRID:
        lp = costs_to_log_p_dp(costs[val_sel], tau)
        nll = float(-lp[np.arange(len(lp)), gt[val_sel]].mean())
        tau_report.append({"tau": tau, "val_nll": nll})
        print(f"  tau={tau:4}: val NLL = {nll:.4f}")
    best_tau = min(tau_report, key=lambda r: r["val_nll"])["tau"]
    print(f"选定 tau = {best_tau}")

    # ---- 4. 判据自检 + 落盘 ----
    log_p = costs_to_log_p_dp(costs, best_tau)
    prob_sum = np.exp(log_p[legal_mask.any(axis=1)]).sum(axis=1)
    assert np.allclose(prob_sum, 1.0), "合法弦概率和 != 1"
    assert (log_p[~legal_mask] == -np.inf).all(), "非法弦不是 -inf"
    assert np.isfinite(log_p[legal_mask]).all(), "合法弦 log_p 不是有限值"
    print("判据自检: 概率和=1 ✓, 非法弦=-inf ✓, 合法弦有限 ✓")

    out_path = os.path.join(OUTPUT_STAGE3, "dp_prior.npz")
    np.savez_compressed(
        out_path,
        track_ids=track_ids,
        event_idx=event_idx,
        costs=costs,
        log_p_dp=log_p,
        legal_mask=legal_mask,
        tau=np.float64(best_tau),
        weights_json=np.array(json.dumps(w, ensure_ascii=False)),
        tau_grid_report=np.array(json.dumps(tau_report)),
    )
    print(f"写入 {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
