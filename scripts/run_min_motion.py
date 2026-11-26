"""S3.4: 对全部 360 段运行 chord-aware Viterbi DP (minimum-motion) baseline。

输出 outputs/stage3/min_motion_pred.json（格式与 lowest_fret_pred.json 一致）。
判据 (STAGE3_PLAN.md S3.4): chord conflict rate = 0%（单射约束结构性保证）。
权重为 DEFAULT_WEIGHTS 初值，S3.5 在 val 上网格搜索后更新。
"""
import json
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.data_io import load_tracks, save_predictions, OUTPUT_STAGE3
from baselines.chord_dp import predict_track, DEFAULT_WEIGHTS


def load_weights() -> dict:
    """S3.5 产出 dp_weights.json 后用调定权重; 否则回退 DEFAULT。"""
    path = os.path.join(OUTPUT_STAGE3, "dp_weights.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            w = json.load(f)["best_weights"]
        print(f"使用 dp_weights.json 调定权重: {w}")
        return w
    print(f"未找到 dp_weights.json, 使用 DEFAULT_WEIGHTS: {DEFAULT_WEIGHTS}")
    return dict(DEFAULT_WEIGHTS)


def main():
    print("加载事件...")
    tracks = load_tracks()
    print(f"共 {len(tracks)} 段 track")
    weights = load_weights()

    preds_by_track = {}
    n_events = 0
    n_invalid = 0
    n_chord_groups = 0
    n_conflict_groups = 0

    t0 = time.time()
    for tid in sorted(tracks.keys()):
        events = tracks[tid]
        preds = predict_track(events, weights)
        preds_by_track[tid] = preds

        n_events += len(preds)
        n_invalid += sum(1 for p in preds if not p["legal"])

        groups = {}
        for p in preds:
            groups.setdefault(p["chord_group"], []).append(p["pred_string"])
        for cg, strings in groups.items():
            if len(strings) > 1:
                n_chord_groups += 1
                if len(strings) != len(set(strings)):
                    n_conflict_groups += 1
    elapsed = time.time() - t0

    path = save_predictions(preds_by_track, "min_motion_pred.json", "min_motion")
    print(f"\n写入 {path}")
    print(f"总预测事件: {n_events}")
    print(f"非法预测 (invalid): {n_invalid} ({n_invalid/n_events*100:.2f}%)")
    print(f"和弦组: {n_chord_groups}, 含同弦冲突的组: {n_conflict_groups} "
          f"({n_conflict_groups/max(1,n_chord_groups)*100:.1f}%)")
    print(f"DP 全量耗时: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
