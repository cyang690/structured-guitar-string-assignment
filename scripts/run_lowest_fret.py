"""S3.2: 对全部 360 段运行 lowest-fret baseline，输出预测 JSON。

规则方法不训练、不学习，对所有 track 一次性预测（后续 S3.7 按 split 选取 val 评价）。
同时快速统计 invalid rate 作为完整性检查（正式指标在 S3.7）。
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.data_io import load_tracks, save_predictions
from baselines.lowest_fret import predict_track


def main():
    print("加载事件...")
    tracks = load_tracks()
    print(f"共 {len(tracks)} 段 track")

    preds_by_track = {}
    n_events = 0
    n_invalid = 0
    # 快速冲突统计（仅信息用，正式指标在 S3.7）
    n_chord_groups = 0
    n_conflict_groups = 0

    for tid in sorted(tracks.keys()):
        events = tracks[tid]
        preds = predict_track(events)
        preds_by_track[tid] = preds

        n_events += len(preds)
        n_invalid += sum(1 for p in preds if not p["legal"])

        # 统计和弦冲突（同 chord_group 内 pred_string 重复）
        groups = {}
        for p in preds:
            groups.setdefault(p["chord_group"], []).append(p["pred_string"])
        for cg, strings in groups.items():
            if len(strings) > 1:
                n_chord_groups += 1
                if len(strings) != len(set(strings)):
                    n_conflict_groups += 1

    path = save_predictions(preds_by_track, "lowest_fret_pred.json", "lowest_fret")
    print(f"\n写入 {path}")
    print(f"总预测事件: {n_events}")
    print(f"非法预测 (invalid): {n_invalid} ({n_invalid/n_events*100:.2f}%)")
    print(f"和弦组: {n_chord_groups}, 含同弦冲突的组: {n_conflict_groups} "
          f"({n_conflict_groups/max(1,n_chord_groups)*100:.1f}%)")
    print("\n(注: lowest-fret 预期冲突率 >0，这是它作为弱 baseline 的意义；正式指标见 S3.7)")


if __name__ == "__main__":
    main()
