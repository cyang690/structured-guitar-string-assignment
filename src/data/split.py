"""S2.4: 生成数据划分 manifest。

主划分: 6 折 leave-one-player-out
- 每次 1 人 test, 1 人 val, 4 人 train
- 衡量未见演奏者泛化

辅助划分: 5 折跨曲目
- 从 track_id 提取 lead-sheet ID (去掉 player 和 mode)
- 同一 lead sheet 的所有演奏和版本进入同一集合
- 衡量未见曲目泛化

输出:
- data/processed/splits_player.json
- data/processed/splits_song.json
"""
import json
import os
from pathlib import Path
import re
from collections import defaultdict
from sklearn.model_selection import KFold

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
EVENTS_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "events_all.jsonl")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")


def load_events():
    """读取 events_all.jsonl, 返回事件列表和 track 元信息。"""
    events = []
    with open(EVENTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            events.append(json.loads(line))
    return events


def build_track_meta(events):
    """从事件列表提取每段的元信息 (track_id, player_id, mode, style)。"""
    track_meta = {}
    for ev in events:
        tid = ev["track_id"]
        if tid not in track_meta:
            track_meta[tid] = {
                "track_id": tid,
                "player_id": ev["player_id"],
                "mode": ev["mode"],
                "style": ev["style"],
            }
    return track_meta


def extract_lead_sheet_id(track_id):
    """从 track_id 提取 lead-sheet ID (去掉 player 和 mode 后缀)。

    track_id 格式: {player}_{style}-{tempo}-{key}_{mode}
    例: "00_BN1-129-Eb_comp" -> lead_sheet = "BN1-129-Eb"
        "05_SS3-98-C_solo"   -> lead_sheet = "SS3-98-C"

    规则: 取第一个 '_' 之后到最后一个 '_' 之前的部分。
    """
    parts = track_id.split("_")
    if len(parts) < 2:
        return track_id
    # parts[0] = player, parts[-1] = mode, 中间 = lead_sheet
    lead_sheet = "_".join(parts[1:-1])
    return lead_sheet


def split_player_loo(track_meta):
    """6 折 leave-one-player-out 划分。

    Fold i: test=player i, val=player (i+1)%6, train=其余 4 人。
    """
    players = sorted(set(m["player_id"] for m in track_meta.values()))
    assert len(players) == 6, f"Expected 6 players, got {len(players)}"

    # 按播放者分组 track
    player_tracks = defaultdict(list)
    for tid, meta in track_meta.items():
        player_tracks[meta["player_id"]].append(tid)

    folds = []
    for i in range(6):
        test_player = players[i]
        val_player = players[(i + 1) % 6]
        train_players = [players[(i + 2 + j) % 6] for j in range(4)]

        test_tracks = sorted(player_tracks[test_player])
        val_tracks = sorted(player_tracks[val_player])
        train_tracks = sorted([t for p in train_players for t in player_tracks[p]])

        folds.append({
            "fold": i,
            "test_player": test_player,
            "val_player": val_player,
            "train_players": train_players,
            "test_tracks": test_tracks,
            "val_tracks": val_tracks,
            "train_tracks": train_tracks,
            "n_test": len(test_tracks),
            "n_val": len(val_tracks),
            "n_train": len(train_tracks),
        })

    return folds


def split_song_5fold(track_meta):
    """5 折跨曲目划分 (按 lead-sheet ID 分组)。

    同一 lead sheet 的所有演奏者和版本进入同一集合。
    """
    # 建立 lead_sheet -> track_ids 映射
    lead_sheet_tracks = defaultdict(list)
    for tid, meta in track_meta.items():
        ls = extract_lead_sheet_id(tid)
        lead_sheet_tracks[ls].append(tid)

    lead_sheets = sorted(lead_sheet_tracks.keys())
    n_ls = len(lead_sheets)
    print(f"  独立 lead sheet 数: {n_ls}")

    # 5 折 KFold (shuffle 固定种子)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(lead_sheets)):
        test_ls = [lead_sheets[i] for i in test_idx]
        train_ls = [lead_sheets[i] for i in train_idx]

        # 从 test_ls 中取 20% 作为 validation
        n_val = max(1, len(test_ls) // 5)
        val_ls = test_ls[:n_val]
        test_ls_only = test_ls[n_val:]

        test_tracks = sorted([t for ls in test_ls_only for t in lead_sheet_tracks[ls]])
        val_tracks = sorted([t for ls in val_ls for t in lead_sheet_tracks[ls]])
        train_tracks = sorted([t for ls in train_ls for t in lead_sheet_tracks[ls]])

        folds.append({
            "fold": fold_idx,
            "n_test_lead_sheets": len(test_ls_only),
            "n_val_lead_sheets": len(val_ls),
            "n_train_lead_sheets": len(train_ls),
            "test_tracks": test_tracks,
            "val_tracks": val_tracks,
            "train_tracks": train_tracks,
            "n_test": len(test_tracks),
            "n_val": len(val_tracks),
            "n_train": len(train_tracks),
        })

    return folds


def verify_splits(folds, split_name, track_meta):
    """验证划分的正确性:
    1. 三集合互斥 (无 track 跨集合)
    2. 所有 track 都被分配
    3. 每折的 train/val/test 非空
    """
    all_tracks = set(track_meta.keys())
    print(f"\n=== 验证 {split_name} ===")
    print(f"  总 track 数: {len(all_tracks)}")

    all_ok = True
    for fold in folds:
        test_set = set(fold["test_tracks"])
        val_set = set(fold["val_tracks"])
        train_set = set(fold["train_tracks"])
        union = test_set | val_set | train_set

        # 互斥检查
        if test_set & val_set:
            print(f"  Fold {fold['fold']}: test-val 交集 {len(test_set & val_set)} 个 track ✗")
            all_ok = False
        if test_set & train_set:
            print(f"  Fold {fold['fold']}: test-train 交集 {len(test_set & train_set)} 个 track ✗")
            all_ok = False
        if val_set & train_set:
            print(f"  Fold {fold['fold']}: val-train 交集 {len(val_set & train_set)} 个 track ✗")
            all_ok = False

        # 覆盖检查
        missing = all_tracks - union
        if missing:
            print(f"  Fold {fold['fold']}: 未分配 {len(missing)} 个 track ✗")
            all_ok = False

        # 非空检查
        if not test_set or not val_set or not train_set:
            print(f"  Fold {fold['fold']}: 有空集合 ✗")
            all_ok = False

    if all_ok:
        print(f"  所有 {len(folds)} 折: 互斥 + 覆盖 + 非空 ✓")
    return all_ok


def verify_song_split_no_leak(folds, track_meta):
    """额外验证跨曲目划分: 同一 lead sheet 不跨不同集合 (test/val/train)。

    同一 lead sheet 的多个 track 在同一集合内是正常的（不报错），
    只有跨集合才算泄漏。
    """
    print("\n=== 验证跨曲目划分无泄漏 ===")
    all_ok = True
    for fold in folds:
        ls_to_set = {}  # lead_sheet -> 它属于哪个集合 (test/val/train)
        for tid in fold["test_tracks"]:
            ls = extract_lead_sheet_id(tid)
            ls_to_set[ls] = "test"
        for tid in fold["val_tracks"]:
            ls = extract_lead_sheet_id(tid)
            if ls in ls_to_set and ls_to_set[ls] != "val":
                print(f"  Fold {fold['fold']}: lead sheet '{ls}' 同时在 {ls_to_set[ls]} 和 val ✗")
                all_ok = False
            ls_to_set[ls] = "val"
        for tid in fold["train_tracks"]:
            ls = extract_lead_sheet_id(tid)
            if ls in ls_to_set and ls_to_set[ls] != "train":
                print(f"  Fold {fold['fold']}: lead sheet '{ls}' 同时在 {ls_to_set[ls]} 和 train ✗")
                all_ok = False
            ls_to_set[ls] = "train"

    if all_ok:
        print(f"  所有 {len(folds)} 折: 无 lead sheet 跨集合泄漏 ✓")
    return all_ok


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("S2.4: 生成数据划分")
    print("=" * 60)

    events = load_events()
    track_meta = build_track_meta(events)
    print(f"总事件: {len(events)}, 总 track: {len(track_meta)}")

    # --- 主划分: 6 折 leave-one-player-out ---
    print("\n--- 主划分: 6 折 leave-one-player-out ---")
    player_folds = split_player_loo(track_meta)
    for fold in player_folds:
        print(f"  Fold {fold['fold']}: test=player{fold['test_player']} "
              f"({fold['n_test']} 段), val=player{fold['val_player']} "
              f"({fold['n_val']} 段), train={fold['n_train']} 段")

    verify_splits(player_folds, "player-LOO", track_meta)

    # --- 辅助划分: 5 折跨曲目 ---
    print("\n--- 辅助划分: 5 折跨曲目 ---")
    song_folds = split_song_5fold(track_meta)
    for fold in song_folds:
        print(f"  Fold {fold['fold']}: test={fold['n_test']} 段 "
              f"({fold['n_test_lead_sheets']} 曲), val={fold['n_val']} 段 "
              f"({fold['n_val_lead_sheets']} 曲), train={fold['n_train']} 段 "
              f"({fold['n_train_lead_sheets']} 曲)")

    verify_splits(song_folds, "song-5fold", track_meta)
    verify_song_split_no_leak(song_folds, track_meta)

    # --- 写文件 ---
    splits_player_path = os.path.join(OUTPUT_DIR, "splits_player.json")
    with open(splits_player_path, "w", encoding="utf-8") as f:
        json.dump({"split_type": "leave_one_player_out", "n_folds": 6, "folds": player_folds},
                  f, ensure_ascii=False, indent=2)
    print(f"\n写入 {splits_player_path}")

    splits_song_path = os.path.join(OUTPUT_DIR, "splits_song.json")
    with open(splits_song_path, "w", encoding="utf-8") as f:
        json.dump({"split_type": "5fold_by_lead_sheet", "n_folds": 5, "folds": song_folds},
                  f, ensure_ascii=False, indent=2)
    print(f"写入 {splits_song_path}")

    print("\n" + "=" * 60)
    print("S2.4 完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
