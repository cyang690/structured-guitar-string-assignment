"""S5.8 (1/4): E2 数据效率 —— 确定性嵌套 track 子集清单。

规则 (PROJECT_PLAN_REVISED E2):
  - track 级抽样（不按事件）; 嵌套 10% ⊂ 25% ⊂ 50% ⊂ 100%
  - 保持 player × solo/comp × style 尽量平衡
  - 一次性生成 e2_subsets.json, 后续训练只读本文件

数据结构: 每 fold 训练集 = 240 track = 4 players × 2 modes × 5 styles,
每单元 (player,mode,style) 恰 6 首。单元内用固定 RNG 排列取前缀,
天然保证 track 级嵌套 (perm[:k10] ⊂ perm[:k25] ⊂ perm[:k50])。

单元级配额 (per fold; 5 styles 次序 BN,Funk,Jazz,Rock,SS; rank=该 fold
训练 player 排序后的序号 0..3):
  100% (240): 每单元 6
  50%  (120): 每单元 3            (player 30, mode 15/15, style 6)
  25%  (60):  每单元 1 + 20 个单元各加 1
              每 player 5 个加额单元: style i 取 mode = comp if (i+rank)%2==0
              else solo  (全局 comp/solo = 30/30; 每 player/style 恰 3)
  10%  (24):  每 player 6: style i 取单 mode (i+rank)%2==0 -> comp else solo,
              再加 style0 另一 mode (全局 comp/solo 12/12; BN 8 首余 style 各 4)

用法: python scripts/s58_make_subsets.py
输出: outputs/stage5/e2/e2_subsets.json
"""
import json
import os
import random
import re
import sys
from collections import Counter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.data_io import load_player_split  # noqa: E402

OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage5", "e2")
LEVELS = [10, 25, 50, 100]
STYLE_ORDER = ["BN", "Funk", "Jazz", "Rock", "SS"]
MODES = ["comp", "solo"]
RNG_TAG = "e2|v1"
FAM_RE = re.compile(r"^\d{2}_([A-Za-z]+)")


def family(tid):
    return FAM_RE.match(tid).group(1)


def mode_of(tid):
    return "solo" if tid.endswith("_solo") else "comp"


def main():
    folds = {}
    problems = []
    for fold in range(6):
        sp = load_player_split(fold)
        train = sorted(sp["train"])
        val = set(sp["val"])
        test = set(sp["test"])
        players = sorted({t[:2] for t in train})

        # ---- 单元 -> 6 tracks + 固定排列 ----
        cells = {}
        for t in train:
            key = (t[:2], mode_of(t), family(t))
            cells.setdefault(key, []).append(t)
        for key, lst in cells.items():
            assert len(lst) == 6, (fold, key, len(lst))
            rng = random.Random(f"{RNG_TAG}|fold{fold}|{key[0]}|{key[1]}|{key[2]}")
            rng.shuffle(lst)  # 确定性排列
        assert len(cells) == 40

        def cell(p_rank, mode, si):
            return cells[(players[p_rank], mode, STYLE_ORDER[si])]

        selected = {lv: set() for lv in LEVELS}

        # 100% / 50%: 前缀 6 / 3
        for key, perm in cells.items():
            selected[100].update(perm[:6])
            selected[50].update(perm[:3])

        # 25%: 每单元 1 + 每 player 5 个加额单元
        extra25 = set()
        for r in range(4):
            for si in range(5):
                mode = "comp" if (si + r) % 2 == 0 else "solo"
                extra25.add((players[r], mode, STYLE_ORDER[si]))
        assert len(extra25) == 20
        for key, perm in cells.items():
            k = 2 if key in extra25 else 1
            selected[25].update(perm[:k])

        # 10%: 每 player 5 个单 mode 单元 + style0 另一 mode
        sel10_keys = set()
        for r in range(4):
            for si in range(5):
                mode = "comp" if (si + r) % 2 == 0 else "solo"
                sel10_keys.add((players[r], mode, STYLE_ORDER[si]))
            base_mode0 = "comp" if r % 2 == 0 else "solo"
            other0 = "solo" if base_mode0 == "comp" else "comp"
            sel10_keys.add((players[r], other0, "BN"))
        assert len(sel10_keys) == 24, (fold, len(sel10_keys))
        for key in sel10_keys:
            selected[10].add(cells[key][0])  # 排列首位

        # ---- 断言 ----
        sizes = {lv: len(selected[lv]) for lv in LEVELS}
        if sizes != {10: 24, 25: 60, 50: 120, 100: 240}:
            problems.append(f"fold{fold} sizes {sizes}")
        # 嵌套
        if not selected[10] <= selected[25] <= selected[50] <= selected[100]:
            problems.append(f"fold{fold} 嵌套失败")
        # 无泄漏
        for lv in LEVELS:
            if selected[lv] & val or selected[lv] & test:
                problems.append(f"fold{fold} level{lv} 与 val/test 交集非空")
            if not selected[lv] <= set(train):
                problems.append(f"fold{fold} level{lv} 超出 train")

        def balance(ss):
            return {
                "by_player": dict(sorted(Counter(t[:2] for t in ss).items())),
                "by_mode": dict(sorted(Counter(mode_of(t) for t in ss).items())),
                "by_style": dict(sorted(Counter(family(t) for t in ss).items())),
            }

        folds[str(fold)] = {
            "val_player": sp["val_player"], "test_player": sp["test_player"],
            "train_players": players,
            "levels": {str(lv): {
                "n_tracks": len(selected[lv]),
                "tracks": sorted(selected[lv]),
                "balance": balance(selected[lv]),
            } for lv in LEVELS},
        }

    manifest = {
        "protocol": "E2 nested track subsets; 10⊂25⊂50⊂100; "
                    "track-level; balanced player×mode×style",
        "rng": RNG_TAG,
        "style_order": STYLE_ORDER,
        "allocation_rule": {
            "100": "每单元 6 (全部 train)",
            "50": "每单元 3",
            "25": "每单元 1 + 每player 5 加额单元 "
                  "(style i 取 mode=comp if (i+player_rank)%2==0 else solo)",
            "10": "每 player: 每 style 单 mode 单元 "
                  "(comp if (i+rank)%2==0) + BN 另一 mode 单元",
        },
        "cell_definition": "(player, mode, style), 每单元 6 首, 单元内 RNG 排列取前缀",
        "folds": folds,
        "assertions": {
            "sizes_exact": not any("sizes" in p for p in problems),
            "nested": not any("嵌套" in p for p in problems),
            "no_leakage": not any("泄漏" in p or "超出" in p for p in problems),
            "problems": problems,
        },
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "e2_subsets.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"saved: {path}\n")
    for lv in LEVELS:
        b0 = folds["0"]["levels"][str(lv)]["balance"]
        print(f"level {lv:3d}%  sizes "
              + "/".join(str(folds[str(k)]["levels"][str(lv)]["n_tracks"])
                         for k in range(6))
              + f"  fold0 balance: player {b0['by_player']}  "
                f"mode {b0['by_mode']}  style {b0['by_style']}")
    a = manifest["assertions"]
    print(f"\n断言: sizes={a['sizes_exact']} nested={a['nested']} "
          f"no_leakage={a['no_leakage']}")
    if problems:
        print("PROBLEMS:", problems)
        sys.exit(1)
    print("ALL ASSERTIONS PASS")


if __name__ == "__main__":
    main()
