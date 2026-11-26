"""S3.5: 在 fold 0 的 val (player 01) 上网格搜索 DP 代价权重。

设计:
  - 状态枚举与权重无关 -> 每个 val track 的每组状态只枚举一次并缓存;
    729 个配置只重跑 Viterbi。
  - 每维取值按 "DEFAULT 值优先" 排序, 择优采用严格更优才替换 ->
    平局自动保留更接近 DEFAULT 的配置, 抑制对 val 的过拟合。
  - 选择标准: val string accuracy 最大, macro-F1 作并列参考 (计划 §4)。
  - conflict rate 由单射约束结构性保证为 0, 不逐配置统计。
  - 全程不读 test split。

输出: outputs/stage3/dp_weights.json
"""
import itertools
import json
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import numpy as np

from baselines.data_io import load_tracks, load_player_split, OUTPUT_STAGE3
from baselines.chord_dp import enumerate_states, viterbi, DEFAULT_WEIGHTS
from evaluation.metrics import confusion_strings, string_accuracy, macro_f1

SEED = 42  # 本搜索完全确定性, seed 仅作记录惯例

GRID = {
    "w_move": [1.0, 0.5, 2.0],
    "w_jump": [2.0, 0.0, 5.0],
    "w_span": [1.0, 0.5, 2.0],
    "allowed_span": [4, 3, 5],
    "w_high": [0.1, 0.0, 0.3],
    "w_open": [0.0, -0.1, 0.1],
}
# 计划 §5 S3.5 网格仅列 6 个超参; w_string 与 jump_thresh 固定为 DEFAULT 值
FIXED = {"jump_thresh": 5.0, "w_string": DEFAULT_WEIGHTS["w_string"]}


def build_val_cache(tracks, val_tids):
    """对 val tracks: 按 chord_group 分组并枚举状态, 缓存 (pitches, states)。"""
    cache = {}
    for tid in val_tids:
        events = tracks[tid]
        groups, order = {}, []
        for idx, ev in enumerate(events):
            cg = ev["chord_group"]
            if cg not in groups:
                groups[cg] = []
                order.append(cg)
            groups[cg].append(idx)
        gp = [[events[i]["pitch"] for i in groups[cg]] for cg in order]
        gs = [enumerate_states(p) for p in gp]
        true_strings = [events[i]["string"] for i in sorted(
            (i for cg in order for i in groups[cg]))]
        cache[tid] = {"group_pitches": gp, "group_states": gs,
                      "true_strings": true_strings}
    return cache


def eval_config(cache, w):
    """一个权重配置: 跑全部 val track 的 Viterbi, 返回 (acc, f1, C)。"""
    C = np.zeros((6, 6), dtype=np.int64)
    for tid, item in cache.items():
        path, _ = viterbi(item["group_pitches"], item["group_states"], w)
        pred_strings = []
        for t, si in enumerate(path):
            pred_strings.extend(item["group_states"][t][si]["strings"])
        C += confusion_strings(item["true_strings"], pred_strings)
    return string_accuracy(C), macro_f1(C), C


def main():
    split = load_player_split(0)
    val_tids = sorted(split["val"])
    print(f"fold 0 val: player {split['val_player']}, {len(val_tids)} tracks")

    tracks = load_tracks()
    t0 = time.time()
    cache = build_val_cache(tracks, val_tids)
    n_groups = sum(len(c["group_pitches"]) for c in cache.values())
    print(f"状态缓存完成: {n_groups} groups, {time.time()-t0:.1f}s")

    keys = list(GRID.keys())
    configs = [dict(zip(keys, vals)) for vals in itertools.product(*(GRID[k] for k in keys))]
    print(f"共 {len(configs)} 个配置 (每维 DEFAULT 值排首位, 平局保留靠 DEFAULT 者)")

    results = []
    best = (-1.0, -1.0, None, None)  # (acc, f1, weights, idx)
    t0 = time.time()
    for i, cfg in enumerate(configs):
        w = dict(cfg, **FIXED)
        acc, f1, C = eval_config(cache, w)
        results.append({"config": cfg, "val_string_acc": acc, "val_macro_f1": f1})
        # 严格更优才替换 -> 平局保留先出现的 (DEFAULT 优先序)
        if (acc, f1) > (best[0], best[1]):
            best = (acc, f1, w, i)
        if (i + 1) % 100 == 0:
            print(f"  [{i+1}/{len(configs)}] {time.time()-t0:.0f}s, "
                  f"best acc={best[0]:.4f}")
    elapsed = time.time() - t0

    results.sort(key=lambda r: (r["val_string_acc"], r["val_macro_f1"]), reverse=True)
    best_acc, best_f1, best_w, best_idx = best
    print(f"\n搜索完成: {elapsed:.0f}s")
    print(f"最优配置 #{best_idx}: {best_w}")
    print(f"val string accuracy = {best_acc:.4f}, macro-F1 = {best_f1:.4f}")

    # DEFAULT 对照
    acc0, f10, _ = eval_config(cache, dict(DEFAULT_WEIGHTS))
    print(f"DEFAULT 对照: acc={acc0:.4f}, f1={f10:.4f}  "
          f"(提升 {best_acc-acc0:+.4f})")

    os.makedirs(OUTPUT_STAGE3, exist_ok=True)
    out = {
        "method": "chord_dp_minimum_motion",
        "search_space": "val-only grid search, fold 0 (val player "
                        f"{split['val_player']}), {len(val_tids)} tracks",
        "seed": SEED,
        "grid": GRID,
        "fixed": FIXED,
        "n_configs": len(configs),
        "best_weights": best_w,
        "best_val_string_acc": best_acc,
        "best_val_macro_f1": best_f1,
        "default_weights_reference": {
            "weights": DEFAULT_WEIGHTS,
            "val_string_acc": acc0,
            "val_macro_f1": f10,
        },
        "top10": results[:10],
        "conflict_rate_note": "injective state enumeration => 0 by construction",
    }
    path = os.path.join(OUTPUT_STAGE3, "dp_weights.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"写入 {path}")


if __name__ == "__main__":
    main()
