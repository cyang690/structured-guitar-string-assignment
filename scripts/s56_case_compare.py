"""S5.6 单案例直观对比图 (GT / 最低把位 / 最小移动DP / MLP / Transformer / Trans+DP)。

流程 (全部基于已冻结的 seed0 预测, 只读):
  1. 加载 events_all + 5 个方法预测;
  2. 枚举全部 track 的连续和弦组窗口 (10-20 事件, 2-4 个和弦组), 确定性
     打分挑选代表片段:
       - Transformer 窗口内存在同弦冲突, Trans+DP(hard) 冲突为 0;
       - hard 在窗口内命中数 >= Transformer (优先严格更多);
       - 兼顾 hard 整组恢复与其他方法错误的可见度;
  3. 画六行指板风格对比图: 每列一个和弦组(按时间), 纵向为 6 根弦,
     圆点内数字=品位; 蓝=GT, 绿=弦正确, 红=错误, 红色底纹=同弦冲突。

用法:
  python scripts/s56_case_compare.py
输出:
  outputs/stage5/figures/case_compare_<track>.png
  outputs/stage5/figures/case_compare_selection.json
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.data_io import load_tracks  # noqa: E402
from evaluation.per_track import track_metrics  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

S3 = os.path.join(PROJECT_ROOT, "outputs", "stage3")
S4 = os.path.join(PROJECT_ROOT, "outputs", "stage4")
S5 = os.path.join(PROJECT_ROOT, "outputs", "stage5")
FIG_DIR = os.path.join(S5, "figures")

OPEN_PITCH = [64, 59, 55, 50, 45, 40]
STRING_TAGS = ["1弦 e", "2弦 B", "3弦 G", "4弦 D", "5弦 A", "6弦 E"]
PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

METHODS = [
    ("lowest_fret", "最低把位", os.path.join(S3, "lowest_fret_pred.json")),
    ("min_motion", "最小移动 DP", os.path.join(S3, "min_motion_pred.json")),
    ("mlp", "MLP", os.path.join(S4, "mlp_pred.json")),
    ("transformer", "Transformer", os.path.join(S5, "trans_pred.json")),
    ("transdp_hard", "Trans+DP (hard)", os.path.join(S5, "transdp_pred.json")),
]

C_GT = "#4C72B0"
C_OK = "#2CA02C"
C_BAD = "#D62728"
C_CONFLICT = "#FF0000"


def midi_name(m):
    return f"{PITCH_NAMES[m % 12]}{m // 12 - 1}"


def load_preds(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {tid: d["predictions"] for tid, d in data.items()}


def ordered_groups(events):
    """事件按出现顺序的 (chord_group -> [event_idx]) （chord_group 一般随时间单调）。"""
    groups = {}
    order = []
    for i, e in enumerate(events):
        g = e["chord_group"]
        if g not in groups:
            groups[g] = []
            order.append(g)
        groups[g].append(i)
    return order, groups


def seg_stats(pred_events, idxs):
    """窗口内: 命中事件数、冲突组数、整组(弦)全对数。"""
    evs = [pred_events[i] for i in idxs]
    correct = sum(e["pred_string"] == e["true_string"] for e in evs)
    gmap = {}
    for e in evs:
        gmap.setdefault(e["chord_group"], []).append(e)
    n_conflict = n_exact = n_chord = 0
    for g_evs in gmap.values():
        if len(g_evs) >= 2:
            n_chord += 1
            strings = [x["pred_string"] for x in g_evs]
            n_conflict += len(strings) != len(set(strings))
            n_exact += all(x["pred_string"] == x["true_string"] for x in g_evs)
    return {"n": len(evs), "correct": correct,
            "conflict_groups": n_conflict, "chord_groups": n_chord,
            "exact_groups": n_exact}


def main():
    tracks = load_tracks()
    tids = sorted(tracks)
    preds = {key: load_preds(path) for key, _, path in METHODS}

    # 全曲指标 (记录用)
    full_tm = {key: {t: track_metrics(preds[key][t]) for t in tids}
               for key, _, _ in METHODS}

    # ---- 候选窗口枚举 + 打分 (确定性) ----
    candidates = []
    trans = preds["transformer"]
    hard = preds["transdp_hard"]
    for tid in tids:
        events = tracks[tid]
        order, gmap = ordered_groups(events)
        for a in range(len(order)):
            for b in range(a, len(order)):
                idxs = [i for g in order[a:b + 1] for i in gmap[g]]
                n_groups = b - a + 1
                if not (10 <= len(idxs) <= 20 and 2 <= n_groups <= 4):
                    continue
                st_t = seg_stats(trans[tid], idxs)
                st_h = seg_stats(hard[tid], idxs)
                if st_t["conflict_groups"] < 1 or st_h["conflict_groups"] != 0:
                    continue
                if st_h["correct"] < st_t["correct"]:
                    continue
                # 可见度: 四个非 hard 方法在窗口内至少出现过错误的总事件数
                vis = sum(
                    sum(preds[k][tid][i]["pred_string"]
                        != preds[k][tid][i]["true_string"] for i in idxs)
                    for k in ("lowest_fret", "min_motion", "mlp", "transformer"))
                score = ((st_h["correct"] - st_t["correct"])
                         + 0.5 * st_t["conflict_groups"]
                         + 0.5 * (st_h["exact_groups"] - st_t["exact_groups"])
                         + 0.05 * vis)
                tier = 0 if st_h["correct"] > st_t["correct"] else 1
                candidates.append({
                    "tid": tid, "g_start": order[a], "g_end": order[b],
                    "idxs": idxs, "n_groups": n_groups,
                    "trans": st_t, "hard": st_h, "vis": vis,
                    "score": score, "tier": tier,
                })
    if not candidates:
        print("未找到满足条件的候选窗口")
        sys.exit(1)
    candidates.sort(key=lambda c: (c["tier"], -c["score"], c["tid"],
                                   c["g_start"]))
    top5 = candidates[:5]
    for rank, c in enumerate(top5):
        print(f"#{rank+1} {c['tid']} groups {c['g_start']}..{c['g_end']} "
              f"({c['n_groups']}组/{len(c['idxs'])}音) "
              f"Trans 对{c['trans']['correct']} 冲突{c['trans']['conflict_groups']}组 "
              f"| Hard 对{c['hard']['correct']} 冲突0 | score={c['score']:.2f}")

    choice = top5[0]
    tid = choice["tid"]
    idxs = choice["idxs"]
    events = tracks[tid]
    order, gmap = ordered_groups(events)
    win_groups = order[order.index(choice["g_start"]):
                       order.index(choice["g_end"]) + 1]
    col_of_group = {g: k for k, g in enumerate(win_groups)}

    # ---- 画图 ----
    n_col = len(win_groups)
    fig, axes = plt.subplots(
        6, 1, figsize=(max(8.6, 2.35 * n_col + 2.2), 9.6),
        sharex=True)
    fig.subplots_adjust(left=0.235, right=0.985, top=0.86, bottom=0.13,
                        hspace=0.42)

    def draw_strip(ax, ev_list, label, is_gt=False):
        ax.set_ylim(5.6, -0.6)
        ax.set_yticks(range(6))
        ax.set_yticklabels(STRING_TAGS, fontsize=9)
        ax.set_xlim(-0.62, n_col - 0.38)
        ax.grid(axis="y", color="0.9", lw=0.7, zorder=0)
        for spine in ax.spines.values():
            spine.set_color("0.7")

        # 按列组织
        for k, g in enumerate(win_groups):
            col_events = [ev_list[i] for i in gmap[g] if i in set(idxs)]
            # 列底纹 (交替)
            if k % 2 == 0:
                ax.axvspan(k - 0.46, k + 0.46, color="0.6", alpha=0.07,
                           zorder=0)
            if not is_gt:
                strings = [e["pred_string"] for e in col_events]
                conflict = len(strings) >= 2 and len(strings) != len(set(strings))
                if conflict:
                    ax.add_patch(Rectangle((k - 0.46, -0.56), 0.92, 6.12,
                                           facecolor=C_CONFLICT, alpha=0.08,
                                           edgecolor=C_CONFLICT, ls="--",
                                           lw=1.3, zorder=1))
                    ax.text(k, -0.58, "同弦冲突", color=C_CONFLICT,
                            fontsize=8, ha="center", va="bottom")
            # 同弦并列时水平微抖动
            seen = {}
            for e in col_events:
                s = e["true_string"] if is_gt else e["pred_string"]
                fret = e["fret"] if is_gt else e["pred_fret"]
                seen.setdefault(s, 0)
                dx = (seen[s] - 0) * 0.0
                if not is_gt:
                    same = [x for x in col_events
                            if x["pred_string"] == s]
                    if len(same) >= 2:
                        pos = same.index(e)
                        dx = (pos - (len(same) - 1) / 2.0) * 0.2
                seen[s] += 1
                x = k + dx
                if is_gt:
                    color = C_GT
                else:
                    color = C_OK if e["pred_string"] == e["true_string"] \
                        else C_BAD
                ax.scatter([x], [s], s=560, c=color, zorder=3,
                           edgecolors="white", linewidths=1.2)
                ax.text(x, s, str(fret), color="white", fontsize=9,
                        ha="center", va="center", fontweight="bold",
                        zorder=4)
        # 行标签 (两行, 避免左侧裁切)
        if is_gt:
            txt = "真实指法\nGT"
            ax.set_ylabel(txt, rotation=0, ha="right", va="center",
                          fontsize=10.5, fontweight="bold", labelpad=12)
        else:
            st = seg_stats(ev_list, idxs)
            txt = (f"{label}\n"
                   f"{st['correct']}/{st['n']}对 · 冲突{st['conflict_groups']}"
                   f" · 整组{st['exact_groups']}/{st['chord_groups']}")
            ax.set_ylabel(txt, rotation=0, ha="right", va="center",
                          fontsize=9.8, labelpad=12)

    # GT 行: 直接用 events (字段 string/fret)
    gt_evs = [{"true_string": e["string"], "fret": e["fret"],
               "chord_group": e["chord_group"], "pitch": e["pitch"]}
              for e in events]
    draw_strip(axes[0], gt_evs, "", is_gt=True)
    for ax, (key, label, _) in zip(axes[1:], METHODS):
        draw_strip(ax, preds[key][tid], label)

    # 列头: 音名; 列底: 时间 + 音数 (仅最后一行显示)
    for k, g in enumerate(win_groups):
        pitches = sorted(events[i]["pitch"] for i in gmap[g]
                         if i in set(idxs))
        axes[0].text(k, -0.98,
                     "/".join(midi_name(p) for p in pitches),
                     ha="center", va="bottom", fontsize=8.2, color="0.25")
        t0 = min(events[i]["onset"] for i in gmap[g] if i in set(idxs))
        axes[-1].text(k, 5.7, f"{t0:.2f}s\n{len(pitches)}音",
                      ha="center", va="top", fontsize=8, color="0.35")
    axes[0].set_ylim(5.6, -1.35)
    axes[-1].set_xticks(range(n_col))
    axes[-1].set_xticklabels([])
    axes[-1].set_xlabel("和弦组（按演奏时间从左到右）", fontsize=9,
                        color="0.3", labelpad=26)

    # 标题
    ev0 = events[idxs[0]]
    head = (f"{tid}   player {ev0['player_id']} · {ev0['style']} · "
            f"{ev0['mode']}   |   片段 {len(idxs)} 个音符 / {n_col} 个和弦组"
            f" ({events[idxs[0]]['onset']:.2f}–"
            f"{events[idxs[-1]]['onset']:.2f}s)")
    fig.suptitle(head, fontsize=13, fontweight="bold", y=0.975)
    # 全曲指标副标
    def fm(key, m):
        v = full_tm[key][tid][m]
        return f"{v:.2f}" if v is not None else "NA"
    sub = (f"全曲指标 (acc / conflict):  "
           f"最低把位 {fm('lowest_fret','string_accuracy')}"
           f"/{fm('lowest_fret','conflict_rate')}   "
           f"DP {fm('min_motion','string_accuracy')}"
           f"/{fm('min_motion','conflict_rate')}   "
           f"MLP {fm('mlp','string_accuracy')}"
           f"/{fm('mlp','conflict_rate')}   "
           f"Trans {fm('transformer','string_accuracy')}"
           f"/{fm('transformer','conflict_rate')}   "
           f"Hard {fm('transdp_hard','string_accuracy')}"
           f"/{fm('transdp_hard','conflict_rate')}")
    fig.text(0.235, 0.905, sub, fontsize=9, color="0.3")

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_GT,
               markersize=12, label="GT 真实弦/品"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_OK,
               markersize=12, label="预测弦正确"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_BAD,
               markersize=12, label="预测弦错误"),
        Rectangle((0, 0), 1, 1, facecolor=C_CONFLICT, alpha=0.12,
                  edgecolor=C_CONFLICT, ls="--", label="同弦冲突（不可演奏）"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4,
               frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.008))

    os.makedirs(FIG_DIR, exist_ok=True)
    safe = tid.replace("#", "s").replace(" ", "_")
    png = os.path.join(FIG_DIR, f"case_compare_{safe}.png")
    fig.savefig(png, dpi=160)
    plt.close(fig)
    print(f"saved: {png}")

    # 选择依据 sidecar
    def per_method_seg():
        out = {}
        for key, _, _ in METHODS:
            out[key] = seg_stats(preds[key][tid], idxs)
        return out

    def per_method_full():
        return {key: {m: full_tm[key][tid][m]
                      for m in ("string_accuracy", "macro_f1",
                                "conflict_rate", "chord_exact_acc")}
                for key, _, _ in METHODS}

    with open(os.path.join(FIG_DIR, "case_compare_selection.json"), "w",
              encoding="utf-8") as f:
        json.dump({
            "chosen": {"tid": tid, "g_start": choice["g_start"],
                       "g_end": choice["g_end"],
                       "event_idxs": idxs, "score": choice["score"],
                       "segment": per_method_seg(),
                       "full_track": per_method_full()},
            "top5": [{k: v for k, v in c.items() if k != "idxs"}
                     for c in top5],
        }, f, ensure_ascii=False, indent=2)
    print("saved: " + os.path.join(FIG_DIR, "case_compare_selection.json"))


if __name__ == "__main__":
    main()
