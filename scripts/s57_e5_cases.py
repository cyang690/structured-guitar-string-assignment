"""S5.7 (3/3): E5 五类分歧案例 —— 总体发生率 + 确定性选例 + 窗口量化 + 出图。

五类 (PROJECT_PLAN_REVISED.md E5):
  C1 DP 对 / Trans 错;   C2 Trans 对 / DP 错;   C3 两者都错但可演奏;
  C4 Prior 修复错误;      C5 Prior 引入错误。

防选择性展示:
  - 先报告事件级/和弦组级总体发生率;
  - 选例规则预注册、确定性 (分数主键 + tid/组号 tiebreak), 保存全部候选数量
    与 top5; 规则只使用"该类的定义性对比", 不用结果好看程度做二次筛选。

窗口: 连续 2-4 个和弦组, 8-18 个事件。
  C1 rd==1 & rt<=0.60 & trans 冲突组>=1; score=(rd-rt)+0.5*冲突组
  C2 rt==1 & rd<=0.60;                    score=(rt-rd)
  C3 rd<=0.85 & rt<=0.85 & 双方冲突组==0;  score=(1-rd)+(1-rt)
  C4 rh==1 & rt<=0.75 & trans 冲突组>=1;   score=(rh-rt)+0.5*冲突组
  C5 rt==1 & rh<1;                        score=(rt-rh)

输出:
  outputs/stage5/s57_e5_cases.json
  outputs/stage5/figures/e5_case{k}_*.png (GT/DP/Trans/Hard 四行)
用法: python scripts/s57_e5_cases.py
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
S5 = os.path.join(PROJECT_ROOT, "outputs", "stage5")
FIG_DIR = os.path.join(S5, "figures")

STRING_TAGS = ["1弦 e", "2弦 B", "3弦 G", "4弦 D", "5弦 A", "6弦 E"]
PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
C_GT, C_OK, C_BAD, C_CONF = "#4C72B0", "#2CA02C", "#D62728", "#FF0000"

CATS = [
    ("C1", "DP对_Trans错", "DP 对 / Transformer 错"),
    ("C2", "Trans对_DP错", "Transformer 对 / DP 错"),
    ("C3", "都错但可演奏", "两者都错但输出可演奏"),
    ("C4", "prior修复", "Prior 修复错误"),
    ("C5", "prior引入错误", "Prior 引入错误"),
]


def midi_name(m):
    return f"{PITCH_NAMES[m % 12]}{m // 12 - 1}"


def load_preds(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {tid: d["predictions"] for tid, d in data.items()}


def groups_order(evs):
    gm, order = {}, []
    for i, e in enumerate(evs):
        g = e["chord_group"]
        if g not in gm:
            gm[g] = []
            order.append(g)
        gm[g].append(i)
    return order, gm


def wstat(pred, idxs):
    evs = [pred[i] for i in idxs]
    n = len(evs)
    cor = sum(e["pred_string"] == e["true_string"] for e in evs)
    g = {}
    for e in evs:
        g.setdefault(e["chord_group"], []).append(e)
    nch = nconf = nexact = nspan = 0
    for ge in g.values():
        if len(ge) >= 2:
            nch += 1
            ss = [x["pred_string"] for x in ge]
            ff = [x["pred_fret"] for x in ge]
            nconf += len(ss) != len(set(ss))
            nexact += all(x["pred_string"] == x["true_string"] for x in ge)
            nspan += max(ff) - min(ff) > 4
    return {"n": n, "correct": cor, "rate": cor / n,
            "chord_groups": nch, "conflict_groups": nconf,
            "exact_groups": nexact, "span_violation_groups": nspan}


def music_features(events, idxs):
    """基于 GT 的窗口音乐学特征标注。"""
    evs = [events[i] for i in idxs]
    frets = [e["fret"] for e in evs]
    srt_f = sorted(frets)
    med_f = srt_f[len(srt_f) // 2] if len(srt_f) % 2 else \
        (srt_f[len(srt_f) // 2 - 1] + srt_f[len(srt_f) // 2]) / 2
    # 连续同弦
    run = best = 1
    for a, b in zip(evs, evs[1:]):
        run = run + 1 if a["string"] == b["string"] else 1
        best = max(best, run)
    # 音程跳进
    leaps = [abs(b["pitch"] - a["pitch"])
             for a, b in zip(evs, evs[1:])]
    # 和弦转换 (相邻和弦组音级集合变化) + 换把
    order, gm = groups_order(evs)
    changes = shifts = 0
    for ga, gb in zip(order, order[1:]):
        pca = {evs[i]["pitch"] % 12 for i in gm[ga]}
        pcb = {evs[i]["pitch"] % 12 for i in gm[gb]}
        changes += pca != pcb
        ma = sorted(evs[i]["fret"] for i in gm[ga])
        mb = sorted(evs[i]["fret"] for i in gm[gb])
        mda = ma[len(ma) // 2] if len(ma) % 2 else (ma[len(ma)//2-1]+ma[len(ma)//2])/2
        mdb = mb[len(mb) // 2] if len(mb) % 2 else (mb[len(mb)//2-1]+mb[len(mb)//2])/2
        shifts += abs(mdb - mda) >= 5
    return {
        "开放弦": any(f == 0 for f in frets),
        "高把位(中位品>=9)": med_f >= 9,
        "连续同弦(>=3连)": best >= 3,
        "音程跳进(>=7半音)": max(leaps, default=0) >= 7,
        "最大跳进半音": int(max(leaps, default=0)),
        "和弦转换": changes >= 1,
        "和弦转换次数": changes,
        "换把(相邻组中位品差>=5)": shifts >= 1,
        "GT中位品位": med_f,
    }


def plot_case(path, tid, events, idxs, win_groups, gmap, preds, stats,
              cat_title, feats):
    n_col = len(win_groups)
    fig, axes = plt.subplots(4, 1, figsize=(max(10.8, 2.5 * n_col + 2.0), 7.4),
                             sharex=True)
    fig.subplots_adjust(left=0.20, right=0.985, top=0.82, bottom=0.16,
                        hspace=0.4)
    in_win = set(idxs)

    def draw(ax, pev, label, skey, is_gt):
        ax.set_ylim(5.6, -0.6)
        ax.set_yticks(range(6))
        ax.set_yticklabels(STRING_TAGS, fontsize=9)
        ax.set_xlim(-0.62, n_col - 0.38)
        ax.grid(axis="y", color="0.9", lw=0.7, zorder=0)
        for sp in ax.spines.values():
            sp.set_color("0.7")
        for k, g in enumerate(win_groups):
            col = [pev[i] for i in gmap[g] if i in in_win]
            if k % 2 == 0:
                ax.axvspan(k - 0.46, k + 0.46, color="0.6", alpha=0.07,
                           zorder=0)
            if not is_gt:
                ss = [e["pred_string"] for e in col]
                if len(ss) >= 2 and len(ss) != len(set(ss)):
                    ax.add_patch(Rectangle((k - 0.46, -0.56), 0.92, 6.12,
                                           facecolor=C_CONF, alpha=0.08,
                                           edgecolor=C_CONF, ls="--", lw=1.3,
                                           zorder=1))
                    ax.text(k, -0.6, "同弦冲突", color=C_CONF, fontsize=8,
                            ha="center", va="bottom")
            seen = {}
            for e in col:
                s = e["string"] if is_gt else e["pred_string"]
                fret = e["fret"] if is_gt else e["pred_fret"]
                same = [x for x in col if (x["string" if is_gt else "pred_string"]) == s]
                dx = 0.0
                if not is_gt and len(same) >= 2:
                    pos = same.index(e)
                    dx = (pos - (len(same) - 1) / 2.0) * 0.2
                seen[s] = seen.get(s, 0) + 1
                color = C_GT if is_gt else (
                    C_OK if e["pred_string"] == e["true_string"] else C_BAD)
                ax.scatter([k + dx], [s], s=520, c=color, zorder=3,
                           edgecolors="white", linewidths=1.2)
                ax.text(k + dx, s, str(fret), color="white", fontsize=9,
                        ha="center", va="center", fontweight="bold", zorder=4)
        if is_gt:
            ax.set_ylabel("真实指法\nGT", rotation=0, ha="right", va="center",
                          fontsize=10.5, fontweight="bold", labelpad=12)
        else:
            st = stats[skey]
            ax.set_ylabel(
                f"{label}\n{st['correct']}/{st['n']}对 · 冲突{st['conflict_groups']}"
                f" · 整组{st['exact_groups']}/{st['chord_groups']}",
                rotation=0, ha="right", va="center", fontsize=9.5, labelpad=12)

    labels = [("最小移动 DP", "dp"), ("Transformer", "trans"),
              ("Trans+DP (hard)", "hard")]
    gt = [{"string": events[i]["string"], "fret": events[i]["fret"],
           "chord_group": events[i]["chord_group"], "pitch": events[i]["pitch"]}
          for i in range(len(events))]
    draw(axes[0], gt, "", "", True)
    for ax, (lab, key) in zip(axes[1:], labels):
        draw(ax, preds[key], lab, key, False)

    for k, g in enumerate(win_groups):
        ps = sorted(events[i]["pitch"] for i in gmap[g] if i in in_win)
        axes[0].text(k, -0.98, "/".join(midi_name(p) for p in ps),
                     ha="center", va="bottom", fontsize=8, color="0.25")
        t0 = min(events[i]["onset"] for i in gmap[g] if i in in_win)
        axes[-1].text(k, 5.72, f"{t0:.2f}s\n{len(ps)}音", ha="center",
                      va="top", fontsize=8, color="0.35")
    axes[0].set_ylim(5.6, -1.35)
    axes[-1].set_xticks(range(n_col))
    axes[-1].set_xticklabels([])
    axes[-1].set_xlabel("和弦组（按演奏时间从左到右）", fontsize=9,
                        color="0.3", labelpad=26)

    ev0 = events[idxs[0]]
    fig.suptitle(f"[E5 {cat_title}]  {tid}   player {ev0['player_id']} · "
                 f"{ev0['style']} · {ev0['mode']}   "
                 f"({events[idxs[0]]['onset']:.2f}–"
                 f"{events[idxs[-1]]['onset']:.2f}s, {len(idxs)}音/"
                 f"{n_col}组)",
                 fontsize=11.5, fontweight="bold", y=0.975)
    tags = "  ".join(k for k, v in feats.items()
                     if isinstance(v, bool) and v)
    fig.text(0.20, 0.895, f"音乐特征: {tags or '（无显著标签）'}",
             fontsize=9.5, color="0.25")
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_GT,
               markersize=11, label="GT"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_OK,
               markersize=11, label="弦正确"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_BAD,
               markersize=11, label="弦错误"),
        Rectangle((0, 0), 1, 1, facecolor=C_CONF, alpha=0.12,
                  edgecolor=C_CONF, ls="--", label="同弦冲突"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=9.5, bbox_to_anchor=(0.5, 0.012))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    tracks = load_tracks()
    tids = sorted(tracks)
    preds = {
        "dp": load_preds(os.path.join(S3, "min_motion_pred.json")),
        "trans": load_preds(os.path.join(S5, "trans_pred.json")),
        "hard": load_preds(os.path.join(S5, "transdp_pred.json")),
    }
    full_tm = {k: {t: track_metrics(preds[k][t]) for t in tids}
               for k in preds}

    # ---------- 总体发生率 ----------
    n_ev = a = b = c = both = 0
    pf = ph = 0
    n_grp = n_grp_tconf = n_grp_hconf = 0
    g_dp_only = g_tr_only = g_tfix_conflict = g_prior_harm = 0
    for t in tids:
        groups = {}
        for i, e in enumerate(preds["dp"][t]):
            groups.setdefault(e["chord_group"], []).append(i)
        for i in range(len(preds["dp"][t])):
            n_ev += 1
            xd = preds["dp"][t][i]["pred_string"] == preds["dp"][t][i]["true_string"]
            xt = preds["trans"][t][i]["pred_string"] == preds["trans"][t][i]["true_string"]
            xh = preds["hard"][t][i]["pred_string"] == preds["hard"][t][i]["true_string"]
            a += xd and not xt
            b += xt and not xd
            c += not xd and not xt
            both += xd and xt
            pf += (not xt) and xh
            ph += xt and (not xh)
        for gg, idxs in groups.items():
            if len(idxs) < 2:
                continue
            n_grp += 1
            def exact(k, ix):
                return all(preds[k][t][i]["pred_string"]
                           == preds[k][t][i]["true_string"] for i in ix)
            def conf(k, ix):
                ss = [preds[k][t][i]["pred_string"] for i in ix]
                return len(ss) != len(set(ss))
            ed, et, eh = exact("dp", idxs), exact("trans", idxs), exact("hard", idxs)
            cd, ct = conf("dp", idxs), conf("trans", idxs)
            n_grp_tconf += ct
            n_grp_hconf += conf("hard", idxs)
            g_dp_only += ed and not et
            g_tr_only += et and not ed
            g_tfix_conflict += ct and (not cd) and eh
            g_prior_harm += et and not eh
    pop = {
        "events": {"n": n_ev,
                   "dp_right_trans_wrong": a,
                   "trans_right_dp_wrong": b,
                   "both_wrong": c, "both_right": both,
                   "prior_fixed": pf, "prior_introduced": ph,
                   "prior_fix_per_harm": round(pf / ph, 3)},
        "chord_groups": {"n_multi_note": n_grp,
                         "trans_conflict_groups": n_grp_tconf,
                         "hard_conflict_groups": n_grp_hconf,
                         "dp_exact_trans_not": g_dp_only,
                         "trans_exact_dp_not": g_tr_only,
                         "trans_conflict_and_hard_exact": g_tfix_conflict,
                         "trans_exact_hard_not": g_prior_harm},
    }

    # ---------- 窗口枚举 ----------
    cands = {k: [] for k, _, _ in CATS}
    for t in tids:
        evs = tracks[t]
        order, gm = groups_order(evs)
        for ai in range(len(order)):
            for bi in range(ai, len(order)):
                idxs = [i for g in order[ai:bi + 1] for i in gm[g]]
                ng = bi - ai + 1
                if not (8 <= len(idxs) <= 18 and 2 <= ng <= 4):
                    continue
                st = {k: wstat(preds[k][t], idxs) for k in preds}
                d, tr, h = st["dp"]["rate"], st["trans"]["rate"], st["hard"]["rate"]
                kt = st["trans"]["conflict_groups"]
                rec0 = (t, order[ai], order[bi])
                if d == 1.0 and tr <= 0.60 and kt >= 1:
                    cands["C1"].append(((d - tr) + 0.5 * kt, *rec0))
                if tr == 1.0 and d <= 0.60:
                    cands["C2"].append((tr - d, *rec0))
                if d <= 0.85 and tr <= 0.85 and kt == 0 \
                        and st["dp"]["conflict_groups"] == 0:
                    cands["C3"].append(((1 - d) + (1 - tr), *rec0))
                if h == 1.0 and tr <= 0.75 and kt >= 1:
                    cands["C4"].append((h - tr + 0.5 * kt, *rec0))
                if tr == 1.0 and h < 1.0:
                    cands["C5"].append((tr - h, *rec0))

    # ---------- 选定 + 出图 ----------
    os.makedirs(FIG_DIR, exist_ok=True)
    chosen_out = {}
    for key, slug, title in CATS:
        # 分数降序, 同分时 tid / 起始组升序 => 确定性
        cands[key].sort(key=lambda x: (-x[0], x[1], x[2]))
        top5 = [{"score": round(s, 4), "track": t, "g_start": a0,
                 "g_end": b0} for s, t, a0, b0 in cands[key][:5]]
        s, tid, gs, ge = cands[key][0]
        evs = tracks[tid]
        order, gm = groups_order(evs)
        wg = order[order.index(gs):order.index(ge) + 1]
        idxs = [i for g in wg for i in gm[g]]
        stats = {k: wstat(preds[k][tid], idxs) for k in preds}
        feats = music_features(evs, idxs)
        png = os.path.join(FIG_DIR, f"e5_{key.lower()}_{slug}.png")
        plot_case(png, tid, evs, idxs, wg, gm,
                  {k: preds[k][tid] for k in preds}, stats,
                  f"{key} {title}", feats)
        chosen_out[key] = {
            "title": title, "n_candidate_windows": len(cands[key]),
            "selection_rule": {
                "C1": "rd==1 & rt<=0.60 & trans冲突>=1; score=(rd-rt)+0.5*冲突组",
                "C2": "rt==1 & rd<=0.60; score=(rt-rd)",
                "C3": "rd<=0.85 & rt<=0.85 & 双方冲突0; score=(1-rd)+(1-rt)",
                "C4": "rh==1 & rt<=0.75 & trans冲突>=1; score=(rh-rt)+0.5*冲突组",
                "C5": "rt==1 & rh<1; score=(rt-rh)",
            }[key],
            "tiebreak": "同分按 track_id、起始和弦组升序",
            "chosen": {"track": tid, "g_start": gs, "g_end": ge,
                       "event_idxs": idxs, "score": round(s, 4),
                       "window_stats": stats,
                       "full_track": {
                           k: {m: full_tm[k][tid][m]
                               for m in ("string_accuracy", "macro_f1",
                                         "conflict_rate", "chord_exact_acc")}
                           for k in preds},
                       "musical_features": feats,
                       "figure": os.path.relpath(png, PROJECT_ROOT)},
            "top5": top5,
        }
        print(f"{key} [{title}] 候选 {len(cands[key])} 个 -> {tid} "
              f"g{gs}..{ge}: DP {stats['dp']['correct']}/{stats['dp']['n']} "
              f"Trans {stats['trans']['correct']}/{stats['trans']['n']} "
              f"Hard {stats['hard']['correct']}/{stats['hard']['n']}")
        print(f"   {png}")

    out = {"scope": "S5.7 E5 disagreement cases; seed0 冻结预测",
           "window_protocol": "连续 2-4 个和弦组, 8-18 事件; r=窗口事件弦正确率",
           "population": pop, "cases": chosen_out}
    jpath = os.path.join(S5, "s57_e5_cases.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nsaved: {jpath}")
    print("\n事件级发生率:")
    for k in ("dp_right_trans_wrong", "trans_right_dp_wrong", "both_wrong",
              "both_right", "prior_fixed", "prior_introduced"):
        print(f"  {k}: {pop['events'][k]} ({pop['events'][k]/n_ev:.2%})")
    print("和弦组级:", pop["chord_groups"])


if __name__ == "__main__":
    main()
