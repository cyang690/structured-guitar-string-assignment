"""S2.5: 生成分布图和审计表。

输出:
- outputs/stage2/distributions.png: 4 子图 (弦频率/品位分布/序列长度/和弦比例)
- outputs/stage2/audit.csv: 每段一行的统计
- outputs/stage2/chord_stats.csv: 和弦组级别统计
"""
import json
import os
from pathlib import Path
import csv
from collections import defaultdict, Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
EVENTS_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "events_all.jsonl")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage2")
OPEN_PITCH = [64, 59, 55, 50, 45, 40]
STRING_NAMES = ["E4(0)", "B3(1)", "G3(2)", "D3(3)", "A2(4)", "E2(5)"]


def load_events():
    events = []
    with open(EVENTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            events.append(json.loads(line))
    return events


def build_track_stats(events):
    """按 track 聚合统计。"""
    track_data = defaultdict(lambda: {
        "n_events": 0, "n_chord_groups": set(), "chord_sizes": [],
        "pitches": [], "strings": [], "frets": [], "onsets": [],
    })
    for ev in events:
        tid = ev["track_id"]
        td = track_data[tid]
        td["n_events"] += 1
        td["n_chord_groups"].add(ev["chord_group"])
        td["chord_sizes"].append(ev["chord_size"])
        td["pitches"].append(ev["pitch"])
        td["strings"].append(ev["string"])
        td["frets"].append(ev["fret"])
        td["onsets"].append(ev["onset"])

    # 转成行
    rows = []
    for tid in sorted(track_data.keys()):
        td = track_data[tid]
        # 从第一个事件取元信息
        first_ev = next(e for e in events if e["track_id"] == tid)
        n_cg = len(td["n_chord_groups"])
        n_chords = sum(1 for s in td["chord_sizes"] if s > 1)
        rows.append({
            "track_id": tid,
            "player_id": first_ev["player_id"],
            "mode": first_ev["mode"],
            "style": first_ev["style"],
            "n_events": td["n_events"],
            "n_chord_groups": n_cg,
            "n_chord_notes": n_chords,
            "chord_ratio": round(n_chords / td["n_events"], 4),
            "pitch_min": min(td["pitches"]),
            "pitch_max": max(td["pitches"]),
            "fret_min": min(td["frets"]),
            "fret_max": max(td["frets"]),
            "duration": round(max(td["onsets"]) + 0.5, 2),  # 粗略总时长
            "avg_chord_size": round(np.mean(td["chord_sizes"]), 2),
        })
    return rows


def build_chord_stats(events):
    """按 chord_group 聚合统计。"""
    groups = defaultdict(list)
    for ev in events:
        key = (ev["track_id"], ev["chord_group"])
        groups[key].append(ev)

    rows = []
    for (tid, cg), evs in sorted(groups.items()):
        evs.sort(key=lambda x: x["string"])
        strings = [e["string"] for e in evs]
        frets = [e["fret"] for e in evs]
        pitches = [e["pitch"] for e in evs]
        span = max(frets) - min(frets) if frets else 0
        rows.append({
            "track_id": tid,
            "chord_group": cg,
            "chord_size": len(evs),
            "onset": evs[0]["onset"],
            "pitch_min": min(pitches),
            "pitch_max": max(pitches),
            "fret_min": min(frets),
            "fret_max": max(frets),
            "fret_span": span,
            "strings": "|".join(map(str, strings)),
        })
    return rows


def plot_distributions(events, track_rows):
    """生成 4 子图分布图。"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("GuitarSet Distribution Analysis", fontsize=14, fontweight="bold")

    # 子图 1: 弦频率
    ax = axes[0, 0]
    string_counts = Counter(ev["string"] for ev in events)
    bars = ax.bar(range(6), [string_counts[s] for s in range(6)],
                  color=["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#3498db", "#9b59b6"])
    ax.set_xticks(range(6))
    ax.set_xticklabels(STRING_NAMES)
    ax.set_xlabel("String")
    ax.set_ylabel("Event Count")
    ax.set_title("String Distribution")
    for bar, cnt in zip(bars, [string_counts[s] for s in range(6)]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                f"{cnt}\n({cnt/len(events)*100:.1f}%)", ha="center", fontsize=9)

    # 子图 2: 品位分布
    ax = axes[0, 1]
    fret_counts = Counter(ev["fret"] for ev in events)
    frets = sorted(fret_counts.keys())
    ax.bar(frets, [fret_counts[f] for f in frets], color="#3498db", edgecolor="black")
    ax.set_xlabel("Fret")
    ax.set_ylabel("Event Count")
    ax.set_title(f"Fret Distribution (range {min(frets)}-{max(frets)})")
    ax.set_xticks(range(0, max(frets)+1, 2))

    # 子图 3: 序列长度 (每段事件数)
    ax = axes[1, 0]
    seq_lens = [r["n_events"] for r in track_rows]
    ax.hist(seq_lens, bins=30, color="#2ecc71", edgecolor="black")
    ax.axvline(np.mean(seq_lens), color="red", linestyle="--", label=f"Mean={np.mean(seq_lens):.1f}")
    ax.axvline(np.median(seq_lens), color="orange", linestyle="--", label=f"Median={np.median(seq_lens):.0f}")
    ax.set_xlabel("Events per Track")
    ax.set_ylabel("Track Count")
    ax.set_title("Sequence Length Distribution")
    ax.legend()

    # 子图 4: 和弦比例 (solo vs comp)
    ax = axes[1, 1]
    solo_chord = [r["chord_ratio"] for r in track_rows if r["mode"] == "solo"]
    comp_chord = [r["chord_ratio"] for r in track_rows if r["mode"] == "comp"]
    ax.hist([solo_chord, comp_chord], bins=20, label=["solo", "comp"],
            color=["#3498db", "#e74c3c"], edgecolor="black", alpha=0.7)
    ax.set_xlabel("Chord Note Ratio")
    ax.set_ylabel("Track Count")
    ax.set_title("Chord Ratio: solo vs comp")
    ax.legend()

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "distributions.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  写入 {out_path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("S2.5: 生成分布图和审计表")
    print("=" * 60)

    events = load_events()
    print(f"总事件数: {len(events)}")

    # 按段统计
    track_rows = build_track_stats(events)
    audit_path = os.path.join(OUTPUT_DIR, "audit.csv")
    with open(audit_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(track_rows[0].keys()))
        writer.writeheader()
        writer.writerows(track_rows)
    print(f"  写入 {audit_path}: {len(track_rows)} 段")

    # 按和弦组统计
    chord_rows = build_chord_stats(events)
    chord_path = os.path.join(OUTPUT_DIR, "chord_stats.csv")
    with open(chord_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(chord_rows[0].keys()))
        writer.writeheader()
        writer.writerows(chord_rows)
    print(f"  写入 {chord_path}: {len(chord_rows)} 个和弦组")

    # 分布图
    plot_distributions(events, track_rows)

    # 打印汇总
    print("\n--- 汇总统计 ---")
    print(f"总段数: {len(track_rows)}")
    print(f"总事件数: {len(events)}")
    print(f"总和弦组数: {len(chord_rows)}")

    # 和弦组大小分布
    cs_dist = Counter(r["chord_size"] for r in chord_rows)
    print("\n和弦组大小分布:")
    for sz in sorted(cs_dist.keys()):
        print(f"  size={sz}: {cs_dist[sz]} 组 ({cs_dist[sz]/len(chord_rows)*100:.1f}%)")

    # 和弦组跨度分布
    spans = [r["fret_span"] for r in chord_rows]
    print(f"\n和弦组品位跨度: mean={np.mean(spans):.2f}, median={np.median(spans):.0f}, max={max(spans)}")
    span_dist = Counter(spans)
    for sp in sorted(span_dist.keys())[:8]:
        print(f"  span={sp}: {span_dist[sp]} 组 ({span_dist[sp]/len(chord_rows)*100:.1f}%)")

    # 每段事件数统计
    seq_lens = [r["n_events"] for r in track_rows]
    print(f"\n每段事件数: min={min(seq_lens)}, max={max(seq_lens)}, "
          f"mean={np.mean(seq_lens):.1f}, median={np.median(seq_lens):.0f}")

    # solo vs comp
    solo_lens = [r["n_events"] for r in track_rows if r["mode"] == "solo"]
    comp_lens = [r["n_events"] for r in track_rows if r["mode"] == "comp"]
    print(f"  solo: mean={np.mean(solo_lens):.1f}, median={np.median(solo_lens):.0f}")
    print(f"  comp: mean={np.mean(comp_lens):.1f}, median={np.median(comp_lens):.0f}")

    print("\n" + "=" * 60)
    print("S2.5 完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
