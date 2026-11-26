"""S6-D: 上游 Audio -> MIDI 全量评价 (STAGE6_PLAN.md §5.1, §6 S6-D).

遍历 360 tracks (solo 180 + comp 180), 对每条 track:
  1. 用 50 ms 主协议跑 pitch-aware 一对一最小代价二分匹配 (复用 S6-C 冻结的
     :func:`evaluation.note_matching.match_notes`);
  2. 调 :func:`evaluation.end_to_end_metrics.note_metrics` 得上游 note P/R/F1、
     onset error median/P90、漏音率/额外音率;
  3. 调 :func:`evaluation.end_to_end_metrics.end_to_end_metrics` 得五类互斥
     错误分解 (此时未接入下游 string, cat4/cat5=0 是预期, S6-E 接入后补全).

聚合口径 (§5.5):
  - solo 为确认性主结果, comp 为探索性结果, 二者不合并;
  - track 等权平均 (跳过 None 即空输入);
  - 诊断按 player / lead sheet / style / 音符密度分桶, 仅作描述性诊断,
    不作为新的确认性假设.

敏感性 (§4.3): 20/30/50/100 ms 由
:func:`evaluation.note_matching.match_notes_sensitivity` 提供, 50 ms 为主结果,
其余仅事后敏感性, 不替换主协议.

不使用 test truth 调 threshold; 不删除空预测 track (指标记未定义而非删除).
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evaluation.end_to_end_metrics import (  # noqa: E402
    aggregate_tracks,
    end_to_end_metrics,
    note_metrics,
)
from evaluation.note_matching import (  # noqa: E402
    DEFAULT_ONSET_TOLERANCE,
    match_notes,
)
from evaluation.stage55_stats import lead_sheet_id  # noqa: E402

TRUTH_PATH = PROJECT_ROOT / "data/processed/events_all.jsonl"
GAPS_DIR = PROJECT_ROOT / "outputs/stage6/gaps_events"
OUT_DIR = PROJECT_ROOT / "outputs/stage6"
NOTE_METRICS_JSON = OUT_DIR / "note_metrics.json"
NOTE_METRICS_CSV = OUT_DIR / "note_metrics.csv"
SENSITIVITY_JSON = OUT_DIR / "onset_tolerance_sensitivity.json"
BREAKDOWN_CSV = OUT_DIR / "upstream_error_breakdown.csv"

# 主协议 50 ms; 20/30/100 ms 仅事后敏感性.
MAIN_TOLERANCE_SEC = DEFAULT_ONSET_TOLERANCE  # 0.05
SENSITIVITY_TOLERANCES_SEC = [0.02, 0.03, 0.05, 0.10]

# 音符密度分桶: 按 360 tracks 的 truth_count 四分位划分, 诊断用.
N_DENSITY_QUARTILES = 4


def load_truth_by_track() -> dict[str, list[dict]]:
    """从 events_all.jsonl 一次性载入并按 track_id 分组 (保持原顺序)."""
    by_track: dict[str, list[dict]] = defaultdict(list)
    with open(TRUTH_PATH, encoding="utf-8") as f:
        for line in f:
            ev = json.loads(line)
            by_track[ev["track_id"]].append(ev)
    return by_track


def load_gaps_events(track_id: str) -> list[dict]:
    cond = "solo" if track_id.endswith("_solo") else "comp"
    path = GAPS_DIR / cond / f"{track_id}.json"
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    return doc["events"]


def condition_of(track_id: str) -> str:
    return "solo" if track_id.endswith("_solo") else "comp"


def player_of(track_id: str) -> str:
    return track_id.split("_", 1)[0]


def style_of(truth_events: list[dict]) -> str:
    # truth_events 来自同一 track, style 字段一致.
    return truth_events[0].get("style", "unknown") if truth_events else "unknown"


def density_bucket(truth_count: int, q_bounds: list[float]) -> str:
    """按四分位边界把 truth_count 落入 Q1/Q2/Q3/Q4 桶."""
    for i, q in enumerate(q_bounds):
        if truth_count <= q:
            return f"Q{i+1}"
    return f"Q{len(q_bounds)+1}"


def _safe_mean(values: list[float]) -> float | None:
    vals = [v for v in values if v is not None]
    return float(statistics.mean(vals)) if vals else None


def _quantiles(values: list[float]) -> list[float]:
    """返回 [q1, q2, q3] 边界, 用于密度分桶诊断."""
    if not values:
        return [0.0, 0.0, 0.0]
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    # 与 numpy.percentile 一致 (linear interpolation).
    def _p(p):
        if n == 1:
            return float(sorted_vals[0])
        k = (n - 1) * p
        f = int(k)
        c = k - f
        if f + 1 < n:
            return float(sorted_vals[f] + (sorted_vals[f + 1] - sorted_vals[f]) * c)
        return float(sorted_vals[f])
    return [_p(0.25), _p(0.50), _p(0.75)]


def _per_track_breakdown_row(
    track_id: str, nm: dict, em: dict
) -> dict:
    """一行 upstream_error_breakdown.csv 的内容 (含原始计数 + 比例)."""
    truth_count = em["truth_count"]
    pred_count = em["pred_count"]
    bd = em["error_breakdown"]
    cat1 = bd["cat1_upstream_missed_truth"]
    cat2 = bd["cat2_upstream_extra_pred"]
    cat3t = bd["cat3_pitch_onset_unsat_truth"]
    cat3p = bd["cat3_pitch_onset_unsat_pred"]
    cat4 = bd["cat4_downstream_string_wrong"]
    cat5 = bd["cat5_fully_correct"]
    row = {
        "track_id": track_id,
        "condition": condition_of(track_id),
        "truth_count": truth_count,
        "pred_count": pred_count,
        "matched_count": em["matched_count"],
        "cat1_upstream_missed_truth": cat1,
        "cat2_upstream_extra_pred": cat2,
        "cat3_pitch_onset_unsat_truth": cat3t,
        "cat3_pitch_onset_unsat_pred": cat3p,
        "cat4_downstream_string_wrong": cat4,  # S6-D: 预期 0, S6-E 接入 string 后补全
        "cat5_fully_correct": cat5,            # S6-D: 预期 0, S6-E 接入 string 后补全
        "cat1_pct_of_truth": (cat1 / truth_count) if truth_count else None,
        "cat2_pct_of_pred": (cat2 / pred_count) if pred_count else None,
        "cat3_truth_pct_of_truth": (cat3t / truth_count) if truth_count else None,
        "cat3_pred_pct_of_pred": (cat3p / pred_count) if pred_count else None,
        "cat4_pct_of_matched": (cat4 / em["matched_count"]) if em["matched_count"] else None,
        "cat5_pct_of_matched": (cat5 / em["matched_count"]) if em["matched_count"] else None,
        "conservation_truth_side": em["conservation_audit"]["truth_side"],
        "conservation_pred_side": em["conservation_audit"]["pred_side"],
    }
    # 上游 note 指标也合并到 breakdown csv 便于人工查看.
    row.update({
        "note_precision": nm["note_precision"],
        "note_recall": nm["note_recall"],
        "note_f1": nm["note_f1"],
        "onset_error_median_sec": nm["onset_error_median_sec"],
        "onset_error_p90_sec": nm["onset_error_p90_sec"],
        "miss_rate": nm["miss_rate"],
        "extra_rate": nm["extra_rate"],
    })
    return row


def aggregate_condition(
    per_track: list[dict], note_only: list[dict]
) -> dict:
    """track 等权聚合一条 condition 的主指标 (跳过 None)."""
    agg = aggregate_tracks(note_only)
    # 补充 end_to_end 级聚合 (cat4/cat5 此时为 0, 但仍报告以便 S6-E 接入后对照).
    cat_keys = [
        "cat1_upstream_missed_truth",
        "cat2_upstream_extra_pred",
        "cat3_pitch_onset_unsat_truth",
        "cat3_pitch_onset_unsat_pred",
        "cat4_downstream_string_wrong",
        "cat5_fully_correct",
    ]
    cat_raw_means = {k: _safe_mean([r[k] for r in per_track]) for k in cat_keys}
    # track-balanced 比例 (按每 track 的 truth/pred 分母计算后等权平均).
    cat_pct_means = {
        "cat1_pct_of_truth_mean": _safe_mean(
            [r["cat1_pct_of_truth"] for r in per_track]),
        "cat2_pct_of_pred_mean": _safe_mean(
            [r["cat2_pct_of_pred"] for r in per_track]),
        "cat3_truth_pct_of_truth_mean": _safe_mean(
            [r["cat3_truth_pct_of_truth"] for r in per_track]),
        "cat3_pred_pct_of_pred_mean": _safe_mean(
            [r["cat3_pred_pct_of_pred"] for r in per_track]),
        "cat4_pct_of_matched_mean": _safe_mean(
            [r["cat4_pct_of_matched"] for r in per_track]),
        "cat5_pct_of_matched_mean": _safe_mean(
            [r["cat5_pct_of_matched"] for r in per_track]),
    }
    # onset error 聚合 (track 等权).
    onset_med = _safe_mean([r["onset_error_median_sec"] for r in per_track])
    onset_p90 = _safe_mean([r["onset_error_p90_sec"] for r in per_track])
    miss_rate = _safe_mean([r["miss_rate"] for r in per_track])
    extra_rate = _safe_mean([r["extra_rate"] for r in per_track])
    # 守恒性审计.
    n_conservation_ok = sum(
        1 for r in per_track
        if r["conservation_truth_side"] and r["conservation_pred_side"]
    )
    return {
        "n_tracks": len(per_track),
        "note_precision_mean": agg["note_precision_mean"],
        "note_recall_mean": agg["note_recall_mean"],
        "note_f1_mean": agg["note_f1_mean"],
        "onset_error_median_sec_mean": onset_med,
        "onset_error_p90_sec_mean": onset_p90,
        "miss_rate_mean": miss_rate,
        "extra_rate_mean": extra_rate,
        "cat_counts_mean": cat_raw_means,
        "cat_pct_mean": cat_pct_means,
        "conservation_pass_rate": (
            n_conservation_ok / len(per_track) if per_track else None
        ),
    }


def aggregate_diagnostic(
    per_track: list[dict], note_only: list[dict], key_fn, key_name: str
) -> list[dict]:
    """按 key_fn(track_row) 分组做诊断聚合 (仅描述性)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    groups_nm: dict[str, list[dict]] = defaultdict(list)
    for row, nm in zip(per_track, note_only):
        k = key_fn(row)
        groups[k].append(row)
        groups_nm[k].append(nm)
    out = []
    for k in sorted(groups.keys()):
        out.append({
            key_name: k,
            "n_tracks": len(groups[k]),
            **{kk: vv for kk, vv in aggregate_condition(groups[k], groups_nm[k]).items()
               if kk != "n_tracks"},
        })
    return out


def run_sensitivity(truth: list[dict], gaps: list[dict], track_id: str) -> dict:
    """20/30/50/100 ms 敏感性, 50 ms 为主."""
    out = {}
    for tol in SENSITIVITY_TOLERANCES_SEC:
        res = match_notes(truth, gaps, track_id=track_id, onset_tolerance=tol)
        nm = note_metrics(res)
        out[f"{int(tol * 1000)}ms"] = {
            "onset_tolerance_sec": tol,
            "is_main_protocol": tol == MAIN_TOLERANCE_SEC,
            "note_precision": nm["note_precision"],
            "note_recall": nm["note_recall"],
            "note_f1": nm["note_f1"],
            "matched_count": nm["matched_count"],
            "miss_rate": nm["miss_rate"],
            "extra_rate": nm["extra_rate"],
        }
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    truth_by_track = load_truth_by_track()

    # 仅对在 GAPS 全量产物中存在的 track 评价 (S6-B 已 PASS, 应为 360 条).
    gaps_track_ids: list[str] = []
    for cond in ("solo", "comp"):
        d = GAPS_DIR / cond
        for p in sorted(d.glob("*.json")):
            gaps_track_ids.append(p.stem)
    gaps_track_ids.sort()

    missing = [tid for tid in gaps_track_ids if tid not in truth_by_track]
    if missing:
        raise RuntimeError(
            f"S6-D 输入不一致: GAPS 产物中 {len(missing)} 条 track 在 truth "
            f"中不存在: {missing[:5]}..."
        )
    if len(gaps_track_ids) != 360:
        print(f"[warn] GAPS track 数 = {len(gaps_track_ids)} (预期 360)")

    # --- 主协议 (50 ms) 全量评价 ---
    per_track_rows: list[dict] = []
    per_track_note_metrics: list[dict] = []
    per_track_sensitivity: dict[str, dict] = {}
    n_empty_truth = 0
    n_empty_pred = 0
    n_conservation_fail = 0

    for tid in gaps_track_ids:
        truth = truth_by_track[tid]
        gaps = load_gaps_events(tid)
        if not truth:
            n_empty_truth += 1
        if not gaps:
            n_empty_pred += 1
        result = match_notes(
            truth, gaps, track_id=tid,
            onset_tolerance=MAIN_TOLERANCE_SEC,
        )
        nm = note_metrics(result)
        em = end_to_end_metrics(result, truth, gaps, annotated_pairs=None)
        row = _per_track_breakdown_row(tid, nm, em)
        per_track_rows.append(row)
        per_track_note_metrics.append(nm)
        per_track_sensitivity[tid] = run_sensitivity(truth, gaps, tid)
        if not (em["conservation_audit"]["truth_side"]
                and em["conservation_audit"]["pred_side"]):
            n_conservation_fail += 1

    # --- 按 condition 聚合 (solo 主表 + comp 探索表) ---
    solo_rows = [r for r in per_track_rows if r["condition"] == "solo"]
    comp_rows = [r for r in per_track_rows if r["condition"] == "comp"]
    solo_nm = [nm for nm, r in zip(per_track_note_metrics, per_track_rows)
               if r["condition"] == "solo"]
    comp_nm = [nm for nm, r in zip(per_track_note_metrics, per_track_rows)
               if r["condition"] == "comp"]
    solo_agg = aggregate_condition(solo_rows, solo_nm)
    comp_agg = aggregate_condition(comp_rows, comp_nm)

    # --- 诊断分桶 (仅描述性) ---
    # 计算 360 tracks 的 truth_count 四分位边界用于密度分桶.
    truth_counts = [r["truth_count"] for r in per_track_rows]
    q_bounds = _quantiles([float(c) for c in truth_counts])

    def _diag_key_player(row): return player_of(row["track_id"])
    def _diag_key_lead_sheet(row): return lead_sheet_id(row["track_id"])
    def _diag_key_style(row):
        # 从 per_track_row 拿不到 style, 需要从 truth events 取.
        # 这里 row 不含 style; 用 track_id 反查.
        return style_of(truth_by_track[row["track_id"]])
    def _diag_key_density(row):
        return density_bucket(row["truth_count"], q_bounds)

    diag_solo = {
        "by_player": aggregate_diagnostic(
            solo_rows, solo_nm, _diag_key_player, "player_id"),
        "by_lead_sheet": aggregate_diagnostic(
            solo_rows, solo_nm, _diag_key_lead_sheet, "lead_sheet_id"),
        "by_style": aggregate_diagnostic(
            solo_rows, solo_nm, _diag_key_style, "style"),
        "by_density_quartile": aggregate_diagnostic(
            solo_rows, solo_nm, _diag_key_density, "density_bucket"),
    }
    diag_comp = {
        "by_player": aggregate_diagnostic(
            comp_rows, comp_nm, _diag_key_player, "player_id"),
        "by_lead_sheet": aggregate_diagnostic(
            comp_rows, comp_nm, _diag_key_lead_sheet, "lead_sheet_id"),
        "by_style": aggregate_diagnostic(
            comp_rows, comp_nm, _diag_key_style, "style"),
        "by_density_quartile": aggregate_diagnostic(
            comp_rows, comp_nm, _diag_key_density, "density_bucket"),
    }

    # --- 敏感性聚合 (按 condition, track 等权) ---
    def _agg_sensitivity(rows: list[dict]) -> dict:
        out = {}
        for tol_ms in [f"{int(t * 1000)}ms" for t in SENSITIVITY_TOLERANCES_SEC]:
            ps = [per_track_sensitivity[r["track_id"]][tol_ms]["note_precision"]
                  for r in rows]
            rs = [per_track_sensitivity[r["track_id"]][tol_ms]["note_recall"]
                  for r in rows]
            fs = [per_track_sensitivity[r["track_id"]][tol_ms]["note_f1"]
                  for r in rows]
            out[tol_ms] = {
                "onset_tolerance_sec": int(tol_ms[:-2]) / 1000.0,
                "is_main_protocol": tol_ms == "50ms",
                "note_precision_mean": _safe_mean(ps),
                "note_recall_mean": _safe_mean(rs),
                "note_f1_mean": _safe_mean(fs),
            }
        return out

    sensitivity = {
        "main_protocol_ms": 50,
        "note": "20/30/100 ms 仅事后敏感性, 不替换 50 ms 主协议.",
        "solo": _agg_sensitivity(solo_rows),
        "comp": _agg_sensitivity(comp_rows),
    }

    # --- 落盘 ---
    note_metrics_json = {
        "stage": "S6-D",
        "onset_tolerance_sec": MAIN_TOLERANCE_SEC,
        "n_tracks_total": len(per_track_rows),
        "n_empty_truth_tracks": n_empty_truth,
        "n_empty_pred_tracks": n_empty_pred,
        "n_conservation_failures": n_conservation_fail,
        "density_quartile_bounds": {
            "q1": q_bounds[0], "q2": q_bounds[1], "q3": q_bounds[2],
            "note": "360 tracks truth_count 四分位边界, 用于诊断 by_density_quartile.",
        },
        "main_results": {
            "solo_confirmatory": solo_agg,
            "comp_exploratory": comp_agg,
        },
        "diagnostics_descriptive_only": {
            "solo": diag_solo,
            "comp": diag_comp,
        },
        "notes": [
            "solo 为确认性主结果; comp 为探索性结果, 二者不合并.",
            "cat4/cat5 在 S6-D 阶段为 0: string 未接入下游模型, "
            "S6-E 接入 annotated_pairs 后补全.",
            "诊断仅描述性, 不作为新的确认性假设.",
            "track 等权聚合, 跳过 None (空输入); cluster CI 留给 S6-F "
            "(paired_cluster_bootstrap).",
        ],
    }
    with open(NOTE_METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(note_metrics_json, f, indent=2, ensure_ascii=False)

    # CSV: per-track 主表 (上游 note 指标 + 五类错误计数 + 比例).
    fields = list(per_track_rows[0].keys())
    with open(NOTE_METRICS_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in per_track_rows:
            writer.writerow(row)

    with open(SENSITIVITY_JSON, "w", encoding="utf-8") as f:
        json.dump(sensitivity, f, indent=2, ensure_ascii=False)

    # upstream_error_breakdown.csv = note_metrics.csv 的错误分解子集,
    # 单独成表便于 S6-E/S6-F 直接读取.
    breakdown_fields = [
        "track_id", "condition", "truth_count", "pred_count", "matched_count",
        "cat1_upstream_missed_truth", "cat2_upstream_extra_pred",
        "cat3_pitch_onset_unsat_truth", "cat3_pitch_onset_unsat_pred",
        "cat4_downstream_string_wrong", "cat5_fully_correct",
        "cat1_pct_of_truth", "cat2_pct_of_pred",
        "cat3_truth_pct_of_truth", "cat3_pred_pct_of_pred",
        "cat4_pct_of_matched", "cat5_pct_of_matched",
        "conservation_truth_side", "conservation_pred_side",
    ]
    with open(BREAKDOWN_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=breakdown_fields, extrasaction="ignore")
        writer.writeheader()
        for row in per_track_rows:
            writer.writerow(row)

    # --- 摘要打印 ---
    print(f"wrote {NOTE_METRICS_JSON}")
    print(f"wrote {NOTE_METRICS_CSV}")
    print(f"wrote {SENSITIVITY_JSON}")
    print(f"wrote {BREAKDOWN_CSV}")
    print()
    print(f"=== S6-D 主结果 (50 ms 主协议, track 等权) ===")
    print(f"n_tracks: solo={solo_agg['n_tracks']} comp={comp_agg['n_tracks']}")
    print(f"  solo: P={solo_agg['note_precision_mean']:.4f} "
          f"R={solo_agg['note_recall_mean']:.4f} "
          f"F1={solo_agg['note_f1_mean']:.4f} "
          f"miss={solo_agg['miss_rate_mean']:.4f} "
          f"extra={solo_agg['extra_rate_mean']:.4f}")
    print(f"  comp: P={comp_agg['note_precision_mean']:.4f} "
          f"R={comp_agg['note_recall_mean']:.4f} "
          f"F1={comp_agg['note_f1_mean']:.4f} "
          f"miss={comp_agg['miss_rate_mean']:.4f} "
          f"extra={comp_agg['extra_rate_mean']:.4f}")
    print(f"onset err median: solo={solo_agg['onset_error_median_sec_mean']*1000:.2f} ms "
          f"comp={comp_agg['onset_error_median_sec_mean']*1000:.2f} ms")
    print(f"conservation pass: solo "
          f"{sum(1 for r in solo_rows if r['conservation_truth_side'] and r['conservation_pred_side'])}/{solo_agg['n_tracks']}, "
          f"comp "
          f"{sum(1 for r in comp_rows if r['conservation_truth_side'] and r['conservation_pred_side'])}/{comp_agg['n_tracks']}")
    if n_empty_truth or n_empty_pred:
        print(f"[warn] empty tracks: truth={n_empty_truth} pred={n_empty_pred}")
    if n_conservation_fail:
        print(f"[warn] conservation failures: {n_conservation_fail}")


if __name__ == "__main__":
    main()
