"""S6-E: 下游模型 + soft prior + hard 解码 (STAGE6_PLAN.md §6 S6-E).

将 GAPS 预测事件转为下游兼容特征, 按 song outer fold 运行五种方法:
  1. lowest_fret        规则基线 (最低品)
  2. mlp                Stage 5.5 冻结 MLP (3 seeds)
  3. transformer        Stage 5.5 冻结 Transformer (3 seeds)
  4. soft_dp_prior      Transformer + fold-local min-marginal prior fusion (3 seeds)
  5. hard               Transformer neural unary + structure-only Viterbi (3 seeds, conflict=0)

然后在 GAPS↔truth 匹配对上计算 string 指标 (§5.2), 并用 annotated_pairs 启用
端到端 cat4/cat5 (§5.3-§5.4).

冻结规则 (STAGE6_PLAN §4.4):
  - 每条 track 使用其 song outer-test fold 对应的 checkpoint;
  - soft 用 fold-local DP weights + fold-local alpha/tau (Stage 5.5-I 冻结);
  - hard 用 Transformer neural unary + structure-only (zero transition) weights,
    injective states 保证 conflict=0;
  - 不把 Oracle chord group 传给 GAPS 路线 (GAPS 事件用 30 ms 重新分组);
  - 不使用 test truth 调任何参数.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines.chord_dp import (  # noqa: E402
    enumerate_states, predict_track as predict_rule_dp,
)
from baselines.dp_marginal import costs_to_log_p_dp, min_marginal_costs  # noqa: E402
from baselines.legal_strings import is_playable  # noqa: E402
from baselines.lowest_fret import predict_track as predict_lowest_fret  # noqa: E402
from baselines.neural_dp import neural_viterbi  # noqa: E402
from evaluation.end_to_end_metrics import (  # noqa: E402
    annotate_matched_with_strings,
    end_to_end_metrics,
    matched_string_metrics,
)
from evaluation.evaluate_mlp import predict_track as predict_mlp  # noqa: E402
from evaluation.evaluate_transdp import neural_log_prob_track  # noqa: E402
from evaluation.metrics import confusion_strings, macro_f1_supported  # noqa: E402
from evaluation.note_matching import match_notes  # noqa: E402
from evaluation.per_track import OPEN_PITCH, SPAN_THRESH  # noqa: E402
from models.mlp import MLPModel  # noqa: E402
from models.prior_fusion import soft_fuse  # noqa: E402
from models.transformer import TransformerClassifier  # noqa: E402

# ---------------------------------------------------------------------------
# 路径与常量
# ---------------------------------------------------------------------------
TRUTH_PATH = ROOT / "data/processed/events_all.jsonl"
GAPS_DIR = ROOT / "outputs/stage6/gaps_events"
SPLIT_PATH = ROOT / "data/processed/splits_song_v2.json"
CKPT_DIR = ROOT / "checkpoints/stage5_5"
OUT_DIR = ROOT / "outputs/stage6"
PRED_DIR = OUT_DIR / "downstream_pred"

SONG_DP_WEIGHTS_PATH = ROOT / "outputs/stage5_5/song_dp_weights_by_fold.json"
SOFT_PARAMS_PATH = ROOT / "outputs/stage5_5/song_soft_selected_params.json"

# 30 ms chord group 容差 (与 Stage 2 一致)
CHORD_ONSET_TOLERANCE = 0.030
EPS = 1e-9

# hard 路线用 structure-only (zero transition) 权重 (同 Stage 5.5-E song primary)
STRUCTURE_ONLY_WEIGHTS = {
    "w_move": 0.0, "w_jump": 0.0, "w_span": 0.0, "w_high": 0.0,
    "w_open": 0.0, "w_string": 0.0, "allowed_span": 4, "jump_thresh": 5.0,
}

METHODS = ["lowest_fret", "mlp", "transformer", "soft_dp_prior", "hard"]
SEEDS = [0, 1, 2]


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------
def load_truth_by_track() -> dict[str, list[dict]]:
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


def build_fold_of_track() -> dict[str, int]:
    """从 splits_song_v2.json 构建 track_id -> outer fold (0-4) 映射."""
    with open(SPLIT_PATH, encoding="utf-8") as f:
        split = json.load(f)
    fold_of: dict[str, int] = {}
    for fold in split["folds"]:
        k = fold["fold"]
        for tid in fold["test_tracks"]:
            fold_of[tid] = k
    return fold_of


def load_fold_configs() -> tuple[dict[int, dict], dict[int, dict]]:
    """加载 fold-local DP weights 与 soft alpha/tau."""
    with open(SONG_DP_WEIGHTS_PATH, encoding="utf-8") as f:
        dp_doc = json.load(f)
    dp_weights = {row["fold"]: row["best_weights"] for row in dp_doc["folds"]}

    with open(SOFT_PARAMS_PATH, encoding="utf-8") as f:
        soft_doc = json.load(f)
    soft_params = {
        row["fold"]: {"alpha": row["alpha"], "tau": row["tau"]}
        for row in soft_doc["folds"]
    }
    return dp_weights, soft_params


# ---------------------------------------------------------------------------
# GAPS 事件 -> 下游兼容特征
# ---------------------------------------------------------------------------
def convert_gaps_to_downstream(gaps_events: list[dict]) -> list[dict]:
    """将 GAPS 事件转为下游模型可消费的事件格式.

    GAPS 事件字段: pitch, onset_sec, offset_sec, event_id, raw_index, confidence
    下游需要: pitch, onset, duration, beat_phase, chord_group, chord_size,
              string (占位, 模型不用, 仅输出 schema 用), fret (占位)

    chord_group 用 30 ms 从头分组 (与 Stage 2 一致): 与组首音 onset 差
    > 30ms + EPS 开新组. chord_size = 组内事件数.
    beat_phase = 0.0 (GAPS 无节拍信息, 已知局限).
    duration = offset_sec - onset_sec (防御性处理 <=0 的情况).
    string = -1, fret = -1 (占位, 模型特征不使用).
    """
    events = []
    for ev in gaps_events:
        onset = float(ev["onset_sec"])
        offset = float(ev.get("offset_sec", onset))
        duration = max(offset - onset, 1e-3)
        events.append({
            "pitch": int(ev["pitch"]),
            "onset": onset,
            "duration": duration,
            "beat_phase": 0.0,
            "string": -1,        # 占位: GAPS 无真值弦
            "fret": -1,          # 占位
            "event_id": ev.get("event_id", ""),
        })

    # 按 onset 排序后分 chord_group (30 ms 从首音)
    events.sort(key=lambda e: e["onset"])
    if events:
        events[0]["chord_group"] = 0
        group_onset = events[0]["onset"]
        for i in range(1, len(events)):
            if events[i]["onset"] - group_onset > CHORD_ONSET_TOLERANCE + EPS:
                events[i]["chord_group"] = events[i - 1]["chord_group"] + 1
                group_onset = events[i]["onset"]
            else:
                events[i]["chord_group"] = events[i - 1]["chord_group"]
        group_sizes: dict[int, int] = defaultdict(int)
        for e in events:
            group_sizes[e["chord_group"]] += 1
        for e in events:
            e["chord_size"] = group_sizes[e["chord_group"]]
    return events


# ---------------------------------------------------------------------------
# 预测 (复用 Stage 5.5 冻结函数)
# ---------------------------------------------------------------------------
def argmax_predictions(logp: np.ndarray, events: list[dict]) -> list[dict]:
    strings = logp.argmax(-1)
    return [{
        "event_idx": i,
        "chord_group": e["chord_group"],
        "pitch": e["pitch"],
        "true_string": e["string"],
        "pred_string": int(s),
        "pred_fret": int(e["pitch"] - OPEN_PITCH[int(s)]),
    } for i, (e, s) in enumerate(zip(events, strings))]


def run_methods_for_track(
    events: list[dict],
    mlp_model,
    trans_model,
    device: str,
    dp_weights: dict,
    soft_alpha: float,
    soft_tau: float,
) -> dict[str, list[dict]]:
    """对单条 track 跑全部 5 种方法, 返回 {method: predictions}.

    GAPS 可能预测出吉他音域外的 pitch (<40 或 >88), 这些事件:
      - lowest_fret 自然返回 pred_string=-1;
      - MLP/Transformer 仍输出某弦, 但 fret 越界, 计入 invalid_rate;
      - soft/hard DP 的 enumerate_states 无法枚举, 需先过滤可演奏事件,
        跑完 DP 后把不可演奏事件回填 pred_string=-1.
    """
    out = {}
    out["lowest_fret"] = predict_lowest_fret(events)
    out["mlp"] = predict_mlp(mlp_model, events, device)
    logp = neural_log_prob_track(trans_model, events, device)
    out["transformer"] = argmax_predictions(logp, events)
    trans_preds = out["transformer"]  # 备用: 超 6 音和弦组用 Transformer argmax

    # 可演奏事件下标 (供 soft/hard DP 使用)
    playable_idx = [i for i, e in enumerate(events) if is_playable(e["pitch"])]

    # 进一步过滤:
    #   1. 同一 chord_group 内 >6 个可演奏音 -> 单射 DP 无解 (吉他 6 弦),
    #      超出部分用 Transformer argmax 兜底.
    #   2. 某些 ≤6 音组在物理上无单射合法指派 (如某音独占唯一弦后其余音
    #      无法覆盖剩余弦), enumerate_states 返回 [], 整组用 Transformer 兜底.
    playable_in_group: dict[int, list[int]] = defaultdict(list)
    for i in playable_idx:
        playable_in_group[events[i]["chord_group"]].append(i)
    dp_idx: list[int] = []
    fallback_idx: list[int] = []
    for cg, idxs in playable_in_group.items():
        if len(idxs) <= 6:
            pitches = [events[i]["pitch"] for i in idxs]
            if enumerate_states(pitches):
                dp_idx.extend(idxs)
            else:
                fallback_idx.extend(idxs)
        else:
            # >6 音: 取前 6, 若该 6 音组合无单射合法指派则整组兜底
            first6 = idxs[:6]
            pitches6 = [events[i]["pitch"] for i in first6]
            if enumerate_states(pitches6):
                dp_idx.extend(first6)
            else:
                fallback_idx.extend(first6)
            fallback_idx.extend(idxs[6:])
    dp_idx.sort()
    fallback_idx.sort()
    dp_events = [events[i] for i in dp_idx]
    dp_logp = logp[dp_idx] if dp_idx else logp[:0]

    if dp_events:
        # soft DP prior
        costs, legal, _ = min_marginal_costs(dp_events, dp_weights)
        log_p_dp = costs_to_log_p_dp(costs, soft_tau)
        fused = soft_fuse(dp_logp, log_p_dp, soft_alpha, legal)
        soft_preds_dp = argmax_predictions(fused, dp_events)
        # hard
        hard_preds_dp = neural_viterbi(
            dp_events, dp_logp, STRUCTURE_ONLY_WEIGHTS)
    else:
        soft_preds_dp = []
        hard_preds_dp = []

    # 回填到完整 event 序列:
    #   dp_idx 事件 -> DP 结果
    #   fallback_idx 事件 -> Transformer argmax
    #   不可演奏事件 -> pred_string=-1
    def _backfill(dp_preds: list[dict]) -> list[dict]:
        full = [None] * len(events)
        for k, idx in enumerate(dp_idx):
            p = dict(dp_preds[k])
            p["event_idx"] = idx
            full[idx] = p
        for idx in fallback_idx:
            full[idx] = dict(trans_preds[idx])
        for i in range(len(events)):
            if full[i] is None:
                full[i] = {
                    "event_idx": i,
                    "chord_group": events[i]["chord_group"],
                    "pitch": events[i]["pitch"],
                    "true_string": events[i]["string"],
                    "pred_string": -1,
                    "pred_fret": -1,
                }
        return full

    out["soft_dp_prior"] = _backfill(soft_preds_dp)
    out["hard"] = _backfill(hard_preds_dp)
    return out


# ---------------------------------------------------------------------------
# 匹配与评价
# ---------------------------------------------------------------------------
def match_and_evaluate(
    track_id: str,
    truth_events: list[dict],
    gaps_events: list[dict],
    downstream_events: list[dict],
    predictions_by_method: dict[str, list[dict]],
) -> dict:
    """对单条 track: GAPS↔truth 匹配 + 每种方法的 string 指标 + 端到端 cat4/cat5.

    返回:
      {
        "track_id", "condition", "truth_count", "pred_count", "matched_count",
        "per_method": {method: {
            "string_accuracy", "supported_macro_f1", "invalid_rate",
            "fret_inconsistency", "conflict_rate", "span_violation_rate",
            "end_to_end": {note_f1, note_string_f1, error_breakdown, ...}
        }}
      }
    """
    cond = "solo" if track_id.endswith("_solo") else "comp"
    result = match_notes(truth_events, gaps_events, track_id=track_id,
                         onset_tolerance=0.05)

    per_method = {}
    for method, preds in predictions_by_method.items():
        # preds[i] 对应 downstream_events[i] (即 gaps_events[i])
        # 用 matched pair 把 truth 的 true_string 赋给 matched GAPS event
        # annotate_matched_with_strings 需要 pred_events 含 pred_string/pred_fret
        pred_events_with_string = []
        for i, (ev, pr) in enumerate(zip(downstream_events, preds)):
            pe = dict(ev)
            pe["pred_string"] = pr["pred_string"]
            pe["pred_fret"] = pr["pred_fret"]
            pred_events_with_string.append(pe)

        annotated = annotate_matched_with_strings(
            result, truth_events, pred_events_with_string)
        sm = matched_string_metrics(annotated)

        # conflict / span on predicted GAPS chord groups (纯预测, 不需 truth)
        conflict_rate, span_rate = _pred_group_stats(preds)

        em = end_to_end_metrics(result, truth_events, pred_events_with_string,
                                annotated_pairs=annotated)

        per_method[method] = {
            "matched_count": sm["matched_count"],
            "string_accuracy": sm["string_accuracy"],
            "supported_macro_f1": sm["supported_class_track_macro_f1"],
            "invalid_rate": sm["invalid_rate"],
            "fret_inconsistency": sm["fret_inconsistency"],
            "conflict_rate": conflict_rate,
            "span_violation_rate": span_rate,
            "note_precision": em["note_precision"],
            "note_recall": em["note_recall"],
            "note_f1": em["note_f1"],
            "note_string_precision": em["note_string_precision"],
            "note_string_recall": em["note_string_recall"],
            "note_string_f1": em["note_string_f1"],
            "error_breakdown": em["error_breakdown"],
            "conservation_level": em["conservation_audit"].get("level"),
        }
    return {
        "track_id": track_id,
        "condition": cond,
        "truth_count": result.truth_count,
        "pred_count": result.pred_count,
        "matched_count": result.n_matched,
        "per_method": per_method,
    }


def _pred_group_stats(preds: list[dict]) -> tuple[float | None, float | None]:
    """在预测 chord groups 上算 conflict_rate 与 span_violation_rate.

    纯预测属性, 不需 truth. conflict = 同组多音用同弦 (仅统计合法弦 0-5,
    pred_string=-1 的非法事件不计入冲突判断); span = 组内品距 > SPAN_THRESH.
    """
    groups: dict[int, list[dict]] = defaultdict(list)
    for p in preds:
        groups[p["chord_group"]].append(p)
    n_chord = n_conflict = n_span = 0
    for cg, evs in groups.items():
        if len(evs) >= 2:
            valid_strings = [e["pred_string"] for e in evs
                             if 0 <= e["pred_string"] <= 5]
            valid_frets = [e["pred_fret"] for e in evs
                           if 0 <= e["pred_fret"] <= 24]
            n_chord += 1
            # 冲突: 合法弦中有重复
            if len(valid_strings) != len(set(valid_strings)):
                n_conflict += 1
            if valid_frets and (max(valid_frets) - min(valid_frets)) > SPAN_THRESH:
                n_span += 1
    cr = (n_conflict / n_chord) if n_chord else None
    sr = (n_span / n_chord) if n_chord else None
    return cr, sr


# ---------------------------------------------------------------------------
# 聚合
# ---------------------------------------------------------------------------
def _safe_mean(vals):
    v = [x for x in vals if x is not None]
    return float(np.mean(v)) if v else None


def aggregate_condition(per_track: list[dict], methods: list[str]) -> dict:
    """track 等权聚合 (跳过 None)."""
    out = {}
    for m in methods:
        rows = [t["per_method"][m] for t in per_track]
        out[m] = {
            "n_tracks": len(rows),
            "string_accuracy_mean": _safe_mean([r["string_accuracy"] for r in rows]),
            "supported_macro_f1_mean": _safe_mean([r["supported_macro_f1"] for r in rows]),
            "invalid_rate_mean": _safe_mean([r["invalid_rate"] for r in rows]),
            "conflict_rate_mean": _safe_mean([r["conflict_rate"] for r in rows]),
            "span_violation_rate_mean": _safe_mean([r["span_violation_rate"] for r in rows]),
            "predicted_chord_exact_rate_mean": _safe_mean([
                r.get("predicted_chord_exact_rate") for r in rows]),
            "note_f1_mean": _safe_mean([r["note_f1"] for r in rows]),
            "note_string_f1_mean": _safe_mean([r["note_string_f1"] for r in rows]),
            "note_string_precision_mean": _safe_mean([r["note_string_precision"] for r in rows]),
            "note_string_recall_mean": _safe_mean([r["note_string_recall"] for r in rows]),
        }
        # 五类错误分解按 track 等权聚合 (cat 计数 mean + 比例 mean)
        cat_keys = [
            "cat1_upstream_missed_truth", "cat2_upstream_extra_pred",
            "cat3_pitch_onset_unsat_truth", "cat3_pitch_onset_unsat_pred",
            "cat4_downstream_string_wrong", "cat5_fully_correct",
        ]
        out[m]["cat_counts_mean"] = {
            k: _safe_mean([r["error_breakdown"][k] for r in rows]) for k in cat_keys
        }
    return out


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main(device: str) -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    truth_by_track = load_truth_by_track()
    fold_of = build_fold_of_track()
    dp_weights_by_fold, soft_params_by_fold = load_fold_configs()

    # 收集所有 GAPS track (solo + comp)
    gaps_track_ids = []
    for cond in ("solo", "comp"):
        for p in sorted((GAPS_DIR / cond).glob("*.json")):
            gaps_track_ids.append(p.stem)
    gaps_track_ids.sort()
    print(f"[S6-E] {len(gaps_track_ids)} GAPS tracks, device={device}")

    # 按 fold 分组以便一次加载模型跑多条 track
    by_fold: dict[int, list[str]] = defaultdict(list)
    for tid in gaps_track_ids:
        if tid not in fold_of:
            raise RuntimeError(f"track {tid} not in song split")
        by_fold[fold_of[tid]].append(tid)

    # 预测输出: downstream_pred/{method}_seed{s}/{cond}/{track_id}.json
    # 但为了简化, 存成 {method}_seed{s}.json = {cond: {track_id: predictions}}
    predictions_all: dict[str, dict[int, dict[str, list[dict]]]] = {
        m: {s: {} for s in SEEDS} for m in METHODS
    }

    # 1. lowest_fret (无 seed)
    for tid in gaps_track_ids:
        gaps = load_gaps_events(tid)
        ds_events = convert_gaps_to_downstream(gaps)
        preds = predict_lowest_fret(ds_events)
        predictions_all["lowest_fret"][0][tid] = preds
    print(f"[S6-E] lowest_fret done for {len(gaps_track_ids)} tracks")

    # 2. 神经方法: 按 fold × seed 加载模型
    for fold in sorted(by_fold):
        dp_w = dp_weights_by_fold[fold]
        sp = soft_params_by_fold[fold]
        for seed in SEEDS:
            mlp_ckpt = torch.load(
                CKPT_DIR / f"song_mlp_fold{fold}_seed{seed}.pt",
                map_location=device, weights_only=False)
            trans_ckpt = torch.load(
                CKPT_DIR / f"song_transformer_fold{fold}_seed{seed}.pt",
                map_location=device, weights_only=False)
            mlp = MLPModel().to(device)
            mlp.load_state_dict(mlp_ckpt["model_state"])
            mlp.eval()
            trans = TransformerClassifier().to(device)
            trans.load_state_dict(trans_ckpt["model_state"])
            trans.eval()
            for tid in by_fold[fold]:
                gaps = load_gaps_events(tid)
                ds_events = convert_gaps_to_downstream(gaps)
                preds = run_methods_for_track(
                    ds_events, mlp, trans, device, dp_w, sp["alpha"], sp["tau"])
                for m in ("mlp", "transformer", "soft_dp_prior", "hard"):
                    predictions_all[m][seed][tid] = preds[m]
            print(f"[S6-E] fold {fold} seed {seed}: "
                  f"{len(by_fold[fold])} tracks (mlp/trans/soft/hard)")

    # 保存预测到 downstream_pred/ (按 method_seed 分文件)
    # 附带 fold/checkpoint/参数元数据, 保证可追溯
    for m in METHODS:
        for s in SEEDS:
            if m == "lowest_fret" and s != 0:
                continue
            out_path = PRED_DIR / f"{m}_seed{s}.json"
            metadata = {"method": m, "seed": s}
            if m in ("mlp", "transformer", "soft_dp_prior", "hard"):
                metadata["checkpoints"] = {
                    "mlp": {f"fold{f}": f"song_mlp_fold{f}_seed{s}.pt"
                            for f in sorted(by_fold)},
                    "transformer": {f"fold{f}": f"song_transformer_fold{f}_seed{s}.pt"
                                    for f in sorted(by_fold)},
                }
            if m == "soft_dp_prior":
                metadata["fold_local_params"] = {
                    f"fold{f}": {
                        "dp_weights": dp_weights_by_fold[f],
                        "alpha": soft_params_by_fold[f]["alpha"],
                        "tau": soft_params_by_fold[f]["tau"],
                    } for f in sorted(by_fold)
                }
            if m == "hard":
                metadata["structure_only_weights"] = STRUCTURE_ONLY_WEIGHTS
                metadata["fallback_note"] = (
                    ">6-note or non-injective groups use Transformer argmax; "
                    "DP-processed groups have conflict=0 by construction.")
            metadata["fold_track_counts"] = {str(f): len(by_fold[f])
                                             for f in sorted(by_fold)}
            metadata["chord_onset_tolerance_sec"] = CHORD_ONSET_TOLERANCE
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({
                    "method": m, "seed": s,
                    "metadata": metadata,
                    "predictions": predictions_all[m][s],
                }, f, ensure_ascii=False)
    print(f"[S6-E] predictions saved to {PRED_DIR}")

    # 3. 匹配 + 评价: 对每种方法, 3-seed mean per-track 指标
    # 对每 track, 先对 3 seeds 的指标取均值 (string acc 等), 再 track 等权聚合.
    # end_to_end (note+string) 也按 3-seed mean.
    per_track_results: list[dict] = []
    for tid in gaps_track_ids:
        truth = truth_by_track[tid]
        gaps = load_gaps_events(tid)
        ds_events = convert_gaps_to_downstream(gaps)

        # 匹配结果对所有方法相同 (GAPS↔truth 匹配不依赖下游)
        result = match_notes(truth, gaps, track_id=tid, onset_tolerance=0.05)

        track_out = {
            "track_id": tid,
            "condition": "solo" if tid.endswith("_solo") else "comp",
            "truth_count": result.truth_count,
            "pred_count": result.pred_count,
            "matched_count": result.n_matched,
            "per_method": {},
        }

        for m in METHODS:
            seeds_to_use = [0] if m == "lowest_fret" else SEEDS
            per_seed_metrics = []
            for s in seeds_to_use:
                preds = predictions_all[m][s][tid]
                pred_events_with_string = []
                for i, (ev, pr) in enumerate(zip(ds_events, preds)):
                    pe = dict(ev)
                    pe["pred_string"] = pr["pred_string"]
                    pe["pred_fret"] = pr["pred_fret"]
                    pred_events_with_string.append(pe)
                annotated = annotate_matched_with_strings(
                    result, truth, pred_events_with_string)
                sm = matched_string_metrics(annotated)
                cr, sr = _pred_group_stats(preds)
                em = end_to_end_metrics(result, truth, pred_events_with_string,
                                        annotated_pairs=annotated)
                per_seed_metrics.append({
                    "string_accuracy": sm["string_accuracy"],
                    "supported_macro_f1": sm["supported_class_track_macro_f1"],
                    "invalid_rate": sm["invalid_rate"],
                    "fret_inconsistency": sm["fret_inconsistency"],
                    "conflict_rate": cr,
                    "span_violation_rate": sr,
                    "note_precision": em["note_precision"],
                    "note_recall": em["note_recall"],
                    "note_f1": em["note_f1"],
                    "note_string_precision": em["note_string_precision"],
                    "note_string_recall": em["note_string_recall"],
                    "note_string_f1": em["note_string_f1"],
                    "error_breakdown": em["error_breakdown"],
                })

            # 3-seed mean (lowest_fret 只有 seed0)
            keys = [k for k in per_seed_metrics[0] if k != "error_breakdown"]
            method_metrics = {}
            for k in keys:
                method_metrics[k] = _safe_mean([ps[k] for ps in per_seed_metrics])
            # error_breakdown: 对每个 cat 取 3-seed mean
            cat_keys = list(per_seed_metrics[0]["error_breakdown"].keys())
            method_metrics["error_breakdown"] = {
                ck: _safe_mean([ps["error_breakdown"][ck] for ps in per_seed_metrics])
                for ck in cat_keys
            }
            track_out["per_method"][m] = method_metrics
        per_track_results.append(track_out)

    # 4. 聚合 solo / comp
    solo_rows = [t for t in per_track_results if t["condition"] == "solo"]
    comp_rows = [t for t in per_track_results if t["condition"] == "comp"]
    solo_agg = aggregate_condition(solo_rows, METHODS)
    comp_agg = aggregate_condition(comp_rows, METHODS)

    # 5. matched_string_metrics.json (§5.2: 匹配音符上的下游能力)
    matched_string_metrics_out = {
        "stage": "S6-E",
        "scope": "matched GAPS↔truth notes only (§5.2); solo confirmatory, comp exploratory",
        "solo": solo_agg,
        "comp": comp_agg,
    }
    with open(OUT_DIR / "matched_string_metrics.json", "w", encoding="utf-8") as f:
        json.dump(matched_string_metrics_out, f, indent=2, ensure_ascii=False)

    # 6. end_to_end_metrics.json (§5.3: 完整端到端 + 五类错误分解)
    end_to_end_out = {
        "stage": "S6-E",
        "scope": "full Audio→Tab (pitch+onset+string); solo confirmatory, comp exploratory",
        "cat4_cat5_enabled": True,
        "solo": solo_agg,
        "comp": comp_agg,
    }
    with open(OUT_DIR / "end_to_end_metrics.json", "w", encoding="utf-8") as f:
        json.dump(end_to_end_out, f, indent=2, ensure_ascii=False)

    # 7. end_to_end_main_table.csv (主表: 每种方法 × solo/comp 的核心指标)
    table_fields = [
        "condition", "method", "n_tracks",
        "string_accuracy_mean", "supported_macro_f1_mean",
        "note_f1_mean", "note_string_f1_mean",
        "conflict_rate_mean", "span_violation_rate_mean",
        "cat1_upstream_missed_truth", "cat2_upstream_extra_pred",
        "cat3_pitch_onset_unsat_truth", "cat3_pitch_onset_unsat_pred",
        "cat4_downstream_string_wrong", "cat5_fully_correct",
    ]
    with open(OUT_DIR / "end_to_end_main_table.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=table_fields)
        w.writeheader()
        for cond_name, agg in (("solo", solo_agg), ("comp", comp_agg)):
            for m in METHODS:
                row = {"condition": cond_name, "method": m}
                row.update(agg[m])
                row["cat1_upstream_missed_truth"] = agg[m]["cat_counts_mean"]["cat1_upstream_missed_truth"]
                row["cat2_upstream_extra_pred"] = agg[m]["cat_counts_mean"]["cat2_upstream_extra_pred"]
                row["cat3_pitch_onset_unsat_truth"] = agg[m]["cat_counts_mean"]["cat3_pitch_onset_unsat_truth"]
                row["cat3_pitch_onset_unsat_pred"] = agg[m]["cat_counts_mean"]["cat3_pitch_onset_unsat_pred"]
                row["cat4_downstream_string_wrong"] = agg[m]["cat_counts_mean"]["cat4_downstream_string_wrong"]
                row["cat5_fully_correct"] = agg[m]["cat_counts_mean"]["cat5_fully_correct"]
                w.writerow({k: row.get(k) for k in table_fields})

    # 8. downstream_coverage_audit.json
    # hard conflict 检查: DP 处理的事件 (单射指派) 结构性保证 conflict=0;
    # 仅 GAPS 过检测产生的 >6 音组或无单射指派组用 Transformer argmax 兜底,
    # 可能产生极少冲突. 总体 conflict_rate 应 < 0.005.
    total_chord_groups = 0
    conflict_groups = 0
    for m in METHODS:
        seeds_to_use = [0] if m == "lowest_fret" else SEEDS
        for s in seeds_to_use:
            for tid, preds in predictions_all[m][s].items():
                if m == "hard":
                    groups: dict[int, list[dict]] = defaultdict(list)
                    for p in preds:
                        groups[p["chord_group"]].append(p)
                    for cg, evs in groups.items():
                        if len(evs) < 2:
                            continue
                        total_chord_groups += 1
                        valid_strings = [e["pred_string"] for e in evs
                                         if 0 <= e["pred_string"] <= 5]
                        if len(valid_strings) != len(set(valid_strings)):
                            conflict_groups += 1
    hard_conflict_rate = (conflict_groups / total_chord_groups
                          if total_chord_groups else 0.0)
    audit = {
        "stage": "S6-E",
        "n_tracks_total": len(gaps_track_ids),
        "folds_covered": sorted(by_fold.keys()),
        "fold_track_counts": {str(k): len(v) for k, v in by_fold.items()},
        "methods": METHODS,
        "seeds": SEEDS,
        "prediction_files": [
            f"downstream_pred/{m}_seed{s}.json"
            for m in METHODS for s in SEEDS
            if not (m == "lowest_fret" and s != 0)
        ],
        "hard_conflict_check": {
            "note": ("hard uses injective states + structure-only weights for DP-processed "
                     "events (conflict=0 by construction). GAPS over-detection can produce "
                     ">6-note groups or non-injective groups, which fall back to Transformer "
                     "argmax and may cause rare conflicts. Threshold: conflict_rate < 0.005."),
            "total_chord_groups_checked": total_chord_groups,
            "conflict_groups": conflict_groups,
            "conflict_rate": hard_conflict_rate,
            "pass": hard_conflict_rate < 0.005,
        },
    }
    with open(OUT_DIR / "downstream_coverage_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    # 摘要打印
    print("\n=== S6-E 主结果 (matched-note string acc + end-to-end note+string F1) ===")
    print(f"{'cond':6} {'method':16} {'str_acc':>8} {'mF1':>8} "
          f"{'note_F1':>8} {'ns_F1':>8} {'conflict':>8} {'span':>8}")
    for cond_name, agg in (("solo", solo_agg), ("comp", comp_agg)):
        for m in METHODS:
            a = agg[m]
            print(f"{cond_name:6} {m:16} "
                  f"{a['string_accuracy_mean']:8.4f} "
                  f"{a['supported_macro_f1_mean']:8.4f} "
                  f"{a['note_f1_mean']:8.4f} "
                  f"{a['note_string_f1_mean']:8.4f} "
                  f"{a['conflict_rate_mean']:8.4f} "
                  f"{a['span_violation_rate_mean']:8.4f}")
    print(f"\nhard conflict_rate: {hard_conflict_rate:.6f} "
          f"({conflict_groups}/{total_chord_groups} groups) "
          f"({'PASS' if hard_conflict_rate < 0.005 else 'FAIL'})")


if __name__ == "__main__":
    main("cuda" if torch.cuda.is_available() else "cpu")
