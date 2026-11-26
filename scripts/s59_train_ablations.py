"""S5.9 E3 消融训练：A2(去 chord_size) + A4(可学习 alpha), fold0 seed0。

A1(去上下文)=MLP 基线, A3(去DP先验)=纯 Transformer, 均有冻结预测不重训。
A2: 将 chord_size_norm(continuous index 3)置零, 其余特征/架构/协议不变。
A4: soft 融合训练, fused = neural_logits + softplus(raw_alpha) * log_p_dp,
    CE 在 fused logits 上, raw_alpha 随模型一起优化; 评价用学到的 alpha。

输出:
  checkpoints/stage5/e3/trans_fold0_seed0_ablate_chordsize.pt
  checkpoints/stage5/e3/trans_fold0_seed0_learnable_alpha.pt
  outputs/stage5/e3/curves/ablate_chordsize_curves.json
  outputs/stage5/e3/curves/learnable_alpha_curves.json
用法: python scripts/s59_train_ablations.py [--only A2|A4]
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.data_io import load_player_split, load_tracks  # noqa: E402
from baselines.dp_marginal import build_track_prior  # noqa: E402
from features.event_features import featurize_events  # noqa: E402
from features.sequence import (  # noqa: E402
    EVAL_STRIDE_EVENTS, MAX_WINDOW_EVENTS,
    SinusoidalPositionalEncoding, compute_gaps, split_windows,
)
from models.transformer import TransformerClassifier, compute_legal_mask_2d  # noqa: E402
from models.mlp import ILLEGAL_LOGIT  # noqa: E402
from evaluation.metrics import confusion_strings, macro_f1, string_accuracy  # noqa: E402

S3 = os.path.join(PROJECT_ROOT, "outputs", "stage3")
S5 = os.path.join(PROJECT_ROOT, "outputs", "stage5")
E3_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage5", "e3")
E3_CKPT = os.path.join(PROJECT_ROOT, "checkpoints", "stage5", "e3")
E3_CURVES = os.path.join(E3_DIR, "curves")
FOLD = 0
SEED = 0
MLP_VAL_MACRO_F1 = 0.6487


def prepare_windows(events, log_p_dp_track=None, legal_mask_track=None,
                    ablate_chord_size=False):
    """通用窗口准备, 支持 chord_size 消融和 DP 先验注入。"""
    n = len(events)
    if n == 0:
        return []
    chord_groups = [int(e.get("chord_group", 0)) for e in events]
    windows = split_windows(n, chord_groups, MAX_WINDOW_EVENTS, None)
    feats = featurize_events(events)
    if ablate_chord_size:
        feats["continuous"][:, 3] = 0.0
    gaps = compute_gaps(events)
    strings = np.array([e.get("string", 0) for e in events], dtype=np.int64)
    result = []
    for start, end in windows:
        w = {
            "pitch_index": feats["pitch_index"][start:end],
            "continuous": feats["continuous"][start:end].copy(),
            "gap": gaps[start:end],
            "string": strings[start:end],
        }
        if log_p_dp_track is not None:
            w["log_p_dp"] = log_p_dp_track[start:end]
            w["legal_dp"] = legal_mask_track[start:end]
        result.append(w)
    return result


def collate(windows_data, with_prior=False):
    max_len = max(len(w["pitch_index"]) for w in windows_data)
    B = len(windows_data)
    pitch = torch.full((B, max_len), 0, dtype=torch.long)
    cont = torch.zeros(B, max_len, 4, dtype=torch.float32)
    gap = torch.zeros(B, max_len, dtype=torch.float32)
    string = torch.zeros(B, max_len, dtype=torch.long)
    mask = torch.zeros(B, max_len, dtype=torch.bool)
    out = {"pitch_index": pitch, "continuous": cont, "gap": gap,
            "string": string, "mask": mask}
    if with_prior:
        out["log_p_dp"] = torch.zeros(B, max_len, 6, dtype=torch.float32)
        out["legal_dp"] = torch.zeros(B, max_len, 6, dtype=torch.bool)
    for i, w in enumerate(windows_data):
        wl = len(w["pitch_index"])
        out["pitch_index"][i, :wl] = torch.from_numpy(w["pitch_index"].astype(np.int64))
        out["continuous"][i, :wl] = torch.from_numpy(w["continuous"].astype(np.float32))
        out["gap"][i, :wl] = torch.from_numpy(w["gap"].astype(np.float32))
        out["string"][i, :wl] = torch.from_numpy(w["string"].astype(np.int64))
        out["mask"][i, :wl] = True
        if with_prior:
            out["log_p_dp"][i, :wl] = torch.from_numpy(w["log_p_dp"].astype(np.float32))
            out["legal_dp"][i, :wl] = torch.from_numpy(w["legal_dp"].astype(np.bool_))
    return out


@torch.no_grad()
def evaluate(model, tracks, tids, device, ablate_chord_size=False):
    """val 评估（重叠窗 + 概率合并）。"""
    from features.sequence import merge_window_predictions, prepare_track_windows
    model.eval()
    all_preds, all_labels = [], []
    total_loss, n_loss = 0.0, 0
    for tid in tids:
        events = tracks[tid]
        if not events:
            continue
        windows = prepare_track_windows(events, max_events=MAX_WINDOW_EVENTS,
                                        stride=EVAL_STRIDE_EVENTS)
        if ablate_chord_size:
            for w in windows:
                w["continuous"][:, 3] = 0.0
        if not windows:
            continue
        probs_list = []
        for w in windows:
            batch = collate([w])
            pitch = batch["pitch_index"].to(device)
            cont = batch["continuous"].to(device)
            gap = batch["gap"].to(device)
            mask = batch["mask"].to(device)
            string = batch["string"].to(device)
            logits = model(pitch, cont, gap, mask)
            probs = torch.softmax(logits, dim=-1)
            probs_list.append(probs[0, :len(w["pitch_index"])].cpu().numpy())
            valid = mask.reshape(-1)
            total_loss += F.cross_entropy(
                logits.reshape(-1, 6)[valid], string.reshape(-1)[valid],
                reduction="sum").item()
            n_loss += valid.sum().item()
        n_ev = len(events)
        chord_groups = [int(e.get("chord_group", 0)) for e in events]
        win_ranges = split_windows(n_ev, chord_groups, MAX_WINDOW_EVENTS, EVAL_STRIDE_EVENTS)
        merged = merge_window_predictions(probs_list, win_ranges, n_ev)
        preds = merged.argmax(axis=-1)
        labels = np.array([e.get("string", 0) for e in events])
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())
    C = confusion_strings(all_labels, all_preds)
    return total_loss / max(n_loss, 1), string_accuracy(C), macro_f1(C)


def load_dp_prior_per_track():
    """加载 Stage 3 DP 先验, 返回 {track_id: (log_p_dp, legal_mask)} 字典。"""
    path = os.path.join(S3, "dp_prior.npz")
    data = np.load(path, allow_pickle=True)
    tids = data["track_ids"]
    eidx = data["event_idx"]
    log_p = data["log_p_dp"]
    legal = data["legal_mask"]
    out = {}
    for tid in sorted(set(tids)):
        sel = np.where(tids == tid)[0]
        sel = sel[np.argsort(eidx[sel])]
        out[str(tid)] = (log_p[sel], legal[sel])
    return out


def train_a2(device):
    """A2: 去 chord_size, fold0 seed0。"""
    print("\n" + "=" * 60)
    print("  A2: ablate chord_size, fold0 seed0")
    print("=" * 60)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    split = load_player_split(FOLD)
    tracks = load_tracks()
    train_windows = []
    for tid in split["train"]:
        events = tracks[tid]
        if events:
            train_windows.extend(prepare_windows(events, ablate_chord_size=True))
    print(f"train {len(train_windows)} windows / {len(split['train'])} tracks, "
          f"val {len(split['val'])} tracks")

    model = TransformerClassifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n_w = len(train_windows)
    shuffle_gen = torch.Generator().manual_seed(SEED)
    curves = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}
    best_f1, best_state, best_ep, stale = -1.0, None, 0, 0
    t0 = time.time()

    for epoch in range(1, 201):
        model.train()
        perm = torch.randperm(n_w, generator=shuffle_gen)
        total, nb = 0.0, 0
        for i in range(0, n_w, 32):
            idx = perm[i:i + 32].tolist()
            batch = collate([train_windows[j] for j in idx])
            pitch = batch["pitch_index"].to(device)
            cont = batch["continuous"].to(device)
            gap = batch["gap"].to(device)
            mask = batch["mask"].to(device)
            string = batch["string"].to(device)
            logits = model(pitch, cont, gap, mask)
            valid = mask.reshape(-1)
            loss = F.cross_entropy(logits.reshape(-1, 6)[valid], string.reshape(-1)[valid])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            nb += 1

        vl, va, vf = evaluate(model, tracks, split["val"], device, ablate_chord_size=True)
        curves["epoch"].append(epoch)
        curves["train_loss"].append(total / nb)
        curves["val_loss"].append(vl)
        curves["val_acc"].append(va)
        curves["val_macro_f1"].append(vf)
        if vf > best_f1:
            best_f1, best_ep, stale = vf, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch <= 5 or epoch % 10 == 0 or stale == 0:
            print(f"epoch {epoch:3d}  train {total/nb:.4f}  val_l {vl:.4f}  "
                  f"val_acc {va:.4f}  val_mF1 {vf:.4f}"
                  + (f"  *best" if stale == 0 else f"  stale {stale}"))
        if stale >= 20:
            print(f"early stop epoch {epoch}")
            break

    model.load_state_dict(best_state)
    elapsed = time.time() - t0
    vl, va, vf = evaluate(model, tracks, split["val"], device, ablate_chord_size=True)
    print(f"best ep {best_ep}: val_acc {va:.4f} val_mF1 {vf:.4f} ({elapsed:.0f}s)")

    os.makedirs(E3_CKPT, exist_ok=True)
    os.makedirs(E3_CURVES, exist_ok=True)
    tag = f"fold{FOLD}_seed{SEED}_ablate_chordsize"
    torch.save({"tag": tag, "model_state": best_state,
                "config": model.config(), "fold": FOLD, "seed": SEED,
                "alpha": 0.0, "best_epoch": best_ep,
                "val_metrics": {"val_loss": vl, "val_acc": va, "val_macro_f1": vf},
                "ablation": "chord_size_zeroed"}, os.path.join(E3_CKPT, f"trans_{tag}.pt"))
    curves["meta"] = {"tag": tag, "best_epoch": best_ep,
                      "best_val_macro_f1": best_f1, "best_val_acc": va,
                      "elapsed_sec": elapsed}
    with open(os.path.join(E3_CURVES, f"{tag}_curves.json"), "w", encoding="utf-8") as f:
        json.dump(curves, f, ensure_ascii=False, indent=2)
    print(f"saved: trans_{tag}.pt")
    return model


def train_a4(device):
    """A4: 可学习 alpha soft 融合训练, fold0 seed0。"""
    print("\n" + "=" * 60)
    print("  A4: learnable alpha soft fusion, fold0 seed0")
    print("=" * 60)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    split = load_player_split(FOLD)
    tracks = load_tracks()
    with open(os.path.join(S3, "dp_weights.json"), encoding="utf-8") as f:
        w = json.load(f)["best_weights"]
    dp_prior = load_dp_prior_per_track()
    print(f"DP prior loaded: {len(dp_prior)} tracks")

    train_windows = []
    for tid in split["train"]:
        events = tracks[tid]
        if events:
            lp, lm = dp_prior[tid]
            train_windows.extend(prepare_windows(events, log_p_dp_track=lp,
                                                 legal_mask_track=lm))
    print(f"train {len(train_windows)} windows / {len(split['train'])} tracks, "
          f"val {len(split['val'])} tracks")

    model = TransformerClassifier().to(device)
    raw_alpha = torch.nn.Parameter(torch.tensor(0.0, device=device))  # softplus(0)=ln(2)≈0.69
    params = list(model.parameters()) + [raw_alpha]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    n_w = len(train_windows)
    shuffle_gen = torch.Generator().manual_seed(SEED)
    curves = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": [],
              "val_macro_f1": [], "alpha": []}
    best_f1, best_state, best_alpha, best_ep, stale = -1.0, None, None, 0, 0
    t0 = time.time()

    for epoch in range(1, 201):
        model.train()
        perm = torch.randperm(n_w, generator=shuffle_gen)
        total, nb = 0.0, 0
        for i in range(0, n_w, 32):
            idx = perm[i:i + 32].tolist()
            batch = collate([train_windows[j] for j in idx], with_prior=True)
            pitch = batch["pitch_index"].to(device)
            cont = batch["continuous"].to(device)
            gap = batch["gap"].to(device)
            mask = batch["mask"].to(device)
            string = batch["string"].to(device)
            log_p_dp = batch["log_p_dp"].to(device)
            legal_dp = batch["legal_dp"].to(device)

            logits = model(pitch, cont, gap, mask)  # (B, L, 6), illegal=-inf
            alpha = F.softplus(raw_alpha)
            # 安全融合: 非法位置先置 0 再加, 最后 mask
            log_p_dp_safe = torch.where(legal_dp, log_p_dp, torch.zeros_like(log_p_dp))
            fused = logits + alpha * log_p_dp_safe
            legal = compute_legal_mask_2d(pitch)  # (B, L, 6)
            fused = fused.masked_fill(~legal, ILLEGAL_LOGIT)
            valid = mask.reshape(-1)
            loss = F.cross_entropy(fused.reshape(-1, 6)[valid], string.reshape(-1)[valid])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            nb += 1

        vl, va, vf = evaluate(model, tracks, split["val"], device)
        alpha_val = F.softplus(raw_alpha).item()
        curves["epoch"].append(epoch)
        curves["train_loss"].append(total / nb)
        curves["val_loss"].append(vl)
        curves["val_acc"].append(va)
        curves["val_macro_f1"].append(vf)
        curves["alpha"].append(alpha_val)
        if vf > best_f1:
            best_f1, best_ep, stale = vf, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            best_alpha = alpha_val
        else:
            stale += 1
        if epoch <= 5 or epoch % 10 == 0 or stale == 0:
            print(f"epoch {epoch:3d}  train {total/nb:.4f}  val_l {vl:.4f}  "
                  f"val_acc {va:.4f}  val_mF1 {vf:.4f}  alpha={alpha_val:.4f}"
                  + (f"  *best" if stale == 0 else f"  stale {stale}"))
        if stale >= 20:
            print(f"early stop epoch {epoch}")
            break

    model.load_state_dict(best_state)
    elapsed = time.time() - t0
    vl, va, vf = evaluate(model, tracks, split["val"], device)
    print(f"best ep {best_ep}: val_acc {va:.4f} val_mF1 {vf:.4f} "
          f"alpha={best_alpha:.4f} ({elapsed:.0f}s)")

    tag = f"fold{FOLD}_seed{SEED}_learnable_alpha"
    torch.save({"tag": tag, "model_state": best_state,
                "config": model.config(), "fold": FOLD, "seed": SEED,
                "alpha": best_alpha, "best_epoch": best_ep,
                "val_metrics": {"val_loss": vl, "val_acc": va, "val_macro_f1": vf},
                "ablation": "learnable_alpha",
                "raw_alpha_state": raw_alpha.data.clone()}, 
               os.path.join(E3_CKPT, f"trans_{tag}.pt"))
    curves["meta"] = {"tag": tag, "best_epoch": best_ep,
                      "best_val_macro_f1": best_f1, "best_val_acc": va,
                      "learned_alpha": best_alpha, "elapsed_sec": elapsed}
    with open(os.path.join(E3_CURVES, f"{tag}_curves.json"), "w", encoding="utf-8") as f:
        json.dump(curves, f, ensure_ascii=False, indent=2)
    print(f"saved: trans_{tag}.pt  learned_alpha={best_alpha:.4f}")
    return model, best_alpha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["A2", "A4"], default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    os.makedirs(E3_CKPT, exist_ok=True)
    os.makedirs(E3_CURVES, exist_ok=True)

    if args.only in (None, "A2"):
        train_a2(args.device)
    if args.only in (None, "A4"):
        train_a4(args.device)
    print("\nE3 ablation training done.")


if __name__ == "__main__":
    main()
