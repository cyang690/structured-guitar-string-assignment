"""S5.3: Transformer 弦位分类器训练循环（单 fold 单 seed, alpha=0 纯 Transformer）。

训练协议 (STAGE5_PLAN §4.4):
  - 损失: cross-entropy (不加权, S4.4 已决策), pad 位置不进损失
  - 优化: AdamW lr=1e-3, weight decay=1e-4, batch=32 窗
  - 轮次: ≤200 epoch, 早停看 val macro-F1 (patience=20), 恢复最优权重
  - 种子控制初始化 / Dropout / shuffle 顺序; cudnn deterministic
  - 训练窗: 非重叠 (group 对齐, ≤128 事件), 评价窗: stride=64 重叠 + 概率平均

用法: python scripts/train_transformer.py --fold 0 --seed 0
输出:
  checkpoints/stage5/trans_fold{K}_seed{S}.pt
  outputs/stage5/curves/fold{K}_seed{S}_curves.json
判据: fold 0 val macro-F1 > 0.6487 (MLP fold0 val 3-seed mean 参照)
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
from evaluation.metrics import confusion_strings, macro_f1, string_accuracy  # noqa: E402
from features.sequence import (  # noqa: E402
    EVAL_STRIDE_EVENTS, MAX_WINDOW_EVENTS,
    collate_windows, merge_window_predictions, prepare_track_windows,
    split_windows,
)
from models.transformer import TransformerClassifier  # noqa: E402

MLP_VAL_MACRO_F1 = 0.6487  # MLP fold0 val 3-seed mean 参照线


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="S5.3 Transformer 训练 (单 fold 单 seed)")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch_windows", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    # S5.8 E2 数据效率: 用嵌套 track 子集训练（默认 None = S5.3/5.4 全量协议, 路径不变）
    p.add_argument("--subset_manifest", type=str, default=None,
                   help="E2 子集清单 json (e2_subsets.json); 默认 None 全量")
    p.add_argument("--level", type=int, default=None,
                   help="E2 数据档位 10/25/50 (配合 --subset_manifest)")
    return p.parse_args()


@torch.no_grad()
def evaluate(model: TransformerClassifier, tracks: dict, track_ids: list[str],
             device: str) -> tuple[float, float, float]:
    """val 评估：重叠窗 + 概率平均合并后 argmax。

    val_loss 用逐窗原始 logits 的 CE 均值（不经过概率合并），
    与训练 loss 口径一致；预测用合并概率 argmax。
    """
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []
    total_loss = 0.0
    n_loss_events = 0
    for tid in track_ids:
        events = tracks[tid]
        if not events:
            continue
        windows = prepare_track_windows(events, max_events=MAX_WINDOW_EVENTS,
                                        stride=EVAL_STRIDE_EVENTS)
        if not windows:
            continue
        probs_list = []
        for w in windows:
            batch = collate_windows([w])
            pitch = batch["pitch_index"].to(device)
            cont = batch["continuous"].to(device)
            gap = batch["gap"].to(device)
            mask = batch["mask"].to(device)
            string = batch["string"].to(device)
            logits = model(pitch, cont, gap, mask)
            probs = torch.softmax(logits, dim=-1)
            probs_list.append(probs[0, :len(w["pitch_index"])].cpu().numpy())
            # loss: 原始 logits 上 CE（仅有效位置）
            valid = mask.reshape(-1)
            total_loss += F.cross_entropy(
                logits.reshape(-1, 6)[valid], string.reshape(-1)[valid],
                reduction="sum",
            ).item()
            n_loss_events += valid.sum().item()
        # 合并概率 → argmax
        n_ev = len(events)
        chord_groups = [int(e.get("chord_group", 0)) for e in events]
        win_ranges = split_windows(n_ev, chord_groups, MAX_WINDOW_EVENTS, EVAL_STRIDE_EVENTS)
        merged = merge_window_predictions(probs_list, win_ranges, n_ev)
        preds = merged.argmax(axis=-1)
        labels = np.array([e.get("string", 0) for e in events])
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    C = confusion_strings(all_labels, all_preds)
    return total_loss / max(n_loss_events, 1), string_accuracy(C), macro_f1(C)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = args.device
    t0 = time.time()

    split = load_player_split(args.fold)
    tracks = load_tracks()

    # S5.8 E2: 可选嵌套 track 子集（默认全量, 与 S5.3/5.4 冻结协议一致）
    subset_meta = None
    train_tids = split["train"]
    if args.subset_manifest is not None:
        if args.level is None:
            raise ValueError("--subset_manifest 需要配合 --level 10/25/50")
        with open(args.subset_manifest, encoding="utf-8") as f:
            manifest = json.load(f)
        train_tids = manifest["folds"][str(args.fold)]["levels"][str(args.level)]["tracks"]
        if not set(train_tids) <= set(split["train"]):
            raise ValueError(f"E2 子集含非本 fold train track (fold {args.fold})")
        subset_meta = {"manifest": os.path.basename(args.subset_manifest),
                       "level_pct": args.level, "n_train_tracks": len(train_tids)}
        print(f"[E2] level {args.level}%: 仅用 {len(train_tids)} train tracks "
              f"(全量 {len(split['train'])})")

    # 训练窗：非重叠
    train_windows = []
    for tid in train_tids:
        events = tracks[tid]
        if events:
            train_windows.extend(prepare_track_windows(events, stride=None))

    print(f"fold {args.fold}: train {len(train_windows)} windows / {len(train_tids)} tracks, "
          f"val {len(split['val'])} tracks "
          f"(val player {split['val_player']}, test player {split['test_player']} 未使用)")

    model = TransformerClassifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    n_windows = len(train_windows)
    shuffle_gen = torch.Generator().manual_seed(args.seed)
    curves = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}
    best_f1, best_state, best_epoch, stale = -1.0, None, 0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_windows, generator=shuffle_gen)
        total, nb = 0.0, 0
        for i in range(0, n_windows, args.batch_windows):
            idx = perm[i:i + args.batch_windows].tolist()
            batch_windows = [train_windows[j] for j in idx]
            batch = collate_windows(batch_windows)
            pitch = batch["pitch_index"].to(device)
            cont = batch["continuous"].to(device)
            gap = batch["gap"].to(device)
            mask = batch["mask"].to(device)
            string = batch["string"].to(device)

            logits = model(pitch, cont, gap, mask)  # (B, L, 6)
            # 只对有效位置计损失
            valid = mask.reshape(-1)
            loss = F.cross_entropy(logits.reshape(-1, 6)[valid], string.reshape(-1)[valid])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            nb += 1

        val_loss, val_acc, val_f1 = evaluate(model, tracks, split["val"], device)
        curves["epoch"].append(epoch)
        curves["train_loss"].append(total / nb)
        curves["val_loss"].append(val_loss)
        curves["val_acc"].append(val_acc)
        curves["val_macro_f1"].append(val_f1)

        if val_f1 > best_f1:
            best_f1, best_epoch, stale = val_f1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch <= 5 or epoch % 10 == 0 or stale == 0:
            print(f"epoch {epoch:3d}  train_loss {total / nb:.4f}  val_loss {val_loss:.4f}  "
                  f"val_acc {val_acc:.4f}  val_macro_f1 {val_f1:.4f}"
                  + (f"  *best (epoch {best_epoch})" if stale == 0 else f"  stale {stale}"))
        if stale >= args.patience:
            print(f"early stop at epoch {epoch} (val macro-F1 已 {args.patience} epoch 无提升)")
            break

    model.load_state_dict(best_state)
    val_loss, val_acc, val_f1 = evaluate(model, tracks, split["val"], device)
    elapsed = time.time() - t0
    print(f"\nbest epoch {best_epoch}: val_acc {val_acc:.4f}, val_macro_f1 {val_f1:.4f}, "
          f"{elapsed:.1f}s, device={device}")
    ok = val_f1 > MLP_VAL_MACRO_F1
    print(f"S5.3 判据: val macro-F1 {val_f1:.4f} {'>' if ok else '<='} {MLP_VAL_MACRO_F1} "
          f"(MLP fold0 val) -> {'PASS' if ok else 'FAIL'}")

    tag = f"fold{args.fold}_seed{args.seed}"
    ckpt_dir = os.path.join(PROJECT_ROOT, "checkpoints", "stage5")
    curves_dir = os.path.join(PROJECT_ROOT, "outputs", "stage5", "curves")
    if subset_meta is not None:  # S5.8 E2: 独立目录, 不触碰 S5.4 冻结产物
        tag += f"_p{subset_meta['level_pct']}"
        ckpt_dir = os.path.join(ckpt_dir, "e2")
        curves_dir = os.path.join(PROJECT_ROOT, "outputs", "stage5", "e2", "curves")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt = {
        "tag": tag,
        "model_state": best_state,
        "config": model.config(),
        "fold": args.fold,
        "seed": args.seed,
        "alpha": 0.0,
        "best_epoch": best_epoch,
        "val_metrics": {"val_loss": val_loss, "val_acc": val_acc, "val_macro_f1": val_f1},
        "train_args": vars(args),
        "e2_subset": subset_meta,
        "command": " ".join(sys.argv),
    }
    ckpt_path = os.path.join(ckpt_dir, f"trans_{tag}.pt")
    torch.save(ckpt, ckpt_path)

    os.makedirs(curves_dir, exist_ok=True)
    curves["meta"] = {
        "tag": tag, "fold": args.fold, "seed": args.seed,
        "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
        "best_val_acc": val_acc, "elapsed_sec": elapsed,
    }
    curves_path = os.path.join(curves_dir, f"{tag}_curves.json")
    with open(curves_path, "w", encoding="utf-8") as f:
        json.dump(curves, f, ensure_ascii=False)
    print(f"saved: {ckpt_path}\nsaved: {curves_path}")


if __name__ == "__main__":
    main()
