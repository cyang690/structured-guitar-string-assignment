"""S4.3: MLP baseline 训练循环（单 fold 单 seed）。

训练协议 (STAGE4_PLAN 4.3):
  - 损失: cross-entropy; 类别权重默认关闭 (--class_weight 供 S4.4 消融),
    权重定义 w_c = N / (6 * n_c), 仅作用于 train, val loss 始终不加权
  - 优化: AdamW, lr=1e-3, weight decay=1e-4, batch=4096 事件
  - 轮次: <=200 epoch, 早停看 val macro-F1 (patience=20), 恢复最优权重
  - 种子控制初始化 / Dropout / shuffle 顺序

用法: python scripts/train_mlp.py --fold 0 --seed 0 [--class_weight]
输出:
  checkpoints/stage4/mlp_fold{K}_seed{S}.pt            权重 + 配置 + 元数据
  outputs/stage4/curves/fold{K}_seed{S}_curves.json    逐 epoch 曲线数据
判据: fold 0 val macro-F1 > 0.453 (lowest-fret val 参考, 只看 val 不碰 test)
"""
import argparse
import copy
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.data_io import load_player_split, load_tracks  # noqa: E402
from evaluation.metrics import confusion_strings, macro_f1, string_accuracy  # noqa: E402
from features.event_features import featurize_events, feature_spec  # noqa: E402
from models.mlp import MLPModel  # noqa: E402

LF_VAL_MACRO_F1 = 0.453  # lowest-fret fold-0 val 参考线 (Stage 3)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="S4.3 MLP 训练 (单 fold 单 seed)")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--class_weight", action="store_true", help="启用类别权重 (S4.4 消融)")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def featurize_split(events: list[dict], device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    feats = featurize_events(events)
    pitch_index = torch.from_numpy(feats["pitch_index"]).to(device)
    continuous = torch.from_numpy(feats["continuous"]).to(device)
    labels = torch.tensor([int(e["string"]) for e in events], dtype=torch.long, device=device)
    return pitch_index, continuous, labels


def class_weights_from(labels: torch.Tensor) -> torch.Tensor:
    """w_c = N / (6 * n_c); 无事件弦回退为 1 (GuitarSet 六弦均有支撑, 防御性)。"""
    counts = torch.bincount(labels, minlength=6).float()
    weights = labels.numel() / (6.0 * counts.clamp(min=1.0))
    return weights


@torch.no_grad()
def evaluate(model: MLPModel, pitch: torch.Tensor, cont: torch.Tensor,
             labels: torch.Tensor) -> tuple[float, float, float]:
    """val 评估 (loss 不加权, 指标与 Stage 3 evaluation.metrics 同口径)。"""
    model.eval()
    logits = model(pitch, cont)
    loss = F.cross_entropy(logits, labels).item()
    pred = logits.argmax(dim=-1).cpu().tolist()
    C = confusion_strings(labels.cpu().tolist(), pred)
    return loss, string_accuracy(C), macro_f1(C)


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
    train_events = [ev for tid in split["train"] for ev in tracks[tid]]
    val_events = [ev for tid in split["val"] for ev in tracks[tid]]
    print(f"fold {args.fold}: train {len(train_events)} events / {len(split['train'])} tracks, "
          f"val {len(val_events)} events / {len(split['val'])} tracks "
          f"(val player {split['val_player']}, test player {split['test_player']} 未使用)")

    pitch_tr, cont_tr, lab_tr = featurize_split(train_events, device)
    pitch_va, cont_va, lab_va = featurize_split(val_events, device)
    train_weight = class_weights_from(lab_tr).to(device) if args.class_weight else None
    if args.class_weight:
        print(f"class weights: {train_weight.cpu().tolist()}")

    model = MLPModel().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    n_train = pitch_tr.numel()
    shuffle_gen = torch.Generator().manual_seed(args.seed)
    curves = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}
    best_f1, best_state, best_epoch, stale = -1.0, None, 0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=shuffle_gen)
        total, nb = 0.0, 0
        for i in range(0, n_train, args.batch_size):
            idx = perm[i:i + args.batch_size].to(device)
            logits = model(pitch_tr[idx], cont_tr[idx])
            loss = F.cross_entropy(logits, lab_tr[idx], weight=train_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            nb += 1

        val_loss, val_acc, val_f1 = evaluate(model, pitch_va, cont_va, lab_va)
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
    val_loss, val_acc, val_f1 = evaluate(model, pitch_va, cont_va, lab_va)
    elapsed = time.time() - t0
    print(f"\nbest epoch {best_epoch}: val_acc {val_acc:.4f}, val_macro_f1 {val_f1:.4f}, "
          f"{elapsed:.1f}s, device={device}")
    ok = val_f1 > LF_VAL_MACRO_F1
    print(f"S4.3 判据: val macro-F1 {val_f1:.4f} {'>' if ok else '<='} {LF_VAL_MACRO_F1} "
          f"(lowest-fret val) -> {'PASS' if ok else 'FAIL'}")

    tag = f"fold{args.fold}_seed{args.seed}" + ("_cw" if args.class_weight else "")
    ckpt_dir = os.path.join(PROJECT_ROOT, "checkpoints", "stage4")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt = {
        "tag": tag,
        "model_state": best_state,
        "config": model.config(),
        "feature_spec": feature_spec(),
        "fold": args.fold,
        "seed": args.seed,
        "class_weight": args.class_weight,
        "best_epoch": best_epoch,
        "val_metrics": {"val_loss": val_loss, "val_acc": val_acc, "val_macro_f1": val_f1},
        "train_args": vars(args),
        "command": " ".join(sys.argv),
    }
    ckpt_path = os.path.join(ckpt_dir, f"mlp_{tag}.pt")
    torch.save(ckpt, ckpt_path)

    curves_dir = os.path.join(PROJECT_ROOT, "outputs", "stage4", "curves")
    os.makedirs(curves_dir, exist_ok=True)
    curves["meta"] = {
        "tag": tag, "fold": args.fold, "seed": args.seed, "class_weight": args.class_weight,
        "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
        "best_val_acc": val_acc, "elapsed_sec": elapsed,
    }
    curves_path = os.path.join(curves_dir, f"{tag}_curves.json")
    with open(curves_path, "w", encoding="utf-8") as f:
        json.dump(curves, f, ensure_ascii=False)
    print(f"saved: {ckpt_path}\nsaved: {curves_path}")


if __name__ == "__main__":
    main()
