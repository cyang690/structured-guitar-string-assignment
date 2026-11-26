"""S4.13a: pitch embedding dim 16/32/64 敏感性 (fold 0 val × 3 seed)。

STAGE4_PLAN §4.1 括号要求 / §10 S4.13：
  - 只用 fold 0 val，不碰 test；其余超参与冻结协议完全一致
  - dim=32 自检：必须逐位复现冻结的 fold0 三 seed 结果 (seed0 mF1
    0.647757191711592)，证明本脚本与 train_mlp.py 训练循环等价
  - 产物隔离: checkpoints/stage4/sensitivity/, outputs/stage4/embedding_dim_sensitivity.json
    冻结的 18 checkpoint 与 E1 数字不受任何影响
"""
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
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

import train_mlp as tm  # noqa: E402  (复用 featurize_split/evaluate; main 有 __main__ 保护)
from features.event_features import feature_spec  # noqa: E402
from models.mlp import MLPModel  # noqa: E402

DIMS = (16, 32, 64)
SEEDS = (0, 1, 2)
CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "stage4", "sensitivity")
OUT_JSON = os.path.join(PROJECT_ROOT, "outputs", "stage4", "embedding_dim_sensitivity.json")
FROZEN_FOLD0_MF1 = {0: 0.647757191711592, 1: None, 2: None}  # seed0 冻结全精度值


def train_one(dim: int, seed: int, split, tracks, device: str) -> dict:
    """与 train_mlp.py main 训练循环逐行一致，仅模型 pitch_embed_dim 参数化。"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    train_events = [ev for tid in split["train"] for ev in tracks[tid]]
    val_events = [ev for tid in split["val"] for ev in tracks[tid]]
    pitch_tr, cont_tr, lab_tr = tm.featurize_split(train_events, device)
    pitch_va, cont_va, lab_va = tm.featurize_split(val_events, device)

    model = MLPModel(pitch_embed_dim=dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n_train = pitch_tr.numel()
    shuffle_gen = torch.Generator().manual_seed(seed)
    best_f1, best_state, best_epoch, stale = -1.0, None, 0, 0
    t0 = time.time()
    for epoch in range(1, 201):
        model.train()
        perm = torch.randperm(n_train, generator=shuffle_gen)
        total, nb = 0.0, 0
        for i in range(0, n_train, 4096):
            idx = perm[i:i + 4096].to(device)
            logits = model(pitch_tr[idx], cont_tr[idx])
            loss = F.cross_entropy(logits, lab_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            nb += 1
        _, val_acc, val_f1 = tm.evaluate(model, pitch_va, cont_va, lab_va)
        if val_f1 > best_f1:
            best_f1, best_epoch, stale = val_f1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= 20:
            break
    model.load_state_dict(best_state)
    val_loss, val_acc, val_f1 = tm.evaluate(model, pitch_va, cont_va, lab_va)

    tag = f"fold0_seed{seed}_dim{dim}"
    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.save({"tag": tag, "model_state": best_state, "config": model.config(),
                "feature_spec": feature_spec(), "fold": 0, "seed": seed,
                "pitch_embed_dim": dim, "best_epoch": best_epoch,
                "val_metrics": {"val_loss": val_loss, "val_acc": val_acc,
                                "val_macro_f1": val_f1},
                "note": "S4.13 敏感性实验, 非 E1 冻结模型"},
               os.path.join(CKPT_DIR, f"mlp_{tag}.pt"))
    return {"dim": dim, "seed": seed, "best_epoch": best_epoch,
            "val_acc": val_acc, "val_macro_f1": val_f1,
            "elapsed_sec": round(time.time() - t0, 1)}


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    split = tm.load_player_split(0)
    tracks = tm.load_tracks()
    runs = []
    for dim in DIMS:
        for seed in SEEDS:
            r = train_one(dim, seed, split, tracks, device)
            runs.append(r)
            print(f"dim={dim:2d} seed={seed}: best_ep={r['best_epoch']:3d} "
                  f"val_acc={r['val_acc']:.4f} val_mF1={r['val_macro_f1']:.4f} "
                  f"({r['elapsed_sec']}s)")

    by_dim = {}
    for dim in DIMS:
        f1s = [r["val_macro_f1"] for r in runs if r["dim"] == dim]
        accs = [r["val_acc"] for r in runs if r["dim"] == dim]
        by_dim[str(dim)] = {"val_macro_f1_mean": float(np.mean(f1s)),
                            "val_macro_f1_std": float(np.std(f1s, ddof=1)),
                            "val_acc_mean": float(np.mean(accs)),
                            "val_acc_std": float(np.std(accs, ddof=1)),
                            "per_seed_macro_f1": f1s}
    # dim=32 自检: seed0 必须逐位复现冻结值
    s0 = next(r for r in runs if r["dim"] == 32 and r["seed"] == 0)
    repro = abs(s0["val_macro_f1"] - FROZEN_FOLD0_MF1[0]) == 0.0
    out = {"scope": "fold 0 val (player 01), 3 seeds, embedding dim 敏感性; 未碰 test",
           "protocol": "与冻结协议完全一致 (仅 pitch_embed_dim 不同)",
           "runs": runs, "by_dim": by_dim,
           "frozen_choice": "pitch_embed_dim=32 (S4.1 冻结, 本实验仅佐证)",
           "dim32_seed0_bit_reproduction_of_frozen": repro,
           "dim32_seed0_frozen_value": FROZEN_FOLD0_MF1[0]}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nsaved: {OUT_JSON}")
    print("dim 32 seed0 逐位复现冻结值:", repro)
    for dim in DIMS:
        d = by_dim[str(dim)]
        print(f"dim={dim:2d}: val mF1 {d['val_macro_f1_mean']:.4f}±{d['val_macro_f1_std']:.4f}  "
              f"acc {d['val_acc_mean']:.4f}±{d['val_acc_std']:.4f}")
    if not repro:
        raise SystemExit("dim=32 未复现冻结结果, 敏感性脚本与训练协议不一致")


if __name__ == "__main__":
    main()
