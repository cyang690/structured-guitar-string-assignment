"""S4.5: MLP 全量训练编排（6 fold × 3 seed，不加权，S4.4 决策六折统一）。

协议: 每 fold 在 train/val 上训练（早停看 val macro-F1），test 不在此触碰；
test 预测待 frozen_config_fold{k}.yaml 写入并审计后由 S4.6/S4.7 门禁放行。

用法:
  python scripts/run_mlp_all.py                 # 全部 6 fold × seed 0/1/2
  python scripts/run_mlp_all.py --folds 1 2     # 指定 fold
  python scripts/run_mlp_all.py --dry_run       # 只显示将执行/跳过的 run

断点续跑: 已存在 checkpoints/stage4/mlp_fold{k}_seed{s}.pt 的 run 自动跳过。
输出: outputs/stage4/s45_val_summary.json + 控制台汇总表。
"""
import argparse
import json
import os
import subprocess
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.data_io import load_player_split  # noqa: E402

CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "stage4")
CURVES_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage4", "curves")
TRAIN_SCRIPT = os.path.join(PROJECT_ROOT, "scripts", "train_mlp.py")


def mean_std(values: list[float]) -> tuple[float, float | None]:
    """均值与样本 std (n<2 时 std 为 None)。"""
    m = sum(values) / len(values)
    if len(values) < 2:
        return m, None
    var = sum((x - m) ** 2 for x in values) / (len(values) - 1)
    return m, var ** 0.5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="S4.5 MLP 全量训练编排")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def load_curve_meta(fold: int, seed: int) -> dict | None:
    path = os.path.join(CURVES_DIR, f"fold{fold}_seed{seed}_curves.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["meta"]


def main() -> None:
    args = parse_args()
    jobs = [(fold, seed) for fold in args.folds for seed in args.seeds]
    todo, done = [], []
    for fold, seed in jobs:
        ckpt = os.path.join(CKPT_DIR, f"mlp_fold{fold}_seed{seed}.pt")
        (done if os.path.exists(ckpt) else todo).append((fold, seed))
    print(f"共 {len(jobs)} runs: 新训练 {len(todo)}, 已完成跳过 {len(done)}")
    for fold, seed in done:
        meta = load_curve_meta(fold, seed)
        print(f"  skip fold {fold} seed {seed}: best epoch {meta['best_epoch']}, "
              f"val macro-F1 {meta['best_val_macro_f1']:.4f}")
    if args.dry_run:
        return

    failures = []
    for i, (fold, seed) in enumerate(todo, 1):
        cmd = [sys.executable, TRAIN_SCRIPT, "--fold", str(fold), "--seed", str(seed)]
        print(f"[{i}/{len(todo)}] fold {fold} seed {seed}: {' '.join(cmd[2:])}", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.time() - t0
        meta = load_curve_meta(fold, seed)
        if proc.returncode != 0 or meta is None:
            failures.append((fold, seed, proc.returncode))
            print(f"  FAILED (rc={proc.returncode}, {elapsed:.1f}s)\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
            continue
        print(f"  done: best epoch {meta['best_epoch']}, val acc {meta['best_val_acc']:.4f}, "
              f"val macro-F1 {meta['best_val_macro_f1']:.4f} ({elapsed:.1f}s)")
    if failures:
        print(f"\n{len(failures)} 个 run 失败: {failures}")
        sys.exit(1)

    # ---- 汇总 (仅 val 指标; test 归 S4.6 门禁后评估) ----
    per_fold = {}
    for fold in args.folds:
        entries = [load_curve_meta(fold, s) for s in args.seeds]
        entries = [e for e in entries if e]
        if not entries:
            continue
        f1s = [e["best_val_macro_f1"] for e in entries]
        accs = [e["best_val_acc"] for e in entries]
        eps = [e["best_epoch"] for e in entries]
        f1_mean, f1_std = mean_std(f1s)
        acc_mean, _ = mean_std(accs)
        per_fold[fold] = {
            "seeds": {e["seed"]: {"best_epoch": e["best_epoch"],
                                  "val_acc": e["best_val_acc"],
                                  "val_macro_f1": e["best_val_macro_f1"],
                                  "elapsed_sec": e["elapsed_sec"]} for e in entries},
            "val_macro_f1_mean": f1_mean,
            "val_macro_f1_std": f1_std,
            "val_acc_mean": acc_mean,
            "best_epochs": eps,
        }
    summary = {
        "protocol": "6 fold x 3 seed, unweighted (S4.4 decision), early stop on val macro-F1",
        "per_fold": per_fold,
    }
    overall_f1 = [v["val_macro_f1_mean"] for v in per_fold.values()]
    summary["val_macro_f1_fold_mean"] = sum(overall_f1) / len(overall_f1)
    out_path = os.path.join(PROJECT_ROOT, "outputs", "stage4", "s45_val_summary.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== S4.5 val 汇总 (每 fold 的 val 为不同玩家) ===")
    print("fold | val 玩家 | val macro-F1 mean±std | val acc mean | best epochs")
    for fold in args.folds:
        if fold not in per_fold:
            continue
        v = per_fold[fold]
        vp = load_player_split(fold)["val_player"]
        std_s = f"{v['val_macro_f1_std']:.4f}" if v["val_macro_f1_std"] is not None else "-"
        print(f"{fold:4d} | {vp} | {v['val_macro_f1_mean']:.4f} ± {std_s} | "
              f"{v['val_acc_mean']:.4f} | {v['best_epochs']}")
    print(f"\n六折 val macro-F1 均值: {summary['val_macro_f1_fold_mean']:.4f}")
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
