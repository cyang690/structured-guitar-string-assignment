"""S5.4: Transformer 全量训练编排（6 fold × 3 seed，alpha=0 纯 Transformer）。

协议: 每 fold 在 train/val 上训练（早停看 val macro-F1），test 不在此触碰；
test 预测待 frozen_config_fold{k}.yaml 写入并审计后由 S5.6 门禁放行。

用法:
  python scripts/run_transformer_all.py             # 全部 6 fold × seed 0/1/2
  python scripts/run_transformer_all.py --folds 1 2  # 指定 fold
  python scripts/run_transformer_all.py --dry_run   # 只显示将执行/跳过的 run

断点续跑: 已存在 checkpoints/stage5/trans_fold{k}_seed{s}.pt 的 run 自动跳过。
输出: outputs/stage5/s54_val_summary.json + 控制台汇总表。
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

CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "stage5")
CURVES_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage5", "curves")
TRAIN_SCRIPT = os.path.join(PROJECT_ROOT, "scripts", "train_transformer.py")


def mean_std(values: list[float]) -> tuple[float, float | None]:
    m = sum(values) / len(values)
    if len(values) < 2:
        return m, None
    var = sum((x - m) ** 2 for x in values) / (len(values) - 1)
    return m, var ** 0.5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="S5.4 Transformer 全量训练编排")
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
        ckpt = os.path.join(CKPT_DIR, f"trans_fold{fold}_seed{seed}.pt")
        if os.path.exists(ckpt):
            meta = load_curve_meta(fold, seed)
            done.append((fold, seed, meta))
        else:
            todo.append((fold, seed))

    print(f"total {len(jobs)} runs: {len(done)} done, {len(todo)} todo")
    for fold, seed, meta in done:
        if meta:
            split = load_player_split(fold)
            print(f"  [done] fold {fold} seed {seed}: "
                  f"val mF1 {meta['best_val_macro_f1']:.4f} "
                  f"acc {meta['best_val_acc']:.4f} "
                  f"best_ep {meta['best_epoch']} "
                  f"({meta['elapsed_sec']:.0f}s)")

    if args.dry_run:
        for fold, seed in todo:
            print(f"  [todo] fold {fold} seed {seed}")
        return

    t0 = time.time()
    for fold, seed in todo:
        print(f"\n{'='*60}")
        print(f"  fold {fold} seed {seed}")
        print(f"{'='*60}")
        ret = subprocess.run([
            sys.executable, TRAIN_SCRIPT,
            "--fold", str(fold), "--seed", str(seed),
        ], cwd=PROJECT_ROOT)
        if ret.returncode != 0:
            print(f"ERROR: fold {fold} seed {seed} failed (exit {ret.returncode})")
            sys.exit(1)

    # 汇总
    elapsed = time.time() - t0
    all_metas = []
    for fold in args.folds:
        for seed in args.seeds:
            meta = load_curve_meta(fold, seed)
            if meta:
                all_metas.append({"fold": fold, "seed": seed, **meta})

    print(f"\n{'='*60}")
    print(f"  S5.4 全量训练完成 ({elapsed:.0f}s)")
    print(f"{'='*60}")
    print(f"{'fold':>4} {'seed':>4} {'val_acc':>8} {'val_mF1':>8} {'best_ep':>8} {'time':>6}")
    by_fold: dict[int, list[float]] = {}
    for m in all_metas:
        print(f"{m['fold']:4d} {m['seed']:4d} "
              f"{m['best_val_acc']:8.4f} {m['best_val_macro_f1']:8.4f} "
              f"{m['best_epoch']:8d} {m['elapsed_sec']:5.0f}s")
        by_fold.setdefault(m["fold"], []).append(m["best_val_macro_f1"])

    f1_means = []
    print(f"\n{'fold':>4} {'val_player':>10} {'val_mF1 mean':>12} {'±std':>8}")
    for fold in sorted(by_fold):
        split = load_player_split(fold)
        f1s = by_fold[fold]
        m, s = mean_std(f1s)
        f1_means.append(m)
        print(f"{fold:4d} {split['val_player']:>10} {m:12.4f} "
              f"{'±' + f'{s:.4f}' if s else '':>8}")

    overall_m, overall_s = mean_std(f1_means)
    print(f"\n6-fold val mF1 mean: {overall_m:.4f}"
          + (f" ± {overall_s:.4f}" if overall_s else ""))

    summary = {
        "val_macro_f1_fold_mean": overall_m,
        "val_macro_f1_fold_std": overall_s,
        "per_fold": [
            {"fold": f, "val_macro_f1_mean": mean_std(by_fold[f])[0],
             "val_macro_f1_std": mean_std(by_fold[f])[1],
             "per_seed": by_fold[f]}
            for f in sorted(by_fold)
        ],
        "all_runs": [{"fold": m["fold"], "seed": m["seed"],
                      "best_epoch": m["best_epoch"],
                      "val_acc": m["best_val_acc"],
                      "val_macro_f1": m["best_val_macro_f1"],
                      "elapsed_sec": m["elapsed_sec"]}
                     for m in all_metas],
    }
    out_path = os.path.join(PROJECT_ROOT, "outputs", "stage5", "s54_val_summary.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
