"""S5.8 (2/4): E2 数据效率训练编排（6 fold × 3 档 10/25/50%, seed 0）。

100% 档不重训，直接复用 S5.4 冻结的 checkpoints/stage5/trans_fold{k}_seed0.pt。
断点续跑: checkpoints/stage5/e2/trans_fold{k}_seed0_p{level}.pt 已存在则跳过。

用法:
  python scripts/s58_run_e2.py --dry_run
  python scripts/s58_run_e2.py
"""
import argparse
import json
import os
import subprocess
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_SCRIPT = os.path.join(PROJECT_ROOT, "scripts", "train_transformer.py")
MANIFEST = os.path.join(PROJECT_ROOT, "outputs", "stage5", "e2", "e2_subsets.json")
CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "stage5", "e2")
CURVES_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage5", "e2", "curves")
LEVELS = [10, 25, 50]
FOLDS = [0, 1, 2, 3, 4, 5]
SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--levels", type=int, nargs="+", default=LEVELS)
    ap.add_argument("--folds", type=int, nargs="+", default=FOLDS)
    args = ap.parse_args()

    jobs = [(lv, f) for lv in args.levels for f in args.folds]
    todo, done = [], []
    for lv, f in jobs:
        ck = os.path.join(CKPT_DIR, f"trans_fold{f}_seed{SEED}_p{lv}.pt")
        (done if os.path.exists(ck) else todo).append((lv, f, ck))
    print(f"total {len(jobs)}: {len(done)} done, {len(todo)} todo")
    if args.dry_run:
        for lv, f, ck in todo:
            print(f"  [todo] level {lv}% fold {f}")
        return

    t0 = time.time()
    for i, (lv, f, _) in enumerate(todo, 1):
        print(f"\n{'='*60}\n  [{i}/{len(todo)}] E2 level {lv}% fold {f}\n{'='*60}")
        ret = subprocess.run([
            sys.executable, TRAIN_SCRIPT,
            "--fold", str(f), "--seed", str(SEED),
            "--subset_manifest", MANIFEST, "--level", str(lv),
        ], cwd=PROJECT_ROOT)
        if ret.returncode != 0:
            print(f"ERROR: level {lv} fold {f} exit {ret.returncode}")
            sys.exit(1)
    print(f"\nE2 训练全部完成 ({(time.time()-t0)/60:.1f} min)")

    # 汇总 val 表
    print(f"\n{'level':>5} {'fold':>4} {'best_ep':>7} {'val_acc':>8} {'val_mF1':>8} {'time':>6}")
    rows = []
    for lv in args.levels:
        for f in args.folds:
            p = os.path.join(CURVES_DIR, f"fold{f}_seed{SEED}_p{lv}_curves.json")
            m = json.load(open(p, encoding="utf-8"))["meta"]
            print(f"{lv:4d}% {f:4d} {m['best_epoch']:7d} "
                  f"{m['best_val_acc']:8.4f} {m['best_val_macro_f1']:8.4f} "
                  f"{m['elapsed_sec']:5.0f}s")
            rows.append({"level_pct": lv, "fold": f, **m})
    out = os.path.join(PROJECT_ROOT, "outputs", "stage5", "e2", "s58_train_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "levels": args.levels, "runs": rows}, f,
                  ensure_ascii=False, indent=2)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
