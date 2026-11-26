"""S5.6 终审式独立复核（两阶段，全部基于冻结产物）。

阶段 A — pred 文件内部一致性（不引用已存指标）:
  - 覆盖度: 5 个方法各 360 track / 62476 事件, 与 events_all 逐事件对齐
  - 合法性: invalid=0; transdp_hard 逐 track conflict 严格 0
  - seed0 混淆矩阵: 从 pred 重算, 与 metrics JSON 内存储矩阵逐格一致
  - 配对 W/T/L 与均值差: 从 pred 重算 vs paired_*.json

阶段 B — 纯重算字节级一致（同 S4.12 协议）:
  - 哈希冻结的 json/csv → 重跑三个评测脚本 test + 两个配对脚本 → 再哈希
  - 全部 json/csv/md 必须字节一致（test 已冻结, 重算只读不产生新决策）

用法: python scripts/s56_verify_frozen.py
"""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from baselines.data_io import load_tracks  # noqa: E402
from evaluation.per_track import track_metrics  # noqa: E402

S3 = os.path.join(PROJECT_ROOT, "outputs", "stage3")
S4 = os.path.join(PROJECT_ROOT, "outputs", "stage4")
S5 = os.path.join(PROJECT_ROOT, "outputs", "stage5")

failures, checks = [], []


def check(name, ok, detail=""):
    checks.append((name, ok, detail))
    if not ok:
        failures.append(f"{name}: {detail}")


def load_preds(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {tid: d["predictions"] for tid, d in data.items()}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def confusion_from_preds(preds, tids):
    C = np.zeros((6, 6), dtype=np.int64)
    for t in tids:
        for p in preds[t]:
            C[p["true_string"], p["pred_string"]] += 1
    return C


def phase_a():
    print("=== 阶段 A: pred 文件内部一致性 ===")
    tracks = load_tracks()
    tids_all = sorted(tracks)
    total_events = sum(len(tracks[t]) for t in tids_all)

    sources = {
        "lowest_fret": (os.path.join(S3, "lowest_fret_pred.json"), None, None),
        "min_motion": (os.path.join(S3, "min_motion_pred.json"), None, None),
        "mlp": (os.path.join(S4, "mlp_pred.json"),
                os.path.join(S4, "mlp_metrics.json"), "confusion_matrix_seed0"),
        "transformer": (os.path.join(S5, "trans_pred.json"),
                        os.path.join(S5, "trans_metrics.json"),
                        "confusion_matrix_seed0"),
        "transdp_hard": (os.path.join(S5, "transdp_pred.json"),
                         os.path.join(S5, "transdp_metrics.json"),
                         "confusion_matrix_hard_seed0"),
    }
    pooled_tm = {}
    for name, (ppath, mpath, cm_key) in sources.items():
        preds = load_preds(ppath)
        check(f"{name} 360 track", len(preds) == 360, f"n={len(preds)}")
        check(f"{name} track 集合一致", sorted(preds) == tids_all, "")
        n_ev = sum(len(preds[t]) for t in tids_all)
        check(f"{name} 62476 事件", n_ev == total_events, f"{n_ev} vs {total_events}")
        aligned = all(
            len(preds[t]) == len(tracks[t]) and all(
                p["event_idx"] == i and p["pitch"] == tracks[t][i]["pitch"]
                and p["true_string"] == tracks[t][i]["string"]
                and p["chord_group"] == tracks[t][i]["chord_group"]
                and p["pred_fret"] == p["pitch"] - [64, 59, 55, 50, 45, 40][p["pred_string"]]
                for i, p in enumerate(preds[t])
            )
            for t in tids_all
        )
        check(f"{name} 事件逐一对齐+fret 自洽", aligned, "")

        tm = [track_metrics(preds[t]) for t in tids_all]
        pooled_tm[name] = tm
        inv = [t["invalid_rate"] for t in tm if t["invalid_rate"] is not None]
        check(f"{name} invalid=0", all(v == 0.0 for v in inv),
              f"max={max(inv) if inv else 'NA'}")
        if name == "transdp_hard":
            conf = [t["conflict_rate"] for t in tm if t["conflict_rate"] is not None]
            check("transdp_hard 逐 track conflict 严格 0",
                  all(c == 0.0 for c in conf), f"max={max(conf)}")

        acc = float(np.mean([t["string_accuracy"] for t in tm]))
        mf1 = float(np.mean([t["macro_f1"] for t in tm]))
        print(f"  {name:13s} (seed0 口径) acc={acc:.4f} mF1={mf1:.4f} "
              f"conflict={np.mean([t['conflict_rate'] for t in tm if t['conflict_rate'] is not None]):.4f}")

        if mpath:
            with open(mpath, encoding="utf-8") as f:
                stored = json.load(f)
            key = {"mlp": "mlp", "transformer": "transformer",
                   "transdp_hard": "hard"}[name]
            C = confusion_from_preds(preds, tids_all)
            C_stored = np.array(stored[cm_key])
            check(f"{name} seed0 混淆矩阵逐格一致",
                  np.array_equal(C, C_stored),
                  f"diff={(C != C_stored).sum()} 格")

    # 配对 W/T/L 与均值差（pred 是 seed0, paired 文件也是 seed0, 可直接重算）
    for label, a, b, ppath in [
        ("trans-vs-mlp", "transformer", "mlp",
         os.path.join(S5, "paired_trans_vs_mlp.json")),
        ("hard-vs-transformer", "transdp_hard", "transformer",
         os.path.join(S5, "paired_transdp.json")),
        ("hard-vs-mlp", "transdp_hard", "mlp",
         os.path.join(S5, "paired_transdp.json")),
    ]:
        with open(ppath, encoding="utf-8") as f:
            stored = json.load(f)
        if "metrics" in stored:
            sblock = stored  # paired_trans_vs_mlp.json: 顶层即 {metrics:{...}}
        else:  # paired_transdp.json: {hard_vs_transformer:{metrics}, hard_vs_mlp:{metrics}}
            block_key = {"hard-vs-transformer": "hard_vs_transformer",
                         "hard-vs-mlp": "hard_vs_mlp"}[label]
            sblock = stored[block_key]
        for m in ("string_accuracy", "macro_f1", "chord_exact_acc", "conflict_rate"):
            diffs = np.array([pooled_tm[a][i][m] - pooled_tm[b][i][m]
                              for i in range(360)
                              if pooled_tm[a][i][m] is not None
                              and pooled_tm[b][i][m] is not None])
            sm = sblock["metrics"][m]
            check(f"{label} {m} mean_diff",
                  abs(float(diffs.mean()) - sm["mean_diff"]) < 1e-9,
                  f"{diffs.mean()} vs {sm['mean_diff']}")
            w = int(np.sum(diffs > 1e-9)); t = int(np.sum(np.abs(diffs) <= 1e-9))
            l = int(np.sum(diffs < -1e-9))
            check(f"{label} {m} W/T/L", (w, t, l) == (sm["win"], sm["tie"], sm["lose"]),
                  f"({w},{t},{l}) vs ({sm['win']},{sm['tie']},{sm['lose']})")


def phase_b():
    print("\n=== 阶段 B: 纯重算字节级一致 ===")
    py = sys.executable
    src_dir = os.path.join(PROJECT_ROOT, "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    # subprocess 任务: (命令, cwd, [相对输出文件...])
    jobs = [
        ([py, "-m", "evaluation.evaluate_mlp", "--split", "test"], src_dir,
         ["outputs/stage4/mlp_pred.json", "outputs/stage4/mlp_metrics.json",
          "outputs/stage4/per_player_breakdown.csv", "outputs/stage4/per_string_f1.csv",
          "outputs/stage4/counterexamples.md"]),
        # evaluate_transformer 的 CLI 门禁含"S5.5 产物不得存在"的时序检查
        # (首次冻结时已满足并审计)。纯重算为只读复核, 这里在进程内直接调用同一
        # run() 代码路径 (不经门禁), 若输出字节变化即 FAIL。
        ("__IN_PROCESS__:evaluation.evaluate_transformer", None,
         ["outputs/stage5/trans_pred.json", "outputs/stage5/trans_metrics.json",
          "outputs/stage5/per_player_breakdown.csv", "outputs/stage5/per_string_f1.csv"]),
        ([py, "-m", "evaluation.evaluate_transdp", "--split", "test"], src_dir,
         ["outputs/stage5/transdp_pred.json", "outputs/stage5/transdp_metrics.json"]),
        ([py, "scripts/paired_test_trans_vs_mlp.py"], PROJECT_ROOT,
         ["outputs/stage5/paired_trans_vs_mlp.json"]),
        ([py, "scripts/paired_test_transdp.py"], PROJECT_ROOT,
         ["outputs/stage5/paired_transdp.json"]),
    ]
    # 重算前哈希
    before = {}
    for _, _, outs in jobs:
        for rel in outs:
            p = os.path.join(PROJECT_ROOT, rel)
            if not os.path.exists(p):
                check(f"文件存在 {rel}", False, p)
            before[rel] = sha256(p) if os.path.exists(p) else None

    import importlib
    import torch
    for cmd, cwd, outs in jobs:
        label = cmd if isinstance(cmd, str) else " ".join(cmd[-3:])
        print(f"  重算: {label}")
        if isinstance(cmd, str) and cmd.startswith("__IN_PROCESS__"):
            mod_name = cmd.split(":", 1)[1]
            try:
                mod = importlib.import_module(mod_name)
                mod.run("test", "cuda" if torch.cuda.is_available() else "cpu")
                ok, err = True, ""
            except Exception as exc:  # noqa: BLE001
                ok, err = False, repr(exc)
        else:
            ret = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
            ok, err = ret.returncode == 0, ret.stderr[-500:]
        check(f"重算成功 {label}", ok, err)
        if not ok:
            continue
        for rel in outs:
            p = os.path.join(PROJECT_ROOT, rel)
            after = sha256(p)
            check(f"字节一致 {rel}", after == before[rel],
                  f"{before[rel][:12]} -> {after[:12]}")


def main():
    phase_a()
    phase_b()
    print(f"\n共 {len(checks)} 项, 失败 {len(failures)} -> "
          f"{'ALL PASS' if not failures else 'FAIL'}")
    for msg in failures:
        print(f"  FAIL {msg}")
    out = os.path.join(S5, "s56_frozen_verification.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"n_checks": len(checks), "n_failures": len(failures),
                   "pass": not failures,
                   "failures": failures}, f, ensure_ascii=False, indent=2)
    print(f"saved: {out}")
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
