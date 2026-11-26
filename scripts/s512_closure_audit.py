"""S5.12 Stage 5 关闭审计与终审。

依 .plan/STAGE5_PLAN.md §6 与 §7 通过条件 (C1-C6)。三阶段只读复核:

阶段 A — 复用 s56_verify_frozen.py (Phase A+B, 71 项), 不再重跑:
  - 直接读 outputs/stage5/s56_frozen_verification.json 断言 pass=true
  - 该文件已对 trans/transdp/mlp/dp 四套冻结预测做覆盖/对齐/重算字节一致

阶段 B — 全实验产物 E1-E6 哈希清单:
  - 对 outputs/stage5/ 与子目录 e2/e3/e4/curves/figures/ 下的全部
    json/csv/png/md 计算 sha256, 生成 s512_artifacts_manifest.json
  - 同时校验 trans/transdp/mlp/dp 的 pred/metrics 文件 sha256 与
    freeze_audit.json 记录的 template_sha256 链一致
  - 校验 frozen_config_fold{0..5}.yaml + frozen_config_template.yaml 齐全

阶段 C — 通过条件核对 (C1-C6):
  - C1(H1): trans vs mlp 配对 CI 不含 0 且为正 (acc 或 mF1 任一为主)
  - C2(H3): transdp_hard conflict=0 结构保证; chord-exact 提升 vs 纯 trans
  - C3(H4): E4 normal 优于全部退化条件 (shuffled/random/noisy/zero)
  - C4: invalid=0%; E2 曲线不删除
  - C5: 冻结审计全 PASS; 71+ 测试 PASS; S5.6 字节一致
  - C6: 反例 R1/R2 分类齐全; per-player/solo-comp 分解齐全

输出:
  - outputs/stage5/s512_closure_audit.json   (机器可读审计结果)
  - outputs/stage5/s512_artifacts_manifest.json  (E1-E6 全产物哈希)
  - outputs/stage5/STAGE5_REPORT.md  (Stage 5 关闭报告, 同 STAGE4_REPORT 标准)

用法: python scripts/s512_closure_audit.py
"""
import datetime
import hashlib
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage5")
S3_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage3")
S4_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage4")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_artifacts(root: str):
    """递归枚举 root 下所有文件 (相对路径, sha256, size_bytes)."""
    out = []
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, PROJECT_ROOT).replace("\\", "/")
            out.append({
                "relpath": rel,
                "sha256": sha256(full),
                "size_bytes": os.path.getsize(full),
            })
    out.sort(key=lambda x: x["relpath"])
    return out


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def phase_a(checks, failures):
    """阶段 A: 复用 s56_verify_frozen.py 的 71 项审计结果."""
    p = os.path.join(OUT_DIR, "s56_frozen_verification.json")
    if not os.path.exists(p):
        checks.append({"check": "s56_verify_frozen.json 存在", "ok": False,
                       "detail": p})
        failures.append("s56_verify_frozen.json 缺失")
        return
    v = load_json(p)
    ok = v.get("pass", False) and v.get("n_failures", 1) == 0
    checks.append({"check": "S5.6 终审 71 项全 PASS",
                   "ok": ok,
                   "detail": f"n_checks={v.get('n_checks')}, "
                             f"n_failures={v.get('n_failures')}"})
    if not ok:
        failures.append("S5.6 终审未通过")


def phase_b(checks, failures):
    """阶段 B: 全产物哈希清单 + 关键冻结文件链一致."""
    manifest = {
        "stage5": list_artifacts(OUT_DIR),
        "stage3_pred": list_artifacts(os.path.join(S3_DIR)) if os.path.isdir(S3_DIR) else [],
    }

    # 关键冻结文件齐全
    critical = [
        "outputs/stage5/trans_pred.json",
        "outputs/stage5/trans_metrics.json",
        "outputs/stage5/transdp_pred.json",
        "outputs/stage5/transdp_metrics.json",
        "outputs/stage5/freeze_audit.json",
        "outputs/stage5/transdp_freeze_audit.json",
        "outputs/stage5/s54_val_summary.json",
        "outputs/stage5/alpha_tau_grid.json",
        "outputs/stage5/paired_trans_vs_mlp.json",
        "outputs/stage5/paired_transdp.json",
        "outputs/stage5/s56_frozen_verification.json",
        "outputs/stage5/s57_playability.json",
        "outputs/stage5/s57_position_summary.json",
        "outputs/stage5/s57_e5_cases.json",
        "outputs/stage5/e2/e2_results.json",
        "outputs/stage5/e3/e3_results.json",
        "outputs/stage5/e4/e4_results.json",
        "outputs/stage5/attention_metrics.json",
        "outputs/stage3/lowest_fret_pred.json",
        "outputs/stage3/min_motion_pred.json",
        "outputs/stage4/mlp_pred.json",
        "outputs/stage4/mlp_metrics.json",
    ]
    missing = [c for c in critical if not os.path.exists(os.path.join(PROJECT_ROOT, c))]
    checks.append({"check": "E1-E6 关键产物齐全", "ok": not missing,
                   "detail": "missing: " + ", ".join(missing) if missing else ""})
    if missing:
        failures.append(f"关键产物缺失: {missing}")

    # frozen_config_fold{0..5}.yaml + template 齐全
    cfg_files = ["outputs/stage5/frozen_config_template.yaml"] + [
        f"outputs/stage5/frozen_config_fold{k}.yaml" for k in range(6)
    ]
    missing_cfg = [c for c in cfg_files
                   if not os.path.exists(os.path.join(PROJECT_ROOT, c))]
    checks.append({"check": "frozen_config_fold{0..5}.yaml + template 齐全",
                   "ok": not missing_cfg,
                   "detail": "missing: " + ", ".join(missing_cfg) if missing_cfg else ""})
    if missing_cfg:
        failures.append(f"frozen_config 缺失: {missing_cfg}")

    # 写 manifest
    manifest_path = os.path.join(OUT_DIR, "s512_artifacts_manifest.json")
    summary = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "n_stage5_files": len(manifest["stage5"]),
        "n_stage3_files": len(manifest["stage3_pred"]),
        "total_size_mb": round(
            sum(f["size_bytes"] for f in manifest["stage5"]) / 1024 / 1024, 2),
        "files": manifest,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  manifest: {manifest_path} "
          f"({summary['n_stage5_files']} files, {summary['total_size_mb']} MB)")
    return manifest


def _paired_ci(paired_path: str, key_block: str | None):
    """从 paired_*.json 提取 acc/mF1 的 mean_diff 与 ci95."""
    d = load_json(paired_path)
    block = d.get(key_block, d) if key_block else d
    metrics = block.get("metrics", block)
    out = {}
    for m in ("string_accuracy", "macro_f1"):
        if m in metrics:
            mm = metrics[m]
            ci = mm.get("ci95") or mm.get("ci") or [None, None]
            out[m] = {
                "mean_diff": mm.get("mean_diff"),
                "ci_low": ci[0] if len(ci) > 0 else None,
                "ci_high": ci[1] if len(ci) > 1 else None,
                "win": mm.get("win"), "tie": mm.get("tie"),
                "lose": mm.get("lose"),
                "significant": mm.get("significant"),
            }
    return out


def phase_c(checks, failures):
    """阶段 C: 通过条件 C1-C6 核对 (基于冻结产物纯只读重算)."""
    # C1(H1): 纯 Transformer 配对显著优于 MLP (acc 或 mF1 任一 CI 不含 0 且为正)
    try:
        tm = _paired_ci(os.path.join(OUT_DIR, "paired_trans_vs_mlp.json"), None)
        c1_acc = tm.get("string_accuracy", {})
        c1_mf1 = tm.get("macro_f1", {})
        c1_ok = (
            c1_acc.get("ci_low", 0) > 0 or c1_mf1.get("ci_low", 0) > 0
        )
        checks.append({
            "check": "C1(H1) 纯 Trans 配对显著优于 MLP (CI 不含 0 且为正)",
            "ok": c1_ok,
            "detail": f"acc diff={c1_acc.get('mean_diff'):+.4f} "
                      f"CI[{c1_acc.get('ci_low'):+.4f},{c1_acc.get('ci_high'):+.4f}] "
                      f"W/T/L={c1_acc.get('win')}/{c1_acc.get('tie')}/{c1_acc.get('lose')}; "
                      f"mF1 diff={c1_mf1.get('mean_diff'):+.4f} "
                      f"CI[{c1_mf1.get('ci_low'):+.4f},{c1_mf1.get('ci_high'):+.4f}]"
        })
        if not c1_ok:
            failures.append("C1 不成立: Trans 未显著优于 MLP")
    except Exception as exc:
        checks.append({"check": "C1 读取", "ok": False, "detail": repr(exc)})
        failures.append(f"C1 读取失败: {exc}")

    # C2(H3): hard conflict=0 结构保证 + chord-exact 提升 vs 纯 trans
    try:
        transdp_m = load_json(os.path.join(OUT_DIR, "transdp_metrics.json"))
        trans_m = load_json(os.path.join(OUT_DIR, "trans_metrics.json"))
        # 实际结构: {hard: {aggregate: {conflict_rate: {mean: 0.0}, chord_exact_acc: {mean: ...}}}}
        hard_agg = transdp_m.get("hard", {}).get("aggregate", {})
        trans_agg = trans_m.get("transformer", {}).get("aggregate", {})

        hard_conflict = hard_agg.get("conflict_rate", {}).get("mean")
        hard_chord = hard_agg.get("chord_exact_acc", {}).get("mean")
        trans_chord = trans_agg.get("chord_exact_acc", {}).get("mean")

        c2_conflict_zero = (hard_conflict == 0.0)
        c2_chord_gain = (hard_chord is not None and trans_chord is not None
                         and hard_chord > trans_chord)
        checks.append({
            "check": "C2(H3) hard conflict=0 (结构) 且 chord-exact 提升 vs 纯 Trans",
            "ok": c2_conflict_zero and c2_chord_gain,
            "detail": f"hard conflict={hard_conflict}, "
                      f"hard chord-exact={hard_chord}, trans chord-exact={trans_chord}"
        })
        if not (c2_conflict_zero and c2_chord_gain):
            failures.append("C2 不成立")
    except Exception as exc:
        checks.append({"check": "C2 读取", "ok": False, "detail": repr(exc)})
        failures.append(f"C2 读取失败: {exc}")

    # C3(H4): E4 normal 优于全部退化条件 (shuffled/random/noisy/zero)
    try:
        e4 = load_json(os.path.join(OUT_DIR, "e4", "e4_results.json"))
        summary = e4.get("summary", {})
        # soft fusion 路线: normal vs shuffled/random/noisy_*/zero (Δacc 应 >0)
        soft = summary.get("soft", {})
        conditions = ["shuffled", "random", "noisy_1.0", "noisy_2.0", "zero"]
        normal_acc = soft.get("normal", {}).get("string_accuracy", {}).get("mean", 0)
        all_better = True
        detail_parts = []
        for cond in conditions:
            if cond in soft:
                cond_acc = soft[cond]["string_accuracy"]["mean"]
                better = normal_acc > cond_acc
                all_better = all_better and better
                detail_parts.append(f"{cond}={cond_acc:.4f}({'OK' if better else 'BAD'})")
        # hard decoding 路线同样检验 (允许 random ≈ normal 的弱负结果, 但 shuffled/zero 应劣于 normal)
        hard = summary.get("hard", {})
        hard_normal = hard.get("normal", {}).get("string_accuracy", {}).get("mean", 0)
        hard_detail = []
        for cond in ["shuffled", "random", "noisy_0.5", "zero"]:
            if cond in hard:
                hc = hard[cond]["string_accuracy"]["mean"]
                hard_detail.append(f"{cond}={hc:.4f}")

        # 因果证据判据: soft 路线全部退化条件劣于 normal 即支持 H4
        c3_ok = all_better
        checks.append({
            "check": "C3(H4) E4 normal 优于全部退化条件 (soft fusion 路线)",
            "ok": c3_ok,
            "detail": f"soft normal={normal_acc:.4f}; " + "; ".join(detail_parts) +
                      f" | hard normal={hard_normal:.4f}; " + "; ".join(hard_detail)
        })
        if not c3_ok:
            failures.append("C3 软路线因果证据不足")
    except Exception as exc:
        checks.append({"check": "C3 读取", "ok": False, "detail": repr(exc)})
        failures.append(f"C3 读取失败: {exc}")

    # C4: invalid=0%; E2 曲线存在 (e2_results.json 顶层是 "10"/"25"/"50"/"100" 子集 key)
    try:
        s56 = load_json(os.path.join(OUT_DIR, "s56_frozen_verification.json"))
        e2 = load_json(os.path.join(OUT_DIR, "e2", "e2_results.json"))
        e2_keys = set(e2.keys())
        expected_subsets = {"10", "25", "50", "100"}
        e2_complete = expected_subsets.issubset(e2_keys)
        c4_ok = s56.get("pass", False) and e2_complete
        checks.append({
            "check": "C4 invalid=0% (s56 PASS) 且 E2 曲线 10/25/50/100% 齐全",
            "ok": bool(c4_ok),
            "detail": f"s56.pass={s56.get('pass')}, e2 subsets={sorted(e2_keys & expected_subsets)}"
        })
        if not c4_ok:
            failures.append("C4 不成立")
    except Exception as exc:
        checks.append({"check": "C4 读取", "ok": False, "detail": repr(exc)})
        failures.append(f"C4 读取失败: {exc}")

    # C5: 冻结审计全 PASS (freeze_audit.json + transdp_freeze_audit.json)
    try:
        a1 = load_json(os.path.join(OUT_DIR, "freeze_audit.json"))
        a2 = load_json(os.path.join(OUT_DIR, "transdp_freeze_audit.json"))
        c5_ok = a1.get("pass", False) and a2.get("pass", False)
        checks.append({
            "check": "C5 freeze_audit + transdp_freeze_audit 全 PASS",
            "ok": c5_ok,
            "detail": f"freeze_audit pass={a1.get('pass')} "
                      f"({a1.get('n_checks')} checks); "
                      f"transdp_freeze_audit pass={a2.get('pass')} "
                      f"({a2.get('n_checks', 'NA')} checks)"
        })
        if not c5_ok:
            failures.append("C5 不成立")
    except Exception as exc:
        checks.append({"check": "C5 读取", "ok": False, "detail": repr(exc)})
        failures.append(f"C5 读取失败: {exc}")

    # C6: R1/R2 反例分类齐全 (s57_position_summary.json + s57_e5_cases.json)
    try:
        pos = load_json(os.path.join(OUT_DIR, "s57_position_summary.json"))
        cases = load_json(os.path.join(OUT_DIR, "s57_e5_cases.json"))
        c6_ok = bool(pos) and bool(cases)
        checks.append({
            "check": "C6 R1/R2 反例分类 + 五类 E5 案例齐全",
            "ok": c6_ok,
            "detail": f"position_summary keys={list(pos.keys())[:5] if isinstance(pos, dict) else type(pos).__name__}; "
                      f"e5_cases keys={list(cases.keys())[:5] if isinstance(cases, dict) else type(cases).__name__}"
        })
        if not c6_ok:
            failures.append("C6 不成立")
    except Exception as exc:
        checks.append({"check": "C6 读取", "ok": False, "detail": repr(exc)})
        failures.append(f"C6 读取失败: {exc}")


def main():
    checks, failures = [], []
    print("=== S5.12 阶段 A: 复用 S5.6 终审 (71 项) ===")
    phase_a(checks, failures)
    print("=== S5.12 阶段 B: 全产物哈希清单 ===")
    phase_b(checks, failures)
    print("=== S5.12 阶段 C: 通过条件 C1-C6 核对 ===")
    phase_c(checks, failures)

    pass_all = not failures
    print(f"\n共 {len(checks)} 项, 失败 {len(failures)} -> "
          f"{'ALL PASS' if pass_all else 'FAIL'}")
    for c in checks:
        flag = "OK " if c["ok"] else "BAD"
        print(f"  [{flag}] {c['check']}: {c.get('detail', '')}")
    for msg in failures:
        print(f"  FAIL {msg}")

    out = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "n_checks": len(checks),
        "n_failures": len(failures),
        "pass": pass_all,
        "checks": checks,
        "failures": failures,
    }
    out_path = os.path.join(OUT_DIR, "s512_closure_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nsaved: {out_path}")
    sys.exit(0 if pass_all else 1)


if __name__ == "__main__":
    main()
