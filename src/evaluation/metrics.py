"""弦预测评测指标。

Stage 3--5 的冻结结果使用历史 ``macro_f1`` 口径：若某弦在 GT 与预测中均
未出现，该弦 F1 记为 1.0，再对固定六弦平均。Stage 5.5 保留该函数作为兼容
入口，同时新增两个名称明确的 v2 口径：

``macro_f1_supported``
    只对 GT 中出现过的弦平均，适合先按 track 计算再等权聚合。GT 出现但模型
    完全漏判的弦 F1 为 0；GT 未出现的弦不进入该 track 的平均。

``macro_f1_pooled_six_class``
    对固定六根弦平均，GT 与预测均未出现的弦按 zero_division=0 记为 0。
    该函数应在合并目标评估集合的混淆矩阵后调用。

不要用函数名 ``macro_f1`` 指代 v2 指标；它只为历史代码和冻结数字保留。
"""
from __future__ import annotations

import numpy as np


def confusion_strings(true: list[int], pred: list[int]) -> np.ndarray:
    """6x6 混淆矩阵 C，C[t, p] = 真值 t 预测 p 的事件数。"""
    assert len(true) == len(pred)
    C = np.zeros((6, 6), dtype=np.int64)
    for t, p in zip(true, pred):
        C[t, p] += 1
    return C


def string_accuracy(C: np.ndarray) -> float:
    """C 对角线之和 / 总数。"""
    total = C.sum()
    return float(np.trace(C)) / float(total) if total else 0.0


def _class_f1(C: np.ndarray, string: int) -> tuple[float | None, bool]:
    """返回单弦 F1 与 GT 是否支持该弦。

    当 ``2*tp + fp + fn == 0`` 时 F1 无定义，返回 ``None``。调用方依据所选
    协议决定跳过、记 0 或记 1。
    """
    tp = int(C[string, string])
    fp = int(C[:, string].sum() - tp)
    fn = int(C[string, :].sum() - tp)
    gt_supported = (tp + fn) > 0
    denom = 2 * tp + fp + fn
    return ((2.0 * tp / denom) if denom else None), gt_supported


def macro_f1_legacy(C: np.ndarray) -> float:
    """Stage 3--5 历史六弦 macro-F1，保留以复现冻结结果。

    GT 无支撑且无预测的弦记 1.0；GT 无支撑但有误预测的弦记 0.0。空混淆
    矩阵因此返回 1.0。这不是 Stage 5.5 的新主指标。
    """
    f1s = []
    for s in range(6):
        f1, gt_supported = _class_f1(C, s)
        if not gt_supported:
            f1s.append(1.0 if f1 is None else 0.0)
        else:
            f1s.append(0.0 if f1 is None else f1)
    return float(np.mean(f1s))


def macro_f1_supported(C: np.ndarray) -> float:
    """对 GT 中出现过的弦计算 macro-F1；空矩阵安全返回 0.0。

    这是 Stage 5.5 的 track-balanced F1 口径：调用方先对每个 track 调用本函数，
    再对 track 等权平均。GT 未出现的弦不奖励也不惩罚；误预测到这些弦产生的
    false positive 仍会通过所有相关类别的 precision/recall 进入计算。
    """
    f1s = []
    for s in range(6):
        f1, gt_supported = _class_f1(C, s)
        if gt_supported:
            f1s.append(0.0 if f1 is None else f1)
    return float(np.mean(f1s)) if f1s else 0.0


def macro_f1_pooled_six_class(C: np.ndarray) -> float:
    """固定六弦、``zero_division=0`` 的 pooled macro-F1。

    该函数对每根弦等权；GT 与预测均未出现的弦记 0。应先将目标评估集合的
    confusion matrix 合并，再调用一次，而不是逐 track 调用后平均。
    """
    f1s = []
    for s in range(6):
        f1, _ = _class_f1(C, s)
        f1s.append(0.0 if f1 is None else f1)
    return float(np.mean(f1s))


def macro_f1(C: np.ndarray) -> float:
    """向后兼容入口；严格等价于 :func:`macro_f1_legacy`。"""
    return macro_f1_legacy(C)
