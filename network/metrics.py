"""以负面为目标类。混淆矩阵的行是真实类别，列是预测类别。"""

from itertools import groupby
from math import isfinite


def ratio(a, b):
    return a / b if b else 0.0


def report(tp, fp, fn, tn):
    negative_f1 = ratio(2 * tp, 2 * tp + fp + fn)
    positive_f1 = ratio(2 * tn, 2 * tn + fp + fn)
    return dict(
        accuracy=ratio(tp + tn, tp + fp + fn + tn),
        negative_precision=ratio(tp, tp + fp),
        negative_recall=ratio(tp, tp + fn),
        negative_f1=negative_f1,
        positive_f1=positive_f1,
        macro_f1=(negative_f1 + positive_f1) / 2,
        confusion=[[tp, fn], [fp, tn]],
    )


def pairs(labels, scores):
    for label, score in zip(labels, scores, strict=True):
        if label not in (0, 1) or not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("非法标签或负面分数")
        yield score, label


def evaluate(labels, scores, threshold):
    counts = [[0, 0], [0, 0]]
    for score, label in pairs(labels, scores):
        counts[label][int(score < threshold)] += 1
    (tp, fn), (fp, tn) = counts
    return dict(threshold=threshold, **report(tp, fp, fn, tn))


def rank(metrics, min_precision):
    if min_precision is None or not metrics.get("constraint_met"):
        return (0, metrics["macro_f1"], metrics["negative_recall"])
    return (1, metrics["negative_recall"], metrics["macro_f1"])


def select_threshold(labels, scores, min_precision=None):
    # 仅扫描验证集。相同分数必须一起纳入，才能用单一阈值复现。
    rows = sorted(pairs(labels, scores), reverse=True)
    negatives = sum(label == 0 for _, label in rows)
    positives = len(rows) - negatives
    if not negatives or not positives:
        raise ValueError("验证集必须同时包含两个类别")
    tp = fp = 0
    best = None
    for threshold, group in groupby(rows, key=lambda row: row[0]):
        for _, label in group:
            tp += label == 0
            fp += label == 1
        current = dict(
            threshold=threshold, **report(tp, fp, negatives - tp, positives - fp)
        )
        if min_precision is not None:
            current["constraint_met"] = current["negative_precision"] >= min_precision
        if best is None or rank(current, min_precision) > rank(best, min_precision):
            best = current
    return best
