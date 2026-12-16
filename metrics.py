"""Accuracy and macro-F1, computed directly (no sklearn)."""
import numpy as np


def accuracy(y_true, y_pred):
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def macro_f1(y_true, y_pred, n_classes=4):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    f1s = []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall)
                     if precision + recall else 0.0)
    return float(np.mean(f1s))


def per_class_accuracy(y_true, y_pred, n_classes=4):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {}
    for c in range(n_classes):
        mask = y_true == c
        out[c] = float((y_pred[mask] == c).mean()) if mask.any() else 0.0
    return out
