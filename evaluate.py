"""Metrics and plots: accuracy, precision, recall, F1, false-alarm rate, confusion matrix."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)


def false_alarm_rate(y_true, y_pred, normal_idx):
    """Share of normal traffic wrongly flagged as an attack: FP / (FP + TN)."""
    normal = y_true == normal_idx
    if normal.sum() == 0:
        return float("nan")
    return float((y_pred[normal] != normal_idx).mean())


def detection_rate(y_true, y_pred, normal_idx):
    """Share of attacks flagged as any attack (attack-vs-normal recall)."""
    attack = y_true != normal_idx
    if attack.sum() == 0:
        return float("nan")
    return float((y_pred[attack] != normal_idx).mean())


def compute(y_true, y_pred, normal_idx, binary):
    avg = "binary" if binary else "macro"
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=avg, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=avg, zero_division=0),
        "detection_rate": detection_rate(y_true, y_pred, normal_idx),
        "false_alarm_rate": false_alarm_rate(y_true, y_pred, normal_idx),
    }


def report(y_true, y_pred, class_names):
    labels = list(range(len(class_names)))
    return classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                 digits=4, zero_division=0)


def plot_confusion(y_true, y_pred, class_names, title, path):
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    size = max(5, 0.6 * len(class_names) + 3)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(labels, class_names, rotation=45, ha="right")
    ax.set_yticks(labels, class_names)
    for i in labels:
        for j in labels:
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(results, metric_names, path, title):
    models = list(results)
    x = np.arange(len(metric_names))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, m in enumerate(models):
        ax.bar(x + i * w - 0.4 + w / 2, [results[m][k] for k in metric_names], w, label=m)
    ax.set_xticks(x, [k.replace("_", " ") for k in metric_names])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(ncol=len(models), fontsize=8, loc="lower center")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

