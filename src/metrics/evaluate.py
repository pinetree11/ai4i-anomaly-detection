import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve


def recall_at_top_k(y_true, scores, k_ratio: float = 0.0339) -> float:
    """Recall when the top k_ratio highest anomaly scores are predicted anomalous."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores)

    k = max(1, int(round(len(scores) * k_ratio)))
    top_idx = np.argsort(scores)[-k:]
    predicted = np.zeros_like(y_true)
    predicted[top_idx] = 1

    positives = y_true.sum()
    if positives == 0:
        return 0.0

    return float((predicted & y_true).sum() / positives)


def best_f1_from_scores(y_true, scores) -> tuple[float, float]:
    """Find the best F1 score and threshold from anomaly scores."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1_values = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best_idx = int(np.nanargmax(f1_values))

    if best_idx >= len(thresholds):
        threshold = float(thresholds[-1])
    else:
        threshold = float(thresholds[best_idx])

    return float(f1_values[best_idx]), threshold


def evaluate_anomaly_scores(y_true, scores, k_ratio: float = 0.0339) -> dict[str, float]:
    """Return common metrics for anomaly score comparison."""
    pr_auc = average_precision_score(y_true, scores)
    recall_k = recall_at_top_k(y_true, scores, k_ratio=k_ratio)
    best_f1, threshold = best_f1_from_scores(y_true, scores)
    y_pred = (np.asarray(scores) >= threshold).astype(int)

    return {
        "pr_auc": float(pr_auc),
        "recall_at_top_k": float(recall_k),
        "best_f1": float(best_f1),
        "best_threshold": float(threshold),
        "f1_at_best_threshold": float(f1_score(y_true, y_pred)),
    }

