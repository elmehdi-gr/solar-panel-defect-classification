"""Classification metrics, shared by training, evaluation and the app."""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """y_true: (N,) integer labels. y_prob: (N, C) softmax probabilities."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n_classes = y_prob.shape[1]
    y_pred = y_prob.argmax(axis=1)

    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    try:
        if n_classes == 2:
            auc = roc_auc_score(y_true, y_prob[:, 1])
        else:
            p = y_prob / y_prob.sum(axis=1, keepdims=True)
            auc = roc_auc_score(y_true, p, multi_class="ovr", average="macro",
                                labels=list(range(n_classes)))
        out["auc_macro"] = float(auc)
    except ValueError:  # a class is missing from y_true
        out["auc_macro"] = None
    out["confusion_matrix"] = confusion_matrix(
        y_true, y_pred, labels=list(range(n_classes))).tolist()
    return out
