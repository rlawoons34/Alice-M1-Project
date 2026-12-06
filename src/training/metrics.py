"""분류 지표. 실패 라벨=0, 성공 라벨=1."""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score

METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "failure_recall", "success_recall", "auc")


def compute(y, pred, s):
    y, pred, s = np.asarray(y), np.asarray(pred), np.asarray(s, float)
    both = len(np.unique(y)) == 2
    return dict(
        n=int(len(y)),
        accuracy=float(accuracy_score(y, pred)),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)) if both else np.nan,
        macro_f1=float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0)),
        failure_recall=float(recall_score(y, pred, pos_label=0, zero_division=0)) if (y == 0).any() else np.nan,
        success_recall=float(recall_score(y, pred, pos_label=1, zero_division=0)) if (y == 1).any() else np.nan,
        auc=float(roc_auc_score(y, s)) if both else np.nan,
    )
