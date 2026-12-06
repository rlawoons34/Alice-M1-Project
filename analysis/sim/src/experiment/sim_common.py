"""Shared scoring and provenance helpers for Sim runs."""
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
KST = timezone(timedelta(hours=9))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def metrics(y, pred, probability):
    ff, fs, sf, ss = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return dict(n=len(y), accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average="macro"), failure_recall=ff / (ff + fs),
                success_recall=ss / (ss + sf), roc_auc_success=roc_auc_score(y, probability),
                fail_as_fail=ff, fail_as_success=fs, success_as_fail=sf, success_as_success=ss)


def now():
    return datetime.now(KST)


def stamp():
    return now().strftime("%Y%m%d_%H%M%S_%f")
