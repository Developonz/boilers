"""Metrics for sensor-window risk classification."""

import numpy as np


def direct_metrics(y, scores, threshold, predictions=None):
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        fbeta_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if not len(y):
        return dict(rows=0, status="no_evaluable_rows", threshold=float(threshold))
    pred = scores >= threshold if predictions is None else np.asarray(predictions, dtype=bool)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        rows=len(y),
        negative=int((y == 0).sum()),
        positive=int(y.sum()),
        prevalence=float(y.mean()),
        threshold=float(threshold),
        precision=float(precision_score(y, pred, zero_division=0)) if pred.any() else None,
        recall=float(recall_score(y, pred, zero_division=0)) if y.any() else None,
        f05=float(fbeta_score(y, pred, beta=0.5, zero_division=0)),
        f1=float(f1_score(y, pred, zero_division=0)),
        f2=float(fbeta_score(y, pred, beta=2, zero_division=0)),
        macro_f05=float(
            fbeta_score(y, pred, beta=0.5, average="macro", labels=[0, 1], zero_division=0)
        ),
        macro_f1=float(
            fbeta_score(y, pred, beta=1, average="macro", labels=[0, 1], zero_division=0)
        ),
        macro_f2=float(
            fbeta_score(y, pred, beta=2, average="macro", labels=[0, 1], zero_division=0)
        ),
        specificity=float(tn / (tn + fp)) if tn + fp else None,
        average_precision=float(average_precision_score(y, scores))
        if len(np.unique(y)) == 2
        else None,
        roc_auc=float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else None,
        random_roc_auc=0.5,
        random_average_precision=float(y.mean()),
        logloss=float(log_loss(y, np.column_stack([1 - scores, scores]), labels=[0, 1])),
        brier=float(brier_score_loss(y, scores)),
        accuracy=float(accuracy_score(y, pred)),
        true_positive=int(tp),
        false_positive=int(fp),
        false_negative=int(fn),
        true_negative=int(tn),
        predicted_positive_fraction=float(pred.mean()),
    )
