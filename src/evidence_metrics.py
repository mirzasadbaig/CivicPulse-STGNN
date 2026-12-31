"""Precision-stable ranking metrics for archived evidence verification.

Scikit-learn 1.10 computes unweighted PR counts in the floating score
dtype, whereas 1.9.1 used float64 on NumPy. Promote only rank-score inputs
so saved float32 probabilities, ordering and threshold decisions stay intact.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


def archived_average_precision(labels, scores):
    """Recompute average precision on losslessly promoted archived scores."""
    return average_precision_score(labels, np.asarray(scores, dtype=np.float64))


def archived_precision_recall_curve(labels, scores):
    """Use float64 PR counts but retain the archived dtype of thresholds."""
    scores = np.asarray(scores)
    precision, recall, thresholds = precision_recall_curve(
        labels, scores.astype(np.float64, copy=False)
    )
    return precision, recall, thresholds.astype(scores.dtype, copy=False)
