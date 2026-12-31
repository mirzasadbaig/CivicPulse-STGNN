"""Regression tests for historical AP and oracle threshold precision."""
import io
from pathlib import Path
import zipfile

import numpy as np
from sklearn.metrics import average_precision_score

from src.evidence_metrics import archived_average_precision, archived_precision_recall_curve


def test_archived_ap_matches_historical_float64_precision():
    # The failing 1.10.0 CI row: largest raw float32 AP mismatch across 210 rows.
    root = Path(__file__).resolve().parents[1]
    archive = root / "paper/evidence/original_archives/CivicPulse_Permutation_Results.zip"
    prefix = "results/benchmark_extension/"
    with zipfile.ZipFile(archive) as saved:
        with np.load(io.BytesIO(saved.read(prefix + "permutation_labels.npz")), allow_pickle=False) as labels:
            y = labels["y"][:210].ravel()
        with np.load(io.BytesIO(saved.read(prefix + "perm_460764_7.npz")), allow_pickle=False) as predictions:
            p = predictions["pred"][:210].ravel()
    assert p.dtype == np.float32
    np.testing.assert_allclose(archived_average_precision(y, p), 0.5827935678664449, rtol=0, atol=1e-10)
    precision, recall, thresholds = archived_precision_recall_curve(y, p)
    assert thresholds.dtype == p.dtype
    np.testing.assert_array_equal(thresholds, np.unique(p))
    np.testing.assert_allclose(-np.sum(np.diff(recall) * precision[:-1]), 0.5827935678664449, rtol=0, atol=1e-10)


def test_archived_ap_handles_ties_without_rescaling_scores():
    y = np.array([1, 0, 1, 0, 1])
    p = np.array([.7, .7, .4, .3, .3], dtype=np.float32)
    original = p.copy()
    expected = average_precision_score(y, p.astype(np.float64))
    np.testing.assert_allclose(archived_average_precision(y, p), expected, rtol=0, atol=1e-12)
    _, _, thresholds = archived_precision_recall_curve(y, p)
    np.testing.assert_array_equal(thresholds, np.unique(p))
    np.testing.assert_array_equal(p, original)
