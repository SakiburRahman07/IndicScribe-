from __future__ import annotations

import numpy as np
import pytest

from indicscribe.calibration import (
    SequenceCorrectnessCalibrator,
    calibration_metrics,
    select_threshold,
)
from indicscribe.evaluation.metrics import (
    bbox_iou,
    edit_counts,
    layout_metrics,
    recognition_metrics,
    risk_coverage,
    sequence_metrics,
)
from indicscribe.evaluation.statistics import (
    comparison_record,
    group_bootstrap_ci,
    holm_correction,
    paired_permutation_test,
    paired_wilcoxon,
)
from indicscribe.exceptions import CalibrationError
from indicscribe.schemas import BBox, RegionPrediction, SampleType


def test_edit_and_sequence_metrics() -> None:
    counts = edit_counts(list("abc"), list("axc!"))
    assert counts == {"distance": 2, "insertions": 1, "deletions": 0, "substitutions": 1}
    metrics = sequence_metrics("e\u0301", "é", mode="grapheme")
    assert metrics["canonical_equivalence_only"]
    assert sequence_metrics("a b", "a c", mode="word")["error_rate"] == 0.5


def test_recognition_aggregates_by_script() -> None:
    rows = [
        {
            "reference_raw": "বাংলা",
            "reference_nfc": "বাংলা",
            "hypothesis_raw": "বাংলা",
            "hypothesis_nfc": "বাংলা",
            "script": "bengali",
        },
        {
            "reference_raw": "भारत",
            "reference_nfc": "भारत",
            "hypothesis_raw": "भार",
            "hypothesis_nfc": "भार",
            "script": "devanagari",
        },
    ]
    summary = recognition_metrics(rows)
    assert summary["sample_count"] == 2
    assert set(summary["by_script"]) == {"bengali", "devanagari"}


def test_layout_iou_and_matching() -> None:
    truth = BBox(xmin=0, ymin=0, xmax=10, ymax=10)
    prediction = RegionPrediction(
        sample_id="x",
        sample_type=SampleType.WORD,
        bbox=truth,
        reading_order=0,
        confidence=1,
    )
    assert bbox_iou(truth, truth) == 1
    assert layout_metrics([truth], [prediction])["0.5"]["f1"] == 1
    assert layout_metrics([], [])["reading_order_accuracy"] is None


def test_risk_coverage_contract() -> None:
    result = risk_coverage([0.9, 0.8, 0.1], [0, 1, 1])
    assert result["sample_count"] == 3
    assert 0 <= result["aurc"] <= 1
    assert result["fixed_coverages"]["1.0"]["review_rate"] == 0
    assert risk_coverage([], [])["aurc"] is None
    with pytest.raises(ValueError, match="equal"):
        risk_coverage([0.1], [])


def test_logistic_and_isotonic_calibration() -> None:
    features = np.array([[x, 1 - x] for x in np.linspace(0, 1, 12)])
    labels = np.array([0] * 6 + [1] * 6)
    logistic = SequenceCorrectnessCalibrator("logistic", minimum_samples=6)
    logistic.fit(features, labels)
    probabilities = logistic.predict_proba(features)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    isotonic = SequenceCorrectnessCalibrator("isotonic", minimum_samples=6)
    isotonic.fit(features[:, :1], labels)
    assert len(isotonic.predict_proba(features[:, :1])) == 12


def test_calibration_safeguards_and_metrics() -> None:
    model = SequenceCorrectnessCalibrator(minimum_samples=3)
    with pytest.raises(CalibrationError, match="at least"):
        model.fit(np.zeros((2, 1)), np.array([0, 1]))
    with pytest.raises(CalibrationError, match="degenerate"):
        model.fit(np.zeros((3, 1)), np.ones(3))
    with pytest.raises(CalibrationError, match="not been fitted"):
        model.predict_proba(np.ones((1, 1)))
    summary = calibration_metrics(np.array([0.1, 0.9]), np.array([0, 1]), bins=2)
    assert summary["sample_count"] == 2
    assert summary["brier"] < 0.02
    assert calibration_metrics(np.array([]), np.array([]))["ece"] is None
    with pytest.raises(ValueError, match="equal"):
        calibration_metrics(np.array([0.2]), np.array([]))


def test_threshold_fitting() -> None:
    selected = select_threshold(
        np.array([0.95, 0.8, 0.2]),
        np.array([1, 1, 0]),
        target_risk=0.1,
    )
    assert selected["estimated_risk"] <= 0.1
    with pytest.raises(CalibrationError, match="zero"):
        select_threshold(np.array([]), np.array([]), target_risk=0.1)


def test_statistics_are_seeded_and_corrected() -> None:
    values = [1, 2, 3, 4]
    groups = ["a", "a", "b", "b"]
    first = group_bootstrap_ci(values, groups, replicates=200, seed=5)
    second = group_bootstrap_ci(values, groups, replicates=200, seed=5)
    assert first == second
    permutation = paired_permutation_test([1, 2, 3], [2, 3, 4], permutations=300, seed=2)
    assert permutation["mean_difference"] == -1
    assert paired_wilcoxon([1, 2, 3], [1, 3, 4])["p_value"] <= 1
    corrected = holm_correction([0.01, 0.03, 0.2])
    assert all(0 <= value <= 1 for value in corrected)
    record = comparison_record("a_vs_b", [1, 2], [2, 3])
    assert record["comparison"] == "a_vs_b"
