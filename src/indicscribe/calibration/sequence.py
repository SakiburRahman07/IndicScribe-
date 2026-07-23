# SPDX-License-Identifier: Apache-2.0
"""Sequence correctness calibration fitted only on calibration data."""

from __future__ import annotations

from typing import ClassVar, Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from indicscribe.exceptions import CalibrationError
from indicscribe.schemas import PluginMetadata, ScriptLabel


class SequenceCorrectnessCalibrator:
    """Map heterogeneous recognition features to correctness probability."""

    calibrator_id = "sequence_correctness_v1"
    plugin_metadata: ClassVar[PluginMetadata] = PluginMetadata(
        implementation_version="0.1.0",
        supported_scripts=[ScriptLabel.BENGALI, ScriptLabel.DEVANAGARI],
        dependency_requirements=["scikit-learn"],
        code_license="Apache-2.0",
    )

    def __init__(
        self,
        method: Literal["logistic", "isotonic"] = "logistic",
        *,
        minimum_samples: int = 6,
    ) -> None:
        self.method = method
        self.minimum_samples = minimum_samples
        self.model: LogisticRegression | IsotonicRegression | None = None
        self.feature_count: int | None = None

    def fit(self, features: np.ndarray, labels: np.ndarray) -> None:
        features = np.asarray(features, dtype=float)
        labels = np.asarray(labels, dtype=int)
        if features.ndim != 2 or len(features) != len(labels):
            raise CalibrationError("Calibration features must be a 2D array paired with labels")
        if len(labels) < self.minimum_samples:
            raise CalibrationError(
                f"Calibration needs at least {self.minimum_samples} samples, got {len(labels)}"
            )
        if len(np.unique(labels)) < 2:
            raise CalibrationError("Calibration labels are degenerate; both outcomes are required")
        self.feature_count = features.shape[1]
        if self.method == "logistic":
            model = LogisticRegression(C=1.0, max_iter=1000, random_state=0)
            model.fit(features, labels)
            self.model = model
        else:
            if features.shape[1] != 1:
                raise CalibrationError("Isotonic calibration accepts exactly one feature")
            model = IsotonicRegression(out_of_bounds="clip")
            model.fit(features[:, 0], labels)
            self.model = model

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if self.model is None or self.feature_count is None:
            raise CalibrationError("Calibrator has not been fitted")
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or features.shape[1] != self.feature_count:
            raise CalibrationError(
                f"Expected {self.feature_count} calibration features, got shape {features.shape}"
            )
        if isinstance(self.model, LogisticRegression):
            return np.asarray(self.model.predict_proba(features)[:, 1], dtype=float)
        return np.asarray(self.model.predict(features[:, 0]), dtype=float)

    def metadata(self) -> dict[str, object]:
        return {
            "calibrator_id": self.calibrator_id,
            "plugin": self.plugin_metadata.model_dump(mode="json"),
            "method": self.method,
            "minimum_samples": self.minimum_samples,
            "feature_count": self.feature_count,
            "fitted": self.model is not None,
        }


def calibration_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    bins: int = 10,
) -> dict[str, object]:
    """Compute ECE, adaptive ECE, Brier score, NLL, and reliability bins."""
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-9, 1 - 1e-9)
    labels = np.asarray(labels, dtype=float)
    if len(probabilities) != len(labels):
        raise ValueError("Probabilities and labels must have equal length")
    if len(labels) == 0:
        return {
            "sample_count": 0,
            "ece": None,
            "adaptive_ece": None,
            "brier": None,
            "nll": None,
            "reliability": [],
        }
    brier = float(np.mean((probabilities - labels) ** 2))
    nll = float(-np.mean(labels * np.log(probabilities) + (1 - labels) * np.log(1 - probabilities)))
    edges = np.linspace(0, 1, bins + 1)
    reliability: list[dict[str, float | int]] = []
    ece = 0.0
    for index in range(bins):
        include_right = index == bins - 1
        mask = (probabilities >= edges[index]) & (
            probabilities <= edges[index + 1] if include_right else probabilities < edges[index + 1]
        )
        if not mask.any():
            continue
        confidence = float(probabilities[mask].mean())
        accuracy = float(labels[mask].mean())
        count = int(mask.sum())
        ece += count / len(labels) * abs(confidence - accuracy)
        reliability.append(
            {
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "confidence": confidence,
                "accuracy": accuracy,
                "count": count,
            }
        )
    order = np.argsort(probabilities)
    adaptive_ece = 0.0
    for chunk in np.array_split(order, min(bins, len(order))):
        if len(chunk):
            adaptive_ece += (
                len(chunk)
                / len(labels)
                * abs(float(probabilities[chunk].mean() - labels[chunk].mean()))
            )
    return {
        "sample_count": len(labels),
        "ece": float(ece),
        "adaptive_ece": float(adaptive_ece),
        "brier": brier,
        "nll": nll,
        "reliability": reliability,
    }


def select_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    target_risk: float,
    target_coverage: float | None = None,
) -> dict[str, float]:
    """Select and freeze a threshold using calibration outcomes only."""
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if len(probabilities) == 0:
        raise CalibrationError("Cannot select a threshold from zero calibration samples")
    candidates = np.unique(np.concatenate([[0.0, 1.0], probabilities]))
    feasible: list[tuple[float, float, float]] = []
    for threshold in candidates:
        selected = probabilities >= threshold
        coverage = float(selected.mean())
        risk = float(1 - labels[selected].mean()) if selected.any() else 0.0
        if risk <= target_risk and (target_coverage is None or coverage >= target_coverage):
            feasible.append((coverage, -float(threshold), risk))
    if feasible:
        coverage, negative_threshold, risk = max(feasible)
        threshold = -negative_threshold
    else:
        threshold = 1.0
        selected = probabilities >= threshold
        coverage = float(selected.mean())
        risk = float(1 - labels[selected].mean()) if selected.any() else 0.0
    return {
        "threshold": float(threshold),
        "estimated_risk": float(risk),
        "coverage": float(coverage),
        "target_risk": float(target_risk),
    }
