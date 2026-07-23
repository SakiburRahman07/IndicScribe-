# SPDX-License-Identifier: Apache-2.0
"""Deterministic image-based script classifier for synthetic demos only."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, cast

import cv2
import numpy as np

from indicscribe.schemas import PluginMetadata, ScriptLabel, ScriptPrediction
from indicscribe.utils import atomic_write_json


def image_feature(image: np.ndarray, size: tuple[int, int] = (32, 16)) -> np.ndarray:
    """Build a compact normalized pixel/projection descriptor."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    _, foreground = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    points = cv2.findNonZero(foreground)
    if points is not None:
        x, y, width, height = cv2.boundingRect(points)
        foreground = foreground[y : y + height, x : x + width]
    resized = cv2.resize(foreground, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    horizontal = resized.mean(axis=1)
    vertical = resized.mean(axis=0)
    feature = np.concatenate([resized.ravel(), horizontal, vertical])
    norm = float(np.linalg.norm(feature))
    return np.asarray(feature / norm if norm > 0 else feature, dtype=np.float32)


class SyntheticTemplateScriptClassifier:
    """Nearest-centroid classifier that may run only in the demo profile."""

    classifier_id = "synthetic_template_script_v1"
    classes = tuple(ScriptLabel)
    plugin_metadata: ClassVar[PluginMetadata] = PluginMetadata(
        implementation_version="0.1.0",
        supported_scripts=list(ScriptLabel),
        preprocessing_contract={"profile": "demo", "descriptor": "image_template"},
        dependency_requirements=["numpy", "opencv-python-headless"],
        code_license="Apache-2.0",
        checkpoint_source="run-local synthetic training",
        checkpoint_license="generated fixture only",
    )

    def __init__(self, *, profile: str = "demo", temperature: float = 0.35) -> None:
        if profile != "demo":
            raise ValueError("SyntheticTemplateScriptClassifier is restricted to profile=demo")
        self.temperature = temperature
        self.centroids: dict[ScriptLabel, np.ndarray] = {}

    def fit(
        self,
        images: Sequence[np.ndarray],
        labels: Sequence[ScriptLabel],
    ) -> None:
        if len(images) != len(labels) or not images:
            raise ValueError(
                "Script classifier training requires paired nonempty images and labels"
            )
        features = [image_feature(image) for image in images]
        for label in self.classes:
            selected = [
                feature for feature, actual in zip(features, labels, strict=True) if actual is label
            ]
            if not selected:
                selected = [np.zeros_like(features[0])]
            centroid = np.mean(selected, axis=0)
            norm = np.linalg.norm(centroid)
            self.centroids[label] = centroid / norm if norm else centroid

    def predict_batch(
        self,
        images: Sequence[np.ndarray],
        sample_ids: Sequence[str],
    ) -> list[ScriptPrediction]:
        if len(images) != len(sample_ids):
            raise ValueError("images and sample_ids must have equal length")
        if set(self.centroids) != set(self.classes):
            raise RuntimeError("Script classifier has not been fitted")
        predictions: list[ScriptPrediction] = []
        for image, sample_id in zip(images, sample_ids, strict=True):
            feature = image_feature(image)
            distances = np.array(
                [np.linalg.norm(feature - self.centroids[label]) for label in self.classes],
                dtype=float,
            )
            logits = -distances / max(self.temperature, 1e-6)
            logits -= logits.max()
            probabilities_array = np.exp(logits)
            probabilities_array /= probabilities_array.sum()
            probabilities = {
                label: float(value)
                for label, value in zip(self.classes, probabilities_array, strict=True)
            }
            predicted = max(probabilities, key=probabilities.get)  # type: ignore[arg-type]
            predictions.append(
                ScriptPrediction(
                    sample_id=sample_id,
                    probabilities=probabilities,
                    predicted_script=predicted,
                    calibrated=False,
                )
            )
        return predictions

    def save_checkpoint(self, path: Path) -> None:
        if set(self.centroids) != set(self.classes):
            raise RuntimeError("Cannot save an unfitted classifier")
        path.parent.mkdir(parents=True, exist_ok=True)
        save_archive = cast(Any, np.savez_compressed)
        save_archive(
            path,
            **{label.value: self.centroids[label] for label in self.classes},
        )
        atomic_write_json(
            path.with_suffix(path.suffix + ".json"),
            {
                "classifier_id": self.classifier_id,
                "classes": [label.value for label in self.classes],
                "temperature": self.temperature,
                "demo_only": True,
            },
        )

    def load_checkpoint(self, path: Path) -> None:
        metadata = json.loads(path.with_suffix(path.suffix + ".json").read_text(encoding="utf-8"))
        if metadata.get("classifier_id") != self.classifier_id:
            raise ValueError("Incompatible synthetic script-classifier checkpoint")
        archive = np.load(path)
        self.centroids = {label: archive[label.value] for label in self.classes}
        self.temperature = float(metadata["temperature"])
