# SPDX-License-Identifier: Apache-2.0
"""Image-template recognizer used exclusively by the deterministic demo."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from indicscribe.schemas import PluginMetadata, RecognitionPrediction, ScriptLabel
from indicscribe.script_id.template import image_feature
from indicscribe.unicode_utils import CTCTokenizer, normalize_nfc
from indicscribe.utils import atomic_write_json


class SyntheticTemplateRecognizer:
    """Nearest-template image recognizer with honest distance-derived scores."""

    preprocessing_contract: ClassVar[dict[str, Any]] = {
        "color": "grayscale",
        "height": "variable",
        "width": "variable",
        "normalization": "otsu foreground and fixed descriptor",
    }
    plugin_metadata: ClassVar[PluginMetadata] = PluginMetadata(
        implementation_version="0.1.0",
        supported_scripts=[ScriptLabel.BENGALI, ScriptLabel.DEVANAGARI],
        preprocessing_contract=preprocessing_contract,
        dependency_requirements=["numpy", "opencv-python-headless"],
        code_license="Apache-2.0",
        checkpoint_source="run-local synthetic training",
        checkpoint_license="generated fixture only",
    )

    def __init__(
        self,
        recognizer_id: str,
        supported_scripts: tuple[ScriptLabel, ...],
        *,
        profile: str = "demo",
    ) -> None:
        if profile != "demo":
            raise ValueError("SyntheticTemplateRecognizer is restricted to profile=demo")
        self.recognizer_id = recognizer_id
        self.supported_scripts = supported_scripts
        self.features: np.ndarray | None = None
        self.labels: list[str] = []
        self.tokenizer = CTCTokenizer(tokens=())

    def fit(
        self,
        records: Iterable[tuple[np.ndarray, str]],
        validation: Iterable[tuple[np.ndarray, str]],
    ) -> dict[str, Any]:
        training = list(records)
        validation_records = list(validation)
        if not training:
            raise ValueError("Template recognizer requires at least one training image")
        self.features = np.vstack([image_feature(image) for image, _ in training])
        self.labels = [text for _, text in training]
        self.tokenizer = CTCTokenizer.from_texts(self.labels, mode="grapheme")
        validation_exact = 0
        if validation_records:
            predictions = self.predict_batch(
                [image for image, _ in validation_records],
                [f"validation-{index}" for index in range(len(validation_records))],
            )
            validation_exact = sum(
                prediction.hypothesis_nfc == normalize_nfc(reference)
                for prediction, (_, reference) in zip(predictions, validation_records, strict=True)
            )
        return {
            "backend": self.recognizer_id,
            "training_samples": len(training),
            "validation_samples": len(validation_records),
            "validation_exact_accuracy": validation_exact / max(len(validation_records), 1),
            "demo_only": True,
        }

    def predict_batch(
        self,
        images: Sequence[np.ndarray],
        sample_ids: Sequence[str],
    ) -> list[RecognitionPrediction]:
        if len(images) != len(sample_ids):
            raise ValueError("images and sample_ids must have equal length")
        if self.features is None or not self.labels:
            raise RuntimeError("Recognizer has not been fitted")
        results: list[RecognitionPrediction] = []
        for image, sample_id in zip(images, sample_ids, strict=True):
            start = time.perf_counter()
            feature = image_feature(image)
            distances = np.linalg.norm(self.features - feature[None, :], axis=1)
            index = int(np.argmin(distances))
            raw = self.labels[index]
            distance = float(distances[index])
            score = -distance
            confidence = float(np.exp(-2.0 * distance))
            entropy = float(
                -confidence * np.log(max(confidence, 1e-9))
                - (1 - confidence) * np.log(max(1 - confidence, 1e-9))
            )
            results.append(
                RecognitionPrediction(
                    sample_id=sample_id,
                    model_id=self.recognizer_id,
                    supported_script=self.supported_scripts[0]
                    if len(self.supported_scripts) == 1
                    else None,
                    hypothesis_raw=raw,
                    hypothesis_nfc=normalize_nfc(raw),
                    sequence_score=score,
                    calibrated_confidence=confidence,
                    token_scores=[confidence] * len(self.tokenizer.encode(raw)),
                    entropy=entropy,
                    blank_ratio=0.0,
                    recognizer_agreement=1.0,
                    latency_ms=(time.perf_counter() - start) * 1000.0,
                    operation_log=[],
                )
            )
        return results

    def save_checkpoint(self, path: Path) -> None:
        if self.features is None:
            raise RuntimeError("Cannot save an unfitted recognizer")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, features=self.features)
        atomic_write_json(
            path.with_suffix(path.suffix + ".json"),
            {
                "recognizer_id": self.recognizer_id,
                "supported_scripts": [script.value for script in self.supported_scripts],
                "labels": self.labels,
                "tokenizer": self.tokenizer.to_metadata(),
                "preprocessing_contract": self.preprocessing_contract,
                "demo_only": True,
            },
        )

    def load_checkpoint(self, path: Path) -> None:
        metadata = json.loads(path.with_suffix(path.suffix + ".json").read_text(encoding="utf-8"))
        if metadata["recognizer_id"] != self.recognizer_id:
            raise ValueError("Recognizer ID does not match checkpoint")
        if tuple(metadata["supported_scripts"]) != tuple(
            script.value for script in self.supported_scripts
        ):
            raise ValueError("Supported scripts do not match checkpoint")
        self.features = np.load(path)["features"]
        self.labels = list(metadata["labels"])
        tokenizer = metadata["tokenizer"]
        self.tokenizer = CTCTokenizer(
            tokens=tuple(tokenizer["tokens"]),
            mode=tokenizer["mode"],
            blank_token=tokenizer["blank_token"],
            unknown_token=tokenizer["unknown_token"],
        )

    def tokenizer_metadata(self) -> dict[str, Any]:
        return self.tokenizer.to_metadata()

    def device_metadata(self) -> dict[str, Any]:
        return {"device": "cpu", "precision": "float32", "parameters": 0, "demo_only": True}
