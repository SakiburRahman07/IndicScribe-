from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from indicscribe.recognition import SyntheticTemplateRecognizer
from indicscribe.schemas import ScriptLabel
from indicscribe.script_id import SyntheticTemplateScriptClassifier


def _images() -> tuple[np.ndarray, np.ndarray]:
    left = np.full((32, 80), 255, dtype=np.uint8)
    right = left.copy()
    cv2.rectangle(left, (4, 5), (25, 27), 0, -1)
    cv2.circle(right, (55, 16), 10, 0, -1)
    return left, right


def test_template_script_classifier_round_trip(tmp_path: Path) -> None:
    left, right = _images()
    classifier = SyntheticTemplateScriptClassifier(profile="demo")
    classifier.fit([left, right], [ScriptLabel.BENGALI, ScriptLabel.DEVANAGARI])
    predictions = classifier.predict_batch([left, right], ["a", "b"])
    assert predictions[0].predicted_script is ScriptLabel.BENGALI
    assert predictions[1].predicted_script is ScriptLabel.DEVANAGARI
    path = tmp_path / "script.npz"
    classifier.save_checkpoint(path)
    restored = SyntheticTemplateScriptClassifier(profile="demo")
    restored.load_checkpoint(path)
    assert restored.predict_batch([left], ["a"])[0].predicted_script is ScriptLabel.BENGALI
    with pytest.raises(ValueError, match="restricted"):
        SyntheticTemplateScriptClassifier(profile="paper")


def test_template_recognizer_round_trip(tmp_path: Path) -> None:
    left, right = _images()
    recognizer = SyntheticTemplateRecognizer(
        "fixture",
        (ScriptLabel.BENGALI,),
        profile="demo",
    )
    metadata = recognizer.fit(
        [(left, "বাংলা"), (right, "লেখা")],
        [(left, "বাংলা")],
    )
    assert metadata["validation_exact_accuracy"] == 1
    prediction = recognizer.predict_batch([right], ["b"])[0]
    assert prediction.hypothesis_nfc == "লেখা"
    path = tmp_path / "recognizer.npz"
    recognizer.save_checkpoint(path)
    restored = SyntheticTemplateRecognizer(
        "fixture",
        (ScriptLabel.BENGALI,),
        profile="demo",
    )
    restored.load_checkpoint(path)
    assert restored.predict_batch([left], ["a"])[0].hypothesis_raw == "বাংলা"
    assert restored.device_metadata()["device"] == "cpu"
    with pytest.raises(ValueError, match="restricted"):
        SyntheticTemplateRecognizer("bad", (ScriptLabel.BENGALI,), profile="paper")


def test_template_models_require_fit() -> None:
    left, _ = _images()
    classifier = SyntheticTemplateScriptClassifier(profile="demo")
    with pytest.raises(RuntimeError, match="fitted"):
        classifier.predict_batch([left], ["a"])
    recognizer = SyntheticTemplateRecognizer("x", (ScriptLabel.BENGALI,), profile="demo")
    with pytest.raises(ValueError, match="at least one"):
        recognizer.fit([], [])
    with pytest.raises(RuntimeError, match="fitted"):
        recognizer.predict_batch([left], ["a"])
