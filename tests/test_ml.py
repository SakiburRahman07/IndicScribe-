from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

pytest.importorskip("torch")

from indicscribe.config import IndicScribeConfig
from indicscribe.exceptions import CheckpointCompatibilityError
from indicscribe.pipeline import IndicScribePipeline
from indicscribe.recognition.crnn import (
    CRNNConfig,
    CRNNCTCRecognizer,
    _stable_log_probabilities,
    prefix_beam_search,
)
from indicscribe.schemas import ScriptLabel
from indicscribe.script_id.cnn import TorchScriptClassifier
from indicscribe.unicode_utils import CTCTokenizer

pytestmark = pytest.mark.ml


def _tiny_images() -> tuple[np.ndarray, np.ndarray]:
    left = np.full((16, 32), 255, dtype=np.uint8)
    right = left.copy()
    cv2.rectangle(left, (3, 3), (12, 13), 0, -1)
    cv2.circle(right, (23, 8), 6, 0, -1)
    return left, right


def test_compact_script_cnn_training_checkpoint(tmp_path: Path) -> None:
    left, right = _tiny_images()
    progress: list[tuple[str, dict[str, object]]] = []
    classifier = TorchScriptClassifier(
        epochs=1,
        batch_size=2,
        seed=3,
        progress_callback=lambda event, values: progress.append((event, values)),
    )
    classifier.fit(
        [left, right, left, right],
        [
            ScriptLabel.BENGALI,
            ScriptLabel.DEVANAGARI,
            ScriptLabel.BENGALI,
            ScriptLabel.DEVANAGARI,
        ],
    )
    temperature = classifier.fit_temperature(
        [left, right],
        [ScriptLabel.BENGALI, ScriptLabel.DEVANAGARI],
    )
    assert 0.5 <= temperature <= 3
    predictions = classifier.predict_batch(
        [left, right, left, right, left],
        ["a", "b", "c", "d", "e"],
    )
    assert len(predictions) == 5
    epoch_events = [values for event, values in progress if event == "epoch"]
    assert epoch_events[-1]["training_loss"] is not None
    assert sum(event == "batch" for event, _ in progress) == 2
    prediction_events = [values for event, values in progress if event == "predict_batch"]
    assert [event["completed"] for event in prediction_events] == [1, 2, 3]
    assert all(abs(sum(item.probabilities.values()) - 1) < 1e-6 for item in predictions)
    checkpoint = tmp_path / "script.pt"
    classifier.save_checkpoint(checkpoint)
    restored = TorchScriptClassifier(epochs=1)
    restored.load_checkpoint(checkpoint)
    assert len(restored.predict_batch([left], ["a"])) == 1


def test_tiny_crnn_training_checkpoint_round_trip(tmp_path: Path) -> None:
    left, right = _tiny_images()
    tokenizer = CTCTokenizer.from_texts(["ক", "ख"], mode="grapheme")
    config = CRNNConfig(
        image_height=16,
        max_width=48,
        cnn_channels=8,
        hidden_size=8,
        recurrent_layers=1,
        dropout=0,
        epochs=1,
        batch_size=2,
        patience=1,
        amp=False,
        tokenizer_mode="grapheme",
        seed=11,
    )
    progress: list[tuple[str, dict[str, object]]] = []
    recognizer = CRNNCTCRecognizer(
        "tiny",
        (ScriptLabel.BENGALI, ScriptLabel.DEVANAGARI),
        tokenizer,
        config=config,
        progress_callback=lambda event, values: progress.append((event, values)),
    )
    metadata = recognizer.fit(
        [(left, "ক"), (right, "ख"), (left, "ক"), (right, "ख")],
        [(left, "ক"), (right, "ख")],
    )
    assert metadata["selection_split"] == "validation"
    assert not metadata["test_accessed"]
    assert progress[-1][0] == "epoch"
    assert progress[-1][1]["validation_grapheme_cer"] is not None
    predictions = recognizer.predict_batch([left, right, left], ["a", "b", "c"])
    assert len(predictions) == 3
    prediction_events = [values for event, values in progress if event == "predict_batch"]
    assert prediction_events[-1] == {"completed": 2, "total": 2}
    checkpoint = tmp_path / "crnn.pt"
    recognizer.save_checkpoint(checkpoint)
    saved = json.loads(checkpoint.with_suffix(".pt.json").read_text(encoding="utf-8"))
    assert saved["parameter_count"] > 0
    restored = CRNNCTCRecognizer(
        "tiny",
        (ScriptLabel.BENGALI, ScriptLabel.DEVANAGARI),
        tokenizer,
        config=config,
    )
    restored.load_checkpoint(checkpoint)
    assert restored.tokenizer_metadata() == tokenizer.to_metadata()
    assert restored.device_metadata()["parameter_count"] > 0
    wrong_tokenizer = CTCTokenizer.from_texts(["অ"], mode="grapheme")
    incompatible = CRNNCTCRecognizer(
        "tiny",
        (ScriptLabel.BENGALI, ScriptLabel.DEVANAGARI),
        wrong_tokenizer,
        config=config,
    )
    with pytest.raises(CheckpointCompatibilityError, match="Tokenizer"):
        incompatible.load_checkpoint(checkpoint)


def test_prefix_beam_search_and_contract_errors() -> None:
    log_probabilities = np.log(
        np.array(
            [
                [0.1, 0.8, 0.1],
                [0.7, 0.2, 0.1],
                [0.1, 0.8, 0.1],
            ]
        )
    )
    assert prefix_beam_search(log_probabilities, blank_id=0, beam_width=3) == [1, 1]
    tokenizer = CTCTokenizer.from_texts(["ক"])
    with pytest.raises(ValueError, match="do not match"):
        CRNNCTCRecognizer(
            "x",
            (ScriptLabel.BENGALI,),
            tokenizer,
            config=CRNNConfig(tokenizer_mode="codepoint"),
        )


def test_amp_log_probability_statistics_remain_finite() -> None:
    unstable = np.asarray(
        [[0.0, -1000.0, np.nan], [-np.inf, -2.0, np.inf]],
        dtype=np.float16,
    )
    stable = _stable_log_probabilities(unstable)
    probabilities = np.exp(np.clip(stable, -80.0, 0.0))
    entropy = -np.sum(
        probabilities * np.log(np.clip(probabilities, 1e-12, 1.0)),
        axis=1,
    )
    assert stable.dtype == np.float64
    assert np.isfinite(stable).all()
    assert np.isfinite(entropy).all()


def test_quick_profile_wires_real_neural_backends(tmp_path: Path) -> None:
    rows = []
    splits = ["train", "train", "train", "validation"]
    for index, split in enumerate(splits):
        image = np.full((16, 32), 255, dtype=np.uint8)
        cv2.rectangle(image, (3 + index, 3), (12 + index, 13), 0, -1)
        path = tmp_path / f"word-{index}.png"
        assert cv2.imwrite(str(path), image)
        rows.append(
            {
                "sample_id": f"word-{index}",
                "path": str(path),
                "dataset_id": "tiny-real",
                "sample_type": "word",
                "script": "bengali",
                "page_id": f"page-{index}",
                "writer_id": f"writer-{index}",
                "split": split,
                "transcription_raw": "ক",
                "license": "test fixture",
            }
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(rows), encoding="utf-8")
    config_path = tmp_path / "quick.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "profile": "quick",
                "seed": 5,
                "data": {
                    "adapter": "generic",
                    "input_path": str(manifest),
                    "data_roots": [str(tmp_path)],
                    "dataset_id": "tiny-real",
                    "license": "test fixture",
                },
                "models": {
                    "script_backend": "compact_cnn",
                    "recognizer_backend": "crnn_ctc",
                    "device": "cpu",
                    "epochs": 1,
                    "batch_size": 2,
                },
                "preprocessing": {
                    "target_height": 16,
                    "max_width": 48,
                    "padding": 0,
                    "detect_page_boundary": False,
                },
                "output": {"root": str(tmp_path / "outputs")},
                "robustness": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    config = IndicScribeConfig.from_yaml(config_path)
    result = IndicScribePipeline(config).run(through_stage="train-recognizer")
    assert result.status == "completed_through_train-recognizer"
    assert (result.run_dir / "checkpoints" / "bengali_recognizer.pt").is_file()
    assert not (result.run_dir / "checkpoints" / "joint_recognizer.pt").exists()
