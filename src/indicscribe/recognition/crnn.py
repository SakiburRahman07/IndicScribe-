# SPDX-License-Identifier: Apache-2.0
"""Compact PyTorch CRNN-CTC reference recognizer."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import cv2
import numpy as np

from indicscribe.evaluation.metrics import sequence_metrics
from indicscribe.exceptions import (
    CheckpointCompatibilityError,
    OptionalDependencyError,
)
from indicscribe.schemas import PluginMetadata, RecognitionPrediction, ScriptLabel
from indicscribe.unicode_utils import CTCTokenizer, normalize_nfc
from indicscribe.utils import atomic_write_json


def _torch() -> Any:
    try:
        import torch
    except ImportError as error:
        raise OptionalDependencyError(
            "CRNN-CTC requires the ml extra: pip install 'indicscribe[ml]'"
        ) from error
    return torch


@dataclass(frozen=True)
class CRNNConfig:
    image_height: int = 64
    max_width: int = 1024
    cnn_channels: int = 96
    hidden_size: int = 128
    recurrent_layers: int = 2
    dropout: float = 0.1
    epochs: int = 10
    batch_size: int = 8
    learning_rate: float = 1e-3
    gradient_clip: float = 5.0
    patience: int = 3
    seed: int = 1729
    amp: bool = True
    beam_search: bool = False
    beam_width: int = 8
    tokenizer_mode: Literal["codepoint", "grapheme"] = "grapheme"


def _prepare_sequence_image(
    image: np.ndarray,
    image_height: int,
    max_width: int,
) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    scale = image_height / max(gray.shape[0], 1)
    width = min(max_width, max(4, round(gray.shape[1] * scale)))
    resized = cv2.resize(gray, (width, image_height), interpolation=cv2.INTER_AREA)
    return (255 - resized).astype(np.float32) / 255.0


def _output_length(width: int) -> int:
    return max(1, width // 4)


def _stable_log_probabilities(values: np.ndarray) -> np.ndarray:
    """Promote AMP output and replace non-finite tails before CPU statistics."""
    promoted = np.asarray(values, dtype=np.float64)
    return np.nan_to_num(promoted, nan=-80.0, neginf=-80.0, posinf=0.0)


class CRNNNetwork:
    """Factory for a width-preserving CNN + bidirectional LSTM."""

    @staticmethod
    def build(vocabulary_size: int, config: CRNNConfig) -> Any:
        torch = _torch()

        class Network(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.features = torch.nn.Sequential(
                    torch.nn.Conv2d(1, 32, 3, padding=1),
                    torch.nn.BatchNorm2d(32),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool2d((2, 2)),
                    torch.nn.Conv2d(32, 64, 3, padding=1),
                    torch.nn.BatchNorm2d(64),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool2d((2, 2)),
                    torch.nn.Conv2d(64, config.cnn_channels, 3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool2d((2, 1)),
                )
                self.sequence = torch.nn.LSTM(
                    input_size=config.cnn_channels,
                    hidden_size=config.hidden_size,
                    num_layers=config.recurrent_layers,
                    bidirectional=True,
                    dropout=config.dropout if config.recurrent_layers > 1 else 0,
                )
                self.head = torch.nn.Linear(config.hidden_size * 2, vocabulary_size)

            def forward(self, inputs: Any) -> Any:
                features = self.features(inputs)
                features = features.mean(dim=2).permute(2, 0, 1)
                sequence, _ = self.sequence(features)
                return self.head(sequence)

        return Network()


class CRNNCTCRecognizer:
    """Trainable reference recognizer with validation-CER selection."""

    preprocessing_contract: ClassVar[dict[str, Any]] = {
        "color": "grayscale",
        "foreground": "positive",
        "height": 64,
        "width": "variable up to configured maximum",
    }
    plugin_metadata: ClassVar[PluginMetadata] = PluginMetadata(
        implementation_version="0.1.0",
        supported_scripts=[ScriptLabel.BENGALI, ScriptLabel.DEVANAGARI],
        preprocessing_contract=preprocessing_contract,
        dependency_requirements=["torch>=2.2"],
        code_license="Apache-2.0",
        checkpoint_license="user-supplied checkpoints retain their original license",
    )

    def __init__(
        self,
        recognizer_id: str,
        supported_scripts: tuple[ScriptLabel, ...],
        tokenizer: CTCTokenizer,
        *,
        config: CRNNConfig | None = None,
        device: str = "cpu",
        precision: str = "float32",
        progress_callback: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        torch = _torch()
        self.recognizer_id = recognizer_id
        self.supported_scripts = supported_scripts
        self.tokenizer = tokenizer
        self.config = config or CRNNConfig(tokenizer_mode=tokenizer.mode)
        if tokenizer.mode != self.config.tokenizer_mode:
            raise ValueError("Tokenizer mode and CRNN configuration do not match")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        self.device = torch.device(device)
        self.precision = precision
        self.progress_callback = progress_callback
        self.model = CRNNNetwork.build(len(tokenizer.vocabulary), self.config).to(self.device)
        self.training_metadata: dict[str, Any] = {}

    def fit(
        self,
        records: Iterable[tuple[np.ndarray, str]],
        validation: Iterable[tuple[np.ndarray, str]],
    ) -> dict[str, Any]:
        torch = _torch()
        training = list(records)
        validation_records = list(validation)
        if not training or not validation_records:
            raise ValueError("CRNN training requires nonempty train and validation records")
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.learning_rate)
        loss_function = torch.nn.CTCLoss(
            blank=self.tokenizer.blank_id,
            zero_infinity=True,
        )
        best_cer = math.inf
        best_state: dict[str, Any] | None = None
        epochs_without_improvement = 0
        history: list[dict[str, float]] = []
        for epoch in range(self.config.epochs):
            self.model.train()
            epoch_loss = 0.0
            batches = _batches(training, self.config.batch_size, self.config.seed + epoch)
            for batch_index, batch in enumerate(batches, start=1):
                inputs, widths, targets, target_lengths = self._collate(batch)
                input_lengths = torch.tensor(
                    [_output_length(width) for width in widths],
                    dtype=torch.long,
                )
                if any(
                    target_length > input_length
                    for target_length, input_length in zip(
                        target_lengths.tolist(),
                        input_lengths.tolist(),
                        strict=True,
                    )
                ):
                    raise ValueError(
                        "CTC output length is shorter than a target; increase input width or reduce token length"
                    )
                optimizer.zero_grad(set_to_none=True)
                use_amp = (
                    self.config.amp and self.device.type == "cuda" and self.precision == "float16"
                )
                with torch.autocast(
                    device_type=self.device.type,
                    enabled=use_amp,
                    dtype=torch.float16 if use_amp else torch.float32,
                ):
                    logits = self.model(inputs.to(self.device))
                    log_probabilities = torch.nn.functional.log_softmax(logits, dim=2)
                    loss = loss_function(
                        log_probabilities,
                        targets.to(self.device),
                        input_lengths,
                        target_lengths,
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip,
                )
                optimizer.step()
                epoch_loss += float(loss.detach().cpu())
                if self.progress_callback is not None:
                    self.progress_callback(
                        "batch",
                        {
                            "epoch": epoch + 1,
                            "epochs": self.config.epochs,
                            "completed": batch_index,
                            "total": len(batches),
                        },
                    )
            validation_cer = self._validation_cer(validation_records)
            history.append(
                {
                    "epoch": float(epoch + 1),
                    "training_loss": epoch_loss / max(len(batches), 1),
                    "validation_grapheme_cer": validation_cer,
                }
            )
            if validation_cer < best_cer - 1e-12:
                best_cer = validation_cer
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in self.model.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if self.progress_callback is not None:
                self.progress_callback(
                    "epoch",
                    {
                        "epoch": epoch + 1,
                        "epochs": self.config.epochs,
                        "training_loss": epoch_loss / max(len(batches), 1),
                        "validation_grapheme_cer": validation_cer,
                        "best_validation_grapheme_cer": best_cer,
                        "learning_rate": self.config.learning_rate,
                    },
                )
            if epochs_without_improvement >= self.config.patience:
                if self.progress_callback is not None:
                    self.progress_callback(
                        "early_stop",
                        {
                            "epoch": epoch + 1,
                            "patience": self.config.patience,
                        },
                    )
                break
        if best_state is None:
            raise RuntimeError("CRNN training did not produce a checkpoint")
        self.model.load_state_dict(best_state)
        self.training_metadata = {
            "best_validation_grapheme_cer": best_cer,
            "epochs_completed": len(history),
            "history": history,
            "selection_split": "validation",
            "test_accessed": False,
        }
        return dict(self.training_metadata)

    def _collate(
        self,
        records: list[tuple[np.ndarray, str]],
    ) -> tuple[Any, list[int], Any, Any]:
        torch = _torch()
        prepared = [
            _prepare_sequence_image(
                image,
                self.config.image_height,
                self.config.max_width,
            )
            for image, _ in records
        ]
        widths = [image.shape[1] for image in prepared]
        maximum = max(widths)
        batch = np.zeros(
            (len(prepared), 1, self.config.image_height, maximum),
            dtype=np.float32,
        )
        for index, image in enumerate(prepared):
            batch[index, 0, :, : image.shape[1]] = image
        encoded = [self.tokenizer.encode(text) for _, text in records]
        targets = torch.tensor(
            [identifier for sequence in encoded for identifier in sequence],
            dtype=torch.long,
        )
        target_lengths = torch.tensor([len(sequence) for sequence in encoded], dtype=torch.long)
        return torch.from_numpy(batch), widths, targets, target_lengths

    def _validation_cer(self, validation: list[tuple[np.ndarray, str]]) -> float:
        predictions = self.predict_batch(
            [image for image, _ in validation],
            [f"validation-{index}" for index in range(len(validation))],
        )
        distances = 0
        lengths = 0
        for prediction, (_, reference) in zip(predictions, validation, strict=True):
            metrics = sequence_metrics(
                normalize_nfc(reference),
                prediction.hypothesis_nfc,
                mode="grapheme",
            )
            distances += int(metrics["distance"])
            lengths += int(metrics["reference_length"])
        return distances / max(lengths, 1)

    def predict_batch(
        self,
        images: Sequence[np.ndarray],
        sample_ids: Sequence[str],
    ) -> list[RecognitionPrediction]:
        if len(images) != len(sample_ids):
            raise ValueError("images and sample_ids must have equal length")
        if not images:
            return []
        results: list[RecognitionPrediction] = []
        total_batches = (len(images) + self.config.batch_size - 1) // self.config.batch_size
        for batch_index, start in enumerate(
            range(0, len(images), self.config.batch_size),
            start=1,
        ):
            stop = min(start + self.config.batch_size, len(images))
            results.extend(
                self._predict_chunk(
                    images[start:stop],
                    sample_ids[start:stop],
                )
            )
            if self.progress_callback is not None:
                self.progress_callback(
                    "predict_batch",
                    {
                        "completed": batch_index,
                        "total": total_batches,
                    },
                )
        return results

    def _predict_chunk(
        self,
        images: Sequence[np.ndarray],
        sample_ids: Sequence[str],
    ) -> list[RecognitionPrediction]:
        torch = _torch()
        records = [(image, "") for image in images]
        inputs, widths, _, _ = self._collate(records)
        self.model.eval()
        start = time.perf_counter()
        with torch.inference_mode():
            use_amp = (
                self.device.type == "cuda"
                and self.precision == "float16"
            )
            with torch.autocast(
                device_type=self.device.type,
                enabled=use_amp,
                dtype=torch.float16 if use_amp else torch.float32,
            ):
                logits = self.model(inputs.to(self.device))
            log_probabilities = torch.nn.functional.log_softmax(logits, dim=2)
        elapsed = (time.perf_counter() - start) * 1000.0 / len(images)
        results: list[RecognitionPrediction] = []
        for batch_index, (sample_id, width) in enumerate(zip(sample_ids, widths, strict=True)):
            length = min(_output_length(width), logits.shape[0])
            sequence = _stable_log_probabilities(
                log_probabilities[:length, batch_index].cpu().numpy()
            )
            greedy_identifiers = sequence.argmax(axis=1).tolist()
            if self.config.beam_search:
                identifiers = prefix_beam_search(
                    sequence,
                    blank_id=self.tokenizer.blank_id,
                    beam_width=self.config.beam_width,
                )
            else:
                identifiers = greedy_identifiers
            raw = self.tokenizer.decode(identifiers, collapse_ctc=True)
            best_scores = sequence.max(axis=1)
            score = float(best_scores.mean()) if len(best_scores) else -math.inf
            probabilities = np.exp(np.clip(sequence, -80.0, 0.0))
            entropy = float(
                np.mean(
                    -np.sum(
                        probabilities * np.log(np.clip(probabilities, 1e-12, 1.0)),
                        axis=1,
                    )
                )
            )
            blank_ratio = float(np.mean(np.asarray(greedy_identifiers) == self.tokenizer.blank_id))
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
                    calibrated_confidence=None,
                    token_scores=[float(np.exp(value)) for value in best_scores],
                    entropy=entropy,
                    blank_ratio=blank_ratio,
                    recognizer_agreement=1.0,
                    latency_ms=elapsed,
                )
            )
        return results

    def save_checkpoint(self, path: Path) -> None:
        torch = _torch()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        atomic_write_json(
            path.with_suffix(path.suffix + ".json"),
            {
                "recognizer_id": self.recognizer_id,
                "supported_scripts": [script.value for script in self.supported_scripts],
                "tokenizer": self.tokenizer.to_metadata(),
                "preprocessing_contract": self.preprocessing_contract,
                "config": asdict(self.config),
                "device": str(self.device),
                "precision": self.precision,
                "training": self.training_metadata,
                "parameter_count": sum(parameter.numel() for parameter in self.model.parameters()),
            },
        )

    def load_checkpoint(self, path: Path) -> None:
        torch = _torch()
        metadata = json.loads(path.with_suffix(path.suffix + ".json").read_text(encoding="utf-8"))
        expected_scripts = [script.value for script in self.supported_scripts]
        if metadata["recognizer_id"] != self.recognizer_id:
            raise CheckpointCompatibilityError("Recognizer ID mismatch")
        if metadata["supported_scripts"] != expected_scripts:
            raise CheckpointCompatibilityError("Supported-script metadata mismatch")
        if metadata["tokenizer"] != self.tokenizer.to_metadata():
            raise CheckpointCompatibilityError("Tokenizer vocabulary or normalization mismatch")
        if metadata["preprocessing_contract"] != self.preprocessing_contract:
            raise CheckpointCompatibilityError("Preprocessing contract mismatch")
        self.model.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
        self.training_metadata = dict(metadata.get("training", {}))

    def tokenizer_metadata(self) -> dict[str, Any]:
        return self.tokenizer.to_metadata()

    def device_metadata(self) -> dict[str, Any]:
        return {
            "device": str(self.device),
            "precision": self.precision,
            "parameter_count": sum(parameter.numel() for parameter in self.model.parameters()),
        }


def _batches(
    records: list[tuple[np.ndarray, str]],
    batch_size: int,
    seed: int,
) -> list[list[tuple[np.ndarray, str]]]:
    order = np.random.default_rng(seed).permutation(len(records))
    return [
        [records[int(index)] for index in order[start : start + batch_size]]
        for start in range(0, len(records), batch_size)
    ]


def prefix_beam_search(
    log_probabilities: np.ndarray,
    *,
    blank_id: int,
    beam_width: int,
) -> list[int]:
    """Small deterministic CTC prefix beam decoder; disabled by default."""
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}
    for timestep in log_probabilities:
        next_beams: dict[tuple[int, ...], tuple[float, float]] = {}
        top_ids = np.argsort(timestep)[-beam_width:][::-1]
        for prefix, (blank_score, nonblank_score) in beams.items():
            total = np.logaddexp(blank_score, nonblank_score)
            for identifier in top_ids:
                probability = float(timestep[identifier])
                if int(identifier) == blank_id:
                    current_blank, current_nonblank = next_beams.get(
                        prefix,
                        (-math.inf, -math.inf),
                    )
                    next_beams[prefix] = (
                        float(np.logaddexp(current_blank, total + probability)),
                        current_nonblank,
                    )
                    continue
                identifier_int = int(identifier)
                new_prefix = (*prefix, identifier_int)
                source = blank_score if prefix and prefix[-1] == identifier_int else total
                current_blank, current_nonblank = next_beams.get(
                    new_prefix,
                    (-math.inf, -math.inf),
                )
                next_beams[new_prefix] = (
                    current_blank,
                    float(np.logaddexp(current_nonblank, source + probability)),
                )
                if prefix and prefix[-1] == identifier_int:
                    old_blank, old_nonblank = next_beams.get(
                        prefix,
                        (-math.inf, -math.inf),
                    )
                    next_beams[prefix] = (
                        old_blank,
                        float(np.logaddexp(old_nonblank, nonblank_score + probability)),
                    )
        beams = dict(
            sorted(
                next_beams.items(),
                key=lambda item: (
                    -float(np.logaddexp(item[1][0], item[1][1])),
                    item[0],
                ),
            )[:beam_width]
        )
    return list(
        max(
            beams,
            key=lambda prefix: (
                float(np.logaddexp(beams[prefix][0], beams[prefix][1])),
                tuple(-identifier for identifier in prefix),
            ),
        )
    )
