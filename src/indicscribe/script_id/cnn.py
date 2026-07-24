# SPDX-License-Identifier: Apache-2.0
"""Optional compact PyTorch script classifier."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np

from indicscribe.exceptions import OptionalDependencyError
from indicscribe.schemas import PluginMetadata, ScriptLabel, ScriptPrediction
from indicscribe.utils import atomic_write_json


def _torch() -> Any:
    try:
        import torch
    except ImportError as error:
        raise OptionalDependencyError(
            "The compact script CNN requires: pip install 'indicscribe[ml]'"
        ) from error
    return torch


def _prepare_image(image: np.ndarray, height: int = 64, width: int = 256) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    scale = min(height / max(gray.shape[0], 1), width / max(gray.shape[1], 1))
    resized = cv2.resize(
        gray,
        (max(1, int(gray.shape[1] * scale)), max(1, int(gray.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.full((height, width), 255, dtype=np.uint8)
    top = (height - resized.shape[0]) // 2
    left = (width - resized.shape[1]) // 2
    canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
    return (255 - canvas).astype(np.float32) / 255.0


class CompactScriptCNN:
    """Factory wrapper so importing the module does not require PyTorch."""

    @staticmethod
    def build(class_count: int) -> Any:
        torch = _torch()

        class Network(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.features = torch.nn.Sequential(
                    torch.nn.Conv2d(1, 16, 3, padding=1),
                    torch.nn.BatchNorm2d(16),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool2d(2),
                    torch.nn.Conv2d(16, 32, 3, padding=1),
                    torch.nn.BatchNorm2d(32),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool2d(2),
                    torch.nn.Conv2d(32, 64, 3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.AdaptiveAvgPool2d((1, 1)),
                )
                self.classifier = torch.nn.Linear(64, class_count)

            def forward(self, inputs: Any) -> Any:
                return self.classifier(self.features(inputs).flatten(1))

        return Network()


class TorchScriptClassifier:
    """Trainable reference classifier with deterministic metadata."""

    classifier_id = "compact_script_cnn_v1"
    classes = tuple(ScriptLabel)
    plugin_metadata: ClassVar[PluginMetadata] = PluginMetadata(
        implementation_version="0.1.0",
        supported_scripts=list(ScriptLabel),
        preprocessing_contract={"color": "grayscale", "canvas": [64, 256]},
        dependency_requirements=["torch>=2.2"],
        code_license="Apache-2.0",
        checkpoint_license="user-supplied checkpoints retain their original license",
    )

    def __init__(
        self,
        *,
        device: str = "cpu",
        epochs: int = 3,
        batch_size: int = 8,
        learning_rate: float = 1e-3,
        seed: int = 1729,
        progress_callback: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        torch = _torch()
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        self.device = torch.device(device)
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.seed = seed
        self.progress_callback = progress_callback
        self.model = CompactScriptCNN.build(len(self.classes)).to(self.device)
        self.temperature = 1.0

    def fit(
        self,
        images: Sequence[np.ndarray],
        labels: Sequence[ScriptLabel],
    ) -> None:
        torch = _torch()
        if len(images) != len(labels) or not images:
            raise ValueError("Training requires paired nonempty images and labels")
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        data = torch.from_numpy(
            np.stack([_prepare_image(image) for image in images])[:, None, :, :]
        )
        targets = torch.tensor([self.classes.index(label) for label in labels], dtype=torch.long)
        dataset = torch.utils.data.TensorDataset(data, targets)
        generator = torch.Generator().manual_seed(self.seed)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=0,
        )
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate)
        criterion = torch.nn.CrossEntropyLoss()
        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch_index, (batch, target) in enumerate(loader, start=1):
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(batch.to(self.device))
                loss = criterion(logits, target.to(self.device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()
                epoch_loss += float(loss.detach().cpu())
                if self.progress_callback is not None:
                    self.progress_callback(
                        "batch",
                        {
                            "epoch": epoch + 1,
                            "epochs": self.epochs,
                            "completed": batch_index,
                            "total": len(loader),
                        },
                    )
            if self.progress_callback is not None:
                self.progress_callback(
                    "epoch",
                    {
                        "epoch": epoch + 1,
                        "epochs": self.epochs,
                        "training_loss": epoch_loss / max(len(loader), 1),
                        "learning_rate": self.learning_rate,
                    },
                )
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def predict_batch(
        self,
        images: Sequence[np.ndarray],
        sample_ids: Sequence[str],
    ) -> list[ScriptPrediction]:
        torch = _torch()
        if len(images) != len(sample_ids):
            raise ValueError("images and sample_ids must have equal length")
        if not images:
            return []
        self.model.eval()
        output: list[ScriptPrediction] = []
        total_batches = (len(images) + self.batch_size - 1) // self.batch_size
        with torch.inference_mode():
            for batch_index, start in enumerate(
                range(0, len(images), self.batch_size),
                start=1,
            ):
                stop = min(start + self.batch_size, len(images))
                batch = torch.from_numpy(
                    np.stack([_prepare_image(image) for image in images[start:stop]])[
                        :, None, :, :
                    ]
                ).to(self.device)
                probabilities = (
                    torch.softmax(self.model(batch) / self.temperature, dim=1).cpu().numpy()
                )
                for sample_id, row in zip(
                    sample_ids[start:stop],
                    probabilities,
                    strict=True,
                ):
                    values = {
                        label: float(value)
                        for label, value in zip(self.classes, row, strict=True)
                    }
                    output.append(
                        ScriptPrediction(
                            sample_id=sample_id,
                            probabilities=values,
                            predicted_script=max(values, key=values.get),  # type: ignore[arg-type]
                            calibrated=self.temperature != 1.0,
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
        return output

    def fit_temperature(
        self,
        images: Sequence[np.ndarray],
        labels: Sequence[ScriptLabel],
    ) -> float:
        torch = _torch()
        if not images:
            raise ValueError("Temperature calibration requires samples")
        self.model.eval()
        rows: list[Any] = []
        with torch.inference_mode():
            for start in range(0, len(images), self.batch_size):
                batch = torch.from_numpy(
                    np.stack(
                        [_prepare_image(image) for image in images[start : start + self.batch_size]]
                    )[:, None, :, :]
                ).to(self.device)
                rows.append(self.model(batch).detach().cpu())
        logits = torch.cat(rows)
        targets = torch.tensor(
            [self.classes.index(label) for label in labels],
            dtype=torch.long,
        )
        candidates = torch.linspace(0.5, 3.0, 101)
        losses = torch.stack(
            [
                torch.nn.functional.cross_entropy(logits / candidate, targets)
                for candidate in candidates
            ]
        )
        self.temperature = float(candidates[int(losses.argmin())].item())
        return self.temperature

    def save_checkpoint(self, path: Path) -> None:
        torch = _torch()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        atomic_write_json(
            path.with_suffix(path.suffix + ".json"),
            {
                "classifier_id": self.classifier_id,
                "classes": [label.value for label in self.classes],
                "temperature": self.temperature,
                "seed": self.seed,
                "device": str(self.device),
            },
        )

    def load_checkpoint(self, path: Path) -> None:
        torch = _torch()
        metadata = json.loads(path.with_suffix(path.suffix + ".json").read_text(encoding="utf-8"))
        if metadata["classifier_id"] != self.classifier_id:
            raise ValueError("Incompatible script classifier checkpoint")
        if metadata["classes"] != [label.value for label in self.classes]:
            raise ValueError("Script class order is incompatible")
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.temperature = float(metadata["temperature"])
