# SPDX-License-Identifier: Apache-2.0
"""Stable public plugin protocols and entry-point loading."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np

from indicscribe.schemas import (
    CanonicalSample,
    DatasetCapability,
    PluginMetadata,
    RawImportRecord,
    RecognitionPrediction,
    RegionPrediction,
    RoutingDecision,
    ScriptLabel,
    ScriptPrediction,
)


@runtime_checkable
class DatasetAdapter(Protocol):
    adapter_id: str

    @property
    def plugin_metadata(self) -> PluginMetadata: ...

    def ingest(
        self,
    ) -> tuple[list[RawImportRecord], list[CanonicalSample], DatasetCapability]: ...


@runtime_checkable
class LayoutAnalyzer(Protocol):
    analyzer_id: str

    @property
    def plugin_metadata(self) -> PluginMetadata: ...

    def analyze(self, image: np.ndarray, sample_id: str) -> list[RegionPrediction]: ...


@runtime_checkable
class LineSegmenter(LayoutAnalyzer, Protocol):
    pass


@runtime_checkable
class WordSegmenter(LayoutAnalyzer, Protocol):
    pass


@runtime_checkable
class ScriptClassifier(Protocol):
    classifier_id: str
    classes: tuple[ScriptLabel, ...]

    @property
    def plugin_metadata(self) -> PluginMetadata: ...

    def fit(
        self,
        images: Sequence[np.ndarray],
        labels: Sequence[ScriptLabel],
    ) -> None: ...

    def predict_batch(
        self, images: Sequence[np.ndarray], sample_ids: Sequence[str]
    ) -> list[ScriptPrediction]: ...

    def save_checkpoint(self, path: Path) -> None: ...

    def load_checkpoint(self, path: Path) -> None: ...


@runtime_checkable
class Recognizer(Protocol):
    recognizer_id: str
    supported_scripts: tuple[ScriptLabel, ...]

    @property
    def preprocessing_contract(self) -> dict[str, Any]: ...

    @property
    def plugin_metadata(self) -> PluginMetadata: ...

    def fit(
        self,
        records: Iterable[tuple[np.ndarray, str]],
        validation: Iterable[tuple[np.ndarray, str]],
    ) -> dict[str, Any]: ...

    def predict_batch(
        self, images: Sequence[np.ndarray], sample_ids: Sequence[str]
    ) -> list[RecognitionPrediction]: ...

    def save_checkpoint(self, path: Path) -> None: ...

    def load_checkpoint(self, path: Path) -> None: ...

    def tokenizer_metadata(self) -> dict[str, Any]: ...

    def device_metadata(self) -> dict[str, Any]: ...


@runtime_checkable
class Calibrator(Protocol):
    calibrator_id: str

    @property
    def plugin_metadata(self) -> PluginMetadata: ...

    def fit(self, features: np.ndarray, labels: np.ndarray) -> None: ...

    def predict_proba(self, features: np.ndarray) -> np.ndarray: ...

    def metadata(self) -> dict[str, Any]: ...


@runtime_checkable
class LanguageRescorer(Protocol):
    rescorer_id: str

    @property
    def plugin_metadata(self) -> PluginMetadata: ...

    def fit(self, texts: Sequence[str]) -> None: ...

    def rescore(self, hypotheses: Sequence[str]) -> tuple[str, float]: ...


@runtime_checkable
class Exporter(Protocol):
    exporter_id: str

    @property
    def plugin_metadata(self) -> PluginMetadata: ...

    def export(
        self,
        decisions: Sequence[RoutingDecision],
        samples: Sequence[CanonicalSample],
        output_dir: Path,
    ) -> list[Path]: ...


def load_entry_point(group: str, name: str) -> type[Any]:
    """Load one named plugin class from an IndicScribe entry-point group."""
    matches = entry_points(group=group, name=name)
    if not matches:
        raise LookupError(f"No plugin named {name!r} is registered in {group!r}")
    return cast(type[Any], matches[0].load())
