# SPDX-License-Identifier: Apache-2.0
"""Transparent connected-component and projection layout baselines."""

from __future__ import annotations

from typing import ClassVar

import cv2
import numpy as np

from indicscribe.config import LayoutConfig
from indicscribe.schemas import BBox, PluginMetadata, RegionPrediction, SampleType, ScriptLabel


def _binary_foreground(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def _runs(values: np.ndarray) -> list[tuple[int, int]]:
    active = values.astype(bool)
    padded = np.pad(active.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    return [(int(start), int(end)) for start, end in zip(starts, ends, strict=True)]


class OpenCVLayoutAnalyzer:
    """Detect text lines with morphology and horizontal projections."""

    analyzer_id = "opencv_projection_lines_v1"
    plugin_metadata: ClassVar[PluginMetadata] = PluginMetadata(
        implementation_version="0.1.0",
        supported_scripts=list(ScriptLabel),
        preprocessing_contract={"color": "grayscale_or_rgb"},
        dependency_requirements=["opencv-python-headless"],
        code_license="Apache-2.0",
    )

    def __init__(self, config: LayoutConfig | None = None) -> None:
        self.config = config or LayoutConfig()
        self.last_failure_reason: str | None = None

    def analyze(self, image: np.ndarray, sample_id: str) -> list[RegionPrediction]:
        binary = _binary_foreground(image)
        foreground = int(np.count_nonzero(binary))
        if foreground < self.config.min_component_area:
            self.last_failure_reason = "no_foreground"
            return []
        width = binary.shape[1]
        kernel_width = max(3, round(width * self.config.line_kernel_ratio))
        closed = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 3)),
        )
        row_counts = np.count_nonzero(closed, axis=1)
        threshold = max(1, int(0.002 * width))
        candidates: list[RegionPrediction] = []
        for order, (top, bottom) in enumerate(_runs(row_counts > threshold)):
            sub = closed[top:bottom]
            columns = np.where(np.count_nonzero(sub, axis=0) > 0)[0]
            if len(columns) == 0:
                continue
            left, right = int(columns.min()), int(columns.max()) + 1
            area = max(1, (right - left) * (bottom - top))
            density = float(np.count_nonzero(binary[top:bottom, left:right]) / area)
            confidence = float(np.clip(0.4 + 2.0 * density, 0.0, 1.0))
            candidates.append(
                RegionPrediction(
                    sample_id=f"{sample_id}:line:{order}",
                    parent_id=sample_id,
                    sample_type=SampleType.LINE,
                    bbox=BBox(xmin=left, ymin=top, xmax=right, ymax=bottom),
                    reading_order=order,
                    confidence=confidence,
                )
            )
        self.last_failure_reason = None if candidates else "fragmented_or_no_lines"
        return candidates


class OpenCVWordSegmenter:
    """Segment words within a line by horizontally closing components."""

    analyzer_id = "opencv_connected_words_v1"
    plugin_metadata: ClassVar[PluginMetadata] = OpenCVLayoutAnalyzer.plugin_metadata

    def __init__(self, config: LayoutConfig | None = None) -> None:
        self.config = config or LayoutConfig()
        self.last_failure_reason: str | None = None

    def analyze(self, image: np.ndarray, sample_id: str) -> list[RegionPrediction]:
        binary = _binary_foreground(image)
        if np.count_nonzero(binary) < self.config.min_component_area:
            self.last_failure_reason = "no_foreground"
            return []
        kernel_width = max(2, round(binary.shape[1] * self.config.word_kernel_ratio))
        merged = cv2.dilate(
            binary,
            cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 2)),
        )
        contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            if width * height >= self.config.min_component_area:
                boxes.append((x, y, width, height))
        boxes.sort(key=lambda item: (item[1] // max(binary.shape[0] // 4, 1), item[0]))
        predictions = [
            RegionPrediction(
                sample_id=f"{sample_id}:word:{order}",
                parent_id=sample_id,
                sample_type=SampleType.WORD,
                bbox=BBox(xmin=x, ymin=y, xmax=x + width, ymax=y + height),
                reading_order=order,
                confidence=float(
                    np.clip(
                        np.count_nonzero(binary[y : y + height, x : x + width])
                        / max(width * height, 1)
                        * 3,
                        0.0,
                        1.0,
                    )
                ),
            )
            for order, (x, y, width, height) in enumerate(boxes)
        ]
        self.last_failure_reason = None if predictions else "fragmented_or_no_words"
        return predictions


def crop_region(image: np.ndarray, bbox: BBox, padding: int = 0) -> np.ndarray:
    """Crop a validated region without mutating the source."""
    height, width = image.shape[:2]
    left = max(0, int(np.floor(bbox.xmin)) - padding)
    top = max(0, int(np.floor(bbox.ymin)) - padding)
    right = min(width, int(np.ceil(bbox.xmax)) + padding)
    bottom = min(height, int(np.ceil(bbox.ymax)) + padding)
    if right <= left or bottom <= top:
        raise ValueError("Mapped crop is empty")
    return np.asarray(image[top:bottom, left:right].copy())
