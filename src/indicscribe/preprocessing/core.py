# SPDX-License-Identifier: Apache-2.0
"""OpenCV preprocessing and homogeneous transform tracking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from indicscribe.config import PreprocessingConfig
from indicscribe.exceptions import OptionalDependencyError
from indicscribe.schemas import BBox, GeometryTransform, QualityMetrics


@dataclass(frozen=True)
class PreprocessedImage:
    """Processed pixels plus reversible geometry and quality features."""

    image: np.ndarray
    transform: GeometryTransform
    quality: QualityMetrics


def _load_raster(path: Path) -> tuple[np.ndarray, int]:
    if path.suffix.lower() == ".pdf":
        try:
            import pypdfium2 as pdfium
        except ImportError as error:
            raise OptionalDependencyError(
                "Single-page PDF input requires the pdf extra: pip install 'indicscribe[pdf]'"
            ) from error
        document = pdfium.PdfDocument(str(path))
        if len(document) != 1:
            raise ValueError("Only single-page PDF input is supported")
        bitmap = document[0].render(scale=2).to_pil()
        return np.asarray(bitmap.convert("RGB")), 1
    try:
        with Image.open(path) as image:
            orientation = int(image.getexif().get(274, 1))
            return np.asarray(image.convert("RGB")), orientation
    except (OSError, UnidentifiedImageError) as error:
        raise ValueError(f"Could not decode image {path}: {error}") from error


def _exif_orient(
    image: np.ndarray,
    orientation: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    height, width = image.shape[:2]
    identity = np.eye(3, dtype=np.float64)
    operations: dict[int, tuple[int | None, np.ndarray]] = {
        1: (None, identity),
        2: (1, np.array([[-1, 0, width - 1], [0, 1, 0], [0, 0, 1]], dtype=float)),
        3: (
            cv2.ROTATE_180,
            np.array([[-1, 0, width - 1], [0, -1, height - 1], [0, 0, 1]], dtype=float),
        ),
        4: (0, np.array([[1, 0, 0], [0, -1, height - 1], [0, 0, 1]], dtype=float)),
        6: (
            cv2.ROTATE_90_CLOCKWISE,
            np.array([[0, -1, height - 1], [1, 0, 0], [0, 0, 1]], dtype=float),
        ),
        8: (
            cv2.ROTATE_90_COUNTERCLOCKWISE,
            np.array([[0, 1, 0], [-1, 0, width - 1], [0, 0, 1]], dtype=float),
        ),
    }
    if orientation == 5:
        transformed = cv2.transpose(image)
        matrix = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    elif orientation == 7:
        transformed = cv2.flip(cv2.transpose(image), -1)
        matrix = np.array([[0, -1, height - 1], [-1, 0, width - 1], [0, 0, 1]], dtype=float)
    else:
        code, matrix = operations.get(orientation, operations[1])
        if orientation in {2, 4}:
            assert code is not None
            transformed = cv2.flip(image, code)
        elif code is None:
            transformed = image
        else:
            transformed = cv2.rotate(image, code)
    return transformed, matrix, {"name": "exif_orientation", "orientation": orientation}


def _foreground_mask(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def _estimate_skew(binary: np.ndarray) -> float:
    points = np.column_stack(np.where(binary > 0))
    if len(points) < 20:
        return 0.0
    xy = points[:, ::-1].astype(np.float32)
    angle = float(cv2.minAreaRect(xy)[-1])
    if angle < -45:
        angle += 90
    if angle > 45:
        angle -= 90
    return angle


def _quality(gray: np.ndarray, skew: float) -> QualityMetrics:
    height, width = gray.shape
    laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std() / 127.5)
    binary = _foreground_mask(gray)
    foreground_ratio = float(np.count_nonzero(binary) / binary.size)
    border = max(1, min(height, width) // 50)
    border_pixels = np.concatenate(
        [
            binary[:border, :].ravel(),
            binary[-border:, :].ravel(),
            binary[:, :border].ravel(),
            binary[:, -border:].ravel(),
        ]
    )
    clipping = float(np.count_nonzero(border_pixels) / max(len(border_pixels), 1))
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(3.0, min(height, width) / 20))
    illumination = float(background.std() / 127.5)
    resolution = float(min(height, width))
    blur_score = min(1.0, laplacian_variance / 500.0)
    composite = float(
        np.clip(
            0.30 * blur_score
            + 0.25 * min(contrast, 1.0)
            + 0.20 * min(foreground_ratio / 0.12, 1.0)
            + 0.15 * (1.0 - min(clipping, 1.0))
            + 0.10 * (1.0 - min(illumination, 1.0)),
            0.0,
            1.0,
        )
    )
    return QualityMetrics(
        blur=blur_score,
        contrast=contrast,
        skew_degrees=skew,
        clipping=clipping,
        foreground_ratio=foreground_ratio,
        resolution=resolution,
        illumination_variation=illumination,
        composite=composite,
    )


def _rotate(
    image: np.ndarray,
    degrees: float,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    affine = cv2.getRotationMatrix2D(center, degrees, 1.0)
    matrix = np.vstack([affine, [0.0, 0.0, 1.0]])
    result = cv2.warpAffine(
        image,
        affine,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    return result, matrix


def _largest_page_crop(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image, np.eye(3), {"name": "page_crop", "applied": False}
    contour = max(contours, key=cv2.contourArea)
    x, y, width, height = cv2.boundingRect(contour)
    image_area = image.shape[0] * image.shape[1]
    if width * height < 0.25 * image_area:
        return image, np.eye(3), {"name": "page_crop", "applied": False}
    cropped = image[y : y + height, x : x + width]
    matrix = np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]], dtype=float)
    return (
        cropped,
        matrix,
        {
            "name": "page_crop",
            "applied": True,
            "bbox": [x, y, x + width, y + height],
        },
    )


def _perspective_page(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Rectify the largest plausible four-corner page contour."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 140)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    image_area = image.shape[0] * image.shape[1]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(polygon) != 4 or cv2.contourArea(polygon) < 0.25 * image_area:
            continue
        points = polygon.reshape(4, 2).astype(np.float32)
        sums = points.sum(axis=1)
        differences = np.diff(points, axis=1).ravel()
        ordered = np.asarray(
            [
                points[int(np.argmin(sums))],
                points[int(np.argmin(differences))],
                points[int(np.argmax(sums))],
                points[int(np.argmax(differences))],
            ],
            dtype=np.float32,
        )
        top_left, top_right, bottom_right, bottom_left = ordered
        width = max(
            1,
            round(
                max(
                    np.linalg.norm(top_right - top_left),
                    np.linalg.norm(bottom_right - bottom_left),
                )
            ),
        )
        height = max(
            1,
            round(
                max(
                    np.linalg.norm(bottom_left - top_left),
                    np.linalg.norm(bottom_right - top_right),
                )
            ),
        )
        target = np.asarray(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(ordered, target)
        warped = cv2.warpPerspective(
            image,
            matrix,
            (width, height),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
        return (
            warped,
            matrix,
            {
                "name": "perspective_correction",
                "applied": True,
                "source_corners": ordered.tolist(),
                "output_size": [width, height],
            },
        )
    return image, np.eye(3), {"name": "perspective_correction", "applied": False}


class ImagePreprocessor:
    """Apply configured stages while retaining an invertible transform."""

    def __init__(self, config: PreprocessingConfig) -> None:
        self.config = config

    def process_path(self, path: Path) -> PreprocessedImage:
        image, orientation = _load_raster(path)
        return self.process_array(image, orientation=orientation)

    def process_array(self, image: np.ndarray, *, orientation: int = 1) -> PreprocessedImage:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        if image.ndim != 3 or image.shape[2] not in {3, 4}:
            raise ValueError("Input must be a grayscale, RGB, or RGBA image")
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        original_size = (int(image.shape[1]), int(image.shape[0]))
        operations: list[dict[str, Any]] = []
        forward = np.eye(3, dtype=np.float64)
        image, matrix, operation = _exif_orient(image, orientation)
        forward = matrix @ forward
        operations.append(operation)
        if self.config.detect_page_boundary:
            image, matrix, operation = _largest_page_crop(image)
            forward = matrix @ forward
            operations.append(operation)
        if self.config.perspective_correction:
            image, matrix, operation = _perspective_page(image)
            forward = matrix @ forward
            operations.append(operation)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        initial_skew = _estimate_skew(_foreground_mask(gray))
        original_quality = _quality(gray, initial_skew)
        if self.config.illumination_correction:
            background = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(5.0, min(gray.shape) / 20))
            divided = cv2.divide(gray, np.maximum(background, 1), scale=255)
            normalized = np.empty_like(gray)
            gray = cv2.normalize(
                divided,
                normalized,
                0,
                255,
                cv2.NORM_MINMAX,
            ).astype(np.uint8)
            operations.append({"name": "illumination_correction"})
        if self.config.contrast_normalization:
            gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
            operations.append({"name": "clahe"})
        if self.config.denoise:
            gray = cv2.medianBlur(gray, 3)
            operations.append({"name": "median_denoise", "kernel": 3})
        if self.config.deskew and abs(initial_skew) >= 0.15:
            gray, matrix = _rotate(gray, initial_skew)
            forward = matrix @ forward
            operations.append({"name": "deskew", "degrees": initial_skew})
        if self.config.binarization == "otsu":
            _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            operations.append({"name": "binarization", "method": "otsu"})
        elif self.config.binarization == "adaptive":
            gray = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                31,
                12,
            )
            operations.append({"name": "binarization", "method": "adaptive"})
        height, width = gray.shape
        scale = min(
            self.config.target_height / max(height, 1),
            self.config.max_width / max(width, 1),
        )
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        gray = cv2.resize(gray, (resized_width, resized_height), interpolation=interpolation)
        resize_matrix = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]], dtype=float)
        forward = resize_matrix @ forward
        operations.append({"name": "resize", "scale": scale})
        pad = self.config.padding
        gray = cv2.copyMakeBorder(
            gray,
            pad,
            pad,
            pad,
            pad,
            cv2.BORDER_CONSTANT,
            value=255,
        )
        pad_matrix = np.array([[1, 0, pad], [0, 1, pad], [0, 0, 1]], dtype=float)
        forward = pad_matrix @ forward
        operations.append({"name": "padding", "pixels": pad})
        inverse = np.linalg.inv(forward)
        transform = GeometryTransform(
            forward=forward.tolist(),
            inverse=inverse.tolist(),
            original_size=original_size,
            processed_size=(int(gray.shape[1]), int(gray.shape[0])),
            operations=operations,
        )
        return PreprocessedImage(gray, transform, original_quality)


def _transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack([points, np.ones(len(points), dtype=float)])
    transformed = (matrix @ homogeneous.T).T
    return np.asarray(transformed[:, :2] / transformed[:, 2:3], dtype=float)


def map_bbox(bbox: BBox, matrix: list[list[float]]) -> BBox:
    """Map all box corners and return their axis-aligned envelope."""
    points = np.array(
        [
            [bbox.xmin, bbox.ymin],
            [bbox.xmax, bbox.ymin],
            [bbox.xmax, bbox.ymax],
            [bbox.xmin, bbox.ymax],
        ],
        dtype=float,
    )
    mapped = _transform_points(points, np.asarray(matrix, dtype=float))
    return BBox(
        xmin=max(0.0, float(mapped[:, 0].min())),
        ymin=max(0.0, float(mapped[:, 1].min())),
        xmax=max(1e-9, float(mapped[:, 0].max())),
        ymax=max(1e-9, float(mapped[:, 1].max())),
    )


def perceptual_dhash(image: np.ndarray, hash_size: int = 8) -> int:
    """Compute a deterministic difference hash for leakage detection."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.astype(np.uint8)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    difference = resized[:, 1:] > resized[:, :-1]
    value = 0
    for bit in difference.ravel():
        value = (value << 1) | int(bit)
    return value
