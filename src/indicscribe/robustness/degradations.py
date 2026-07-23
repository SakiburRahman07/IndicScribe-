# SPDX-License-Identifier: Apache-2.0
"""Severity-controlled degradations with synchronized geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from indicscribe.preprocessing.core import map_bbox
from indicscribe.schemas import BBox


@dataclass(frozen=True)
class DegradationResult:
    image: np.ndarray
    boxes: list[BBox]
    parameters: dict[str, Any]
    transform: list[list[float]]


def degrade(
    image: np.ndarray,
    boxes: list[BBox],
    name: str,
    severity: int,
    *,
    seed: int,
) -> DegradationResult:
    """Apply one degradation reproducibly; severity zero is identity."""
    if severity not in range(5):
        raise ValueError("Severity must be an integer from 0 through 4")
    rng = np.random.default_rng(seed)
    result = image.copy()
    transform = np.eye(3, dtype=float)
    parameters: dict[str, Any] = {"name": name, "severity": severity, "seed": seed}
    if severity == 0:
        return DegradationResult(result, list(boxes), parameters, transform.tolist())
    if name == "gaussian_blur":
        kernel_size = 2 * severity + 1
        result = cv2.GaussianBlur(result, (kernel_size, kernel_size), sigmaX=severity)
        parameters["kernel"] = kernel_size
    elif name == "motion_blur":
        kernel_size = 2 * severity + 3
        motion_kernel = np.zeros((kernel_size, kernel_size), dtype=float)
        motion_kernel[kernel_size // 2, :] = 1 / kernel_size
        result = cv2.filter2D(result, -1, motion_kernel)
        parameters["kernel"] = kernel_size
    elif name in {"noise", "gaussian_noise"}:
        sigma = 6.0 * severity
        noise = rng.normal(0, sigma, result.shape)
        result = np.clip(result.astype(float) + noise, 0, 255).astype(np.uint8)
        parameters["sigma"] = sigma
    elif name == "low_resolution":
        scale = 1.0 / (1.0 + 0.35 * severity)
        small = cv2.resize(result, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        result = cv2.resize(small, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        parameters["scale"] = scale
    elif name == "jpeg":
        quality = 100 - 20 * severity
        success, encoded = cv2.imencode(".jpg", result, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not success:
            raise RuntimeError("JPEG degradation encoding failed")
        result = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
        parameters["quality"] = quality
    elif name == "rotation":
        degrees = float(severity * 1.5)
        height, width = result.shape[:2]
        affine = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), degrees, 1)
        result = cv2.warpAffine(
            result,
            affine,
            (width, height),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
        transform = np.vstack([affine, [0, 0, 1]])
        parameters["degrees"] = degrees
    elif name == "perspective":
        height, width = result.shape[:2]
        offset = severity * min(height, width) * 0.015
        source = np.asarray(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=np.float32,
        )
        target = np.asarray(
            [
                [offset, 0],
                [width - 1 - offset, offset],
                [width - 1, height - 1],
                [0, height - 1 - offset],
            ],
            dtype=np.float32,
        )
        transform = cv2.getPerspectiveTransform(source, target)
        result = cv2.warpPerspective(
            result,
            transform,
            (width, height),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
        parameters["offset"] = float(offset)
    elif name in {"brightness", "low_contrast"}:
        alpha = 1.0 - 0.14 * severity
        beta = 8.0 * severity if name == "brightness" else 128.0 * (1 - alpha)
        result = np.clip(result.astype(float) * alpha + beta, 0, 255).astype(np.uint8)
        parameters.update(alpha=alpha, beta=beta)
    elif name == "shadow":
        height, width = result.shape[:2]
        gradient = np.linspace(1.0, 1.0 - 0.12 * severity, width)[None, :]
        if result.ndim == 3:
            gradient = gradient[..., None]
        result = np.clip(result.astype(float) * gradient, 0, 255).astype(np.uint8)
    elif name == "fading":
        alpha = 1.0 - 0.16 * severity
        result = np.clip(255 - (255 - result.astype(float)) * alpha, 0, 255).astype(np.uint8)
        parameters["alpha"] = alpha
    elif name == "clipping":
        pixels = int(severity * min(result.shape[:2]) * 0.02)
        result = result[pixels:, pixels:]
        transform = np.array([[1, 0, -pixels], [0, 1, -pixels], [0, 0, 1]], dtype=float)
        parameters["pixels"] = pixels
    else:
        raise ValueError(f"Unknown degradation: {name}")
    mapped = [map_bbox(box, transform.tolist()) for box in boxes]
    return DegradationResult(result, mapped, parameters, transform.tolist())
