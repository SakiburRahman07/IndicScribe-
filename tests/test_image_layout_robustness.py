from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import indicscribe.pipeline as pipeline_module
from indicscribe.config import IndicScribeConfig, LayoutConfig, PreprocessingConfig
from indicscribe.layout import OpenCVLayoutAnalyzer, OpenCVWordSegmenter, crop_region
from indicscribe.pipeline import IndicScribePipeline
from indicscribe.preprocessing import ImagePreprocessor, map_bbox, perceptual_dhash
from indicscribe.robustness import degrade
from indicscribe.schemas import BBox, CanonicalSample


@pytest.mark.parametrize("orientation", [1, 2, 3, 4, 5, 6, 7, 8, 99])
def test_preprocessing_transform_round_trip(sample_image: Path, orientation: int) -> None:
    image = cv2.imread(str(sample_image), cv2.IMREAD_GRAYSCALE)
    result = ImagePreprocessor(
        PreprocessingConfig(
            detect_page_boundary=False,
            illumination_correction=False,
            contrast_normalization=False,
            denoise=False,
            deskew=False,
            binarization="none",
            target_height=80,
            max_width=240,
            padding=0,
        )
    ).process_array(image, orientation=orientation)
    forward = np.asarray(result.transform.forward)
    inverse = np.asarray(result.transform.inverse)
    assert np.allclose(inverse @ forward, np.eye(3), atol=1e-7)
    assert 0 <= result.quality.composite <= 1


def test_preprocessing_modes_and_invalid_array(sample_image: Path) -> None:
    image = cv2.imread(str(sample_image), cv2.IMREAD_GRAYSCALE)
    adaptive = ImagePreprocessor(
        PreprocessingConfig(
            binarization="adaptive",
            detect_page_boundary=True,
            perspective_correction=True,
            target_height=64,
            max_width=256,
        )
    ).process_array(image)
    assert adaptive.image.ndim == 2
    assert adaptive.transform.processed_size == (
        adaptive.image.shape[1],
        adaptive.image.shape[0],
    )
    assert any(
        operation["name"] == "perspective_correction" for operation in adaptive.transform.operations
    )
    with pytest.raises(ValueError, match="Input"):
        ImagePreprocessor(PreprocessingConfig()).process_array(np.zeros((4, 4, 2)))


def test_pipeline_decodes_shared_page_once(
    tmp_path: Path,
    page_and_word: list[CanonicalSample],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = IndicScribeConfig()
    config.preprocessing.detect_page_boundary = False
    original = pipeline_module.cv2.imread
    calls = 0

    def counted(*args: object, **kwargs: object) -> np.ndarray | None:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(pipeline_module.cv2, "imread", counted)
    pipeline = IndicScribePipeline(config)
    pipeline._preprocess(page_and_word, tmp_path)
    assert calls == 1


def test_bbox_mapping_hash_and_crop(sample_image: Path) -> None:
    box = BBox(xmin=10, ymin=10, xmax=30, ymax=30)
    mapped = map_bbox(box, [[2, 0, 4], [0, 2, 6], [0, 0, 1]])
    assert mapped == BBox(xmin=24, ymin=26, xmax=64, ymax=66)
    image = cv2.imread(str(sample_image), cv2.IMREAD_GRAYSCALE)
    assert crop_region(image, box).shape == (20, 20)
    assert perceptual_dhash(image) == perceptual_dhash(image.copy())


def test_layout_baselines_emit_reading_order(sample_image: Path) -> None:
    image = cv2.imread(str(sample_image), cv2.IMREAD_GRAYSCALE)
    analyzer = OpenCVLayoutAnalyzer(LayoutConfig(min_component_area=2))
    lines = analyzer.analyze(image, "page")
    assert [item.reading_order for item in lines] == list(range(len(lines)))
    segmenter = OpenCVWordSegmenter(LayoutConfig(min_component_area=2))
    words = segmenter.analyze(image, "line")
    assert all(item.bbox.area > 0 for item in words)


@pytest.mark.parametrize(
    "name",
    [
        "gaussian_blur",
        "motion_blur",
        "noise",
        "low_resolution",
        "jpeg",
        "rotation",
        "perspective",
        "brightness",
        "low_contrast",
        "shadow",
        "fading",
        "clipping",
    ],
)
def test_degradations_are_deterministic_and_geometry_synced(sample_image: Path, name: str) -> None:
    image = cv2.imread(str(sample_image), cv2.IMREAD_GRAYSCALE)
    box = BBox(xmin=20, ymin=20, xmax=75, ymax=55)
    first = degrade(image, [box], name, 2, seed=23)
    second = degrade(image, [box], name, 2, seed=23)
    assert np.array_equal(first.image, second.image)
    assert first.parameters == second.parameters
    assert len(first.boxes) == 1


def test_degradation_zero_and_errors(sample_image: Path) -> None:
    image = cv2.imread(str(sample_image), cv2.IMREAD_GRAYSCALE)
    identity = degrade(image, [], "anything", 0, seed=1)
    assert np.array_equal(identity.image, image)
    with pytest.raises(ValueError, match="Severity"):
        degrade(image, [], "noise", 5, seed=1)
    with pytest.raises(ValueError, match="Unknown"):
        degrade(image, [], "unknown", 1, seed=1)
