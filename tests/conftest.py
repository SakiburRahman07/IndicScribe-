from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from indicscribe.schemas import CanonicalSample, SampleType, ScriptLabel


@pytest.fixture
def sample_image(tmp_path: Path) -> Path:
    image = np.full((80, 240), 255, dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (75, 55), 0, 3)
    cv2.line(image, (95, 40), (210, 40), 0, 4)
    path = tmp_path / "sample.png"
    assert cv2.imwrite(str(path), image)
    return path


@pytest.fixture
def page_and_word(sample_image: Path) -> list[CanonicalSample]:
    page = CanonicalSample(
        sample_id="page-1",
        path=sample_image,
        dataset_id="fixture",
        sample_type=SampleType.PAGE,
        script=ScriptLabel.BENGALI,
        writer_id="writer-1",
        width=240,
        height=80,
        license="test-only",
    )
    word = CanonicalSample(
        sample_id="word-1",
        path=sample_image,
        dataset_id="fixture",
        sample_type=SampleType.WORD,
        script=ScriptLabel.BENGALI,
        parent_id=page.sample_id,
        page_id=page.sample_id,
        writer_id="writer-1",
        line_id="line-1",
        reading_order=0,
        transcription_raw="বাংলা",
        bbox_xmin=20,
        bbox_ymin=20,
        bbox_xmax=75,
        bbox_ymax=55,
        width=240,
        height=80,
        license="test-only",
    )
    return [page, word]
