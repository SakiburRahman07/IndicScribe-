from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from indicscribe.config import DataConfig
from indicscribe.data.adapters import BanglaWritingAdapter
from scripts._prepare_common import prepare


def _prepare(source: Path, output: Path) -> None:
    prepare(
        source=source,
        output=output,
        accept_license=True,
        dataset_id="banglawriting",
        dataset_version="test",
        license_name="test",
        license_url="https://example.test",
        citation="test",
        sample_type="page",
        script="Bengali",
        annotation_format="banglawriting_labelme",
    )


def test_banglawriting_labelme_creates_page_and_word_rows(tmp_path: Path) -> None:
    source = tmp_path / "converted"
    source.mkdir()
    image = source / "writer007_25_male.jpg"
    assert cv2.imwrite(str(image), np.zeros((40, 80, 3), dtype=np.uint8))
    image.with_suffix(".json").write_text(
        json.dumps(
            {
                "version": "4.5.6",
                "imagePath": image.name,
                "imageWidth": 80,
                "imageHeight": 40,
                "shapes": [
                    {
                        "label": "বাংলা",
                        "points": [[2, 3], [30, 20]],
                        "shape_type": "rectangle",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    output = tmp_path / "prepared"
    _prepare(source, output)
    manifest = pd.read_csv(output / "manifest.csv", keep_default_na=False)

    assert manifest["sample_type"].tolist() == ["page", "word"]
    assert manifest["writer_id"].tolist() == ["writer007", "writer007"]
    assert manifest.loc[1, "transcription_raw"] == "বাংলা"
    assert float(manifest.loc[1, "bbox_xmin"]) == 2
    assert float(manifest.loc[1, "bbox_ymax"]) == 20
    assert manifest["split"].tolist() == ["unassigned", "unassigned"]
    _, samples, _ = BanglaWritingAdapter(
        DataConfig(
            input_path=output / "manifest.csv",
            data_roots=[source],
            dataset_id="banglawriting",
            accepted_license=True,
        )
    ).ingest()
    assert [sample.sample_type.value for sample in samples] == ["page", "word"]
    assert samples[1].transcription_nfc == "বাংলা"


def test_banglawriting_requires_annotation_for_every_image(tmp_path: Path) -> None:
    source = tmp_path / "converted"
    source.mkdir()
    assert cv2.imwrite(str(source / "page.jpg"), np.zeros((5, 5), dtype=np.uint8))

    with pytest.raises(SystemExit, match="without matching LabelMe JSON"):
        _prepare(source, tmp_path / "prepared")
