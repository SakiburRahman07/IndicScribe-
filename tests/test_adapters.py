from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from defusedxml.common import DefusedXmlException

import indicscribe.data.adapters as adapters_module
from indicscribe.config import DataConfig
from indicscribe.data.adapters import (
    BanglaLekhaIsolatedAdapter,
    BanglaWritingAdapter,
    GenericManifestAdapter,
    IIITHWDevAdapter,
)
from indicscribe.exceptions import ConfigurationError
from indicscribe.schemas import SampleType, ScriptLabel


def _row(image: Path, *, sample_type: str = "page") -> dict[str, object]:
    row: dict[str, object] = {
        "sample_id": "sample-1",
        "path": image.name,
        "dataset_id": "fixture",
        "sample_type": sample_type,
        "script": "unknown",
    }
    if sample_type != "page":
        row["page_id"] = "page-1"
    return row


@pytest.mark.parametrize("extension", [".csv", ".json", ".jsonl", ".parquet"])
def test_generic_tabular_formats(tmp_path: Path, sample_image: Path, extension: str) -> None:
    path = tmp_path / f"manifest{extension}"
    row = _row(sample_image)
    if extension == ".csv":
        pd.DataFrame([row]).to_csv(path, index=False)
    elif extension == ".json":
        path.write_text(json.dumps({"samples": [row]}), encoding="utf-8")
    elif extension == ".jsonl":
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    else:
        pd.DataFrame([row]).to_parquet(path, index=False)
    raw, samples, capability = GenericManifestAdapter(
        DataConfig(input_path=path, dataset_id="fixture", license="test")
    ).ingest()
    assert len(raw) == len(samples) == 1
    assert samples[0].path == sample_image
    assert capability.granularities == [SampleType.PAGE]


def test_folder_manifest(tmp_path: Path) -> None:
    assert cv2.imwrite(str(tmp_path / "a.png"), np.zeros((5, 5), dtype=np.uint8))
    _, samples, _ = GenericManifestAdapter(
        DataConfig(input_path=tmp_path, dataset_id="folder", license="test")
    ).ingest()
    assert samples[0].sample_type is SampleType.PAGE


def test_alto_xml_import(tmp_path: Path) -> None:
    image = tmp_path / "page.png"
    assert cv2.imwrite(str(image), np.zeros((40, 80), dtype=np.uint8))
    xml = tmp_path / "alto.xml"
    xml.write_text(
        """<?xml version="1.0"?>
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
 <Description><sourceImageInformation><fileName>page.png</fileName></sourceImageInformation></Description>
 <Layout><Page ID="p1" WIDTH="80" HEIGHT="40"><PrintSpace>
  <TextLine ID="l1"><String ID="w1" CONTENT="भारत" HPOS="2" VPOS="3" WIDTH="20" HEIGHT="10"/></TextLine>
 </PrintSpace></Page></Layout>
</alto>""",
        encoding="utf-8",
    )
    _, samples, _ = GenericManifestAdapter(
        DataConfig(input_path=xml, dataset_id="alto", license="test")
    ).ingest()
    assert [sample.sample_type for sample in samples] == [SampleType.PAGE, SampleType.WORD]
    assert samples[1].bbox is not None and samples[1].transcription_raw == "भारत"


def test_page_xml_import(tmp_path: Path) -> None:
    image = tmp_path / "page.png"
    assert cv2.imwrite(str(image), np.zeros((40, 80), dtype=np.uint8))
    xml = tmp_path / "page.xml"
    xml.write_text(
        """<?xml version="1.0"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">
 <Page imageFilename="page.png" imageWidth="80" imageHeight="40" id="p1">
  <TextRegion id="r1"><Coords points="0,0 79,0 79,39 0,39"/>
   <TextLine id="l1"><Coords points="2,3 30,3 30,13 2,13"/>
    <TextEquiv><Unicode>বাংলা</Unicode></TextEquiv>
   </TextLine>
  </TextRegion>
 </Page>
</PcGts>""",
        encoding="utf-8",
    )
    _, samples, _ = GenericManifestAdapter(
        DataConfig(input_path=xml, dataset_id="page", license="test")
    ).ingest()
    assert len(samples) == 3
    assert samples[-1].parent_id == "r1"
    assert samples[-1].polygon is not None


def test_xml_external_entities_are_refused(tmp_path: Path) -> None:
    xml = tmp_path / "malicious.xml"
    xml.write_text(
        '<!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/passwd">]><alto>&e;</alto>',
        encoding="utf-8",
    )
    with pytest.raises(DefusedXmlException):
        GenericManifestAdapter(DataConfig(input_path=xml, dataset_id="x", license="test")).ingest()


def test_dataset_adapter_guards(tmp_path: Path, sample_image: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([_row(sample_image)]), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="accepted_license"):
        BanglaWritingAdapter(DataConfig(input_path=manifest, dataset_id="bn", license="x")).ingest()
    _, bangla, capability = BanglaWritingAdapter(
        DataConfig(
            input_path=manifest,
            dataset_id="bn",
            license="x",
            accepted_license=True,
        )
    ).ingest()
    assert bangla[0].script is ScriptLabel.BENGALI
    assert not capability.redistribution_permitted
    with pytest.raises(ConfigurationError, match="word crops"):
        IIITHWDevAdapter(
            DataConfig(
                input_path=manifest,
                dataset_id="dv",
                license="x",
                accepted_license=True,
            )
        ).ingest()
    with pytest.raises(ConfigurationError, match="character"):
        BanglaLekhaIsolatedAdapter(
            DataConfig(input_path=manifest, dataset_id="chars", license="x")
        ).ingest()


def test_unsupported_manifest_format(tmp_path: Path) -> None:
    path = tmp_path / "manifest.txt"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Unsupported"):
        GenericManifestAdapter(DataConfig(input_path=path, dataset_id="x", license="test")).ingest()


def test_manifest_source_hash_is_computed_once(
    tmp_path: Path,
    sample_image: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = tmp_path / "manifest.json"
    rows = [
        {**_row(sample_image), "sample_id": "sample-1"},
        {**_row(sample_image), "sample_id": "sample-2"},
    ]
    manifest.write_text(json.dumps(rows), encoding="utf-8")
    calls = 0
    original = adapters_module.sha256_file

    def counted(path: Path) -> str:
        nonlocal calls
        calls += 1
        return original(path)

    adapters_module._cached_source_hash.cache_clear()
    monkeypatch.setattr(adapters_module, "sha256_file", counted)
    raw, samples, _ = GenericManifestAdapter(
        DataConfig(input_path=manifest, dataset_id="fixture", license="test")
    ).ingest()
    assert len(raw) == len(samples) == 2
    assert calls == 1
