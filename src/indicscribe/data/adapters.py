# SPDX-License-Identifier: Apache-2.0
"""Dataset adapters with explicit provenance and no automatic downloads."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
from defusedxml import ElementTree

from indicscribe.config import DataConfig
from indicscribe.exceptions import ConfigurationError
from indicscribe.schemas import (
    CanonicalSample,
    DatasetCapability,
    PluginMetadata,
    RawImportRecord,
    SampleType,
    ScriptLabel,
)
from indicscribe.utils import canonical_json_bytes, sha256_bytes, sha256_file


@lru_cache(maxsize=256)
def _cached_source_hash(path: Path) -> str:
    """Avoid hashing one manifest again for every imported row."""
    return sha256_file(path)


def _raw_record(
    dataset_id: str,
    source_format: str,
    source_file: Path,
    locator: str,
    payload: dict[str, Any],
) -> RawImportRecord:
    return RawImportRecord(
        raw_record_id=sha256_bytes(
            canonical_json_bytes([dataset_id, str(source_file), locator, payload])
        ),
        dataset_id=dataset_id,
        source_format=source_format,
        source_file=source_file,
        row_locator=locator,
        payload_json=canonical_json_bytes(payload).decode("utf-8"),
        source_hash=_cached_source_hash(source_file),
    )


def _rows_from_path(path: Path) -> tuple[str, list[dict[str, Any]]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return "csv", list(csv.DictReader(handle))
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload if isinstance(payload, list) else payload.get("samples", [])
        if not isinstance(rows, list):
            raise ConfigurationError("JSON manifest must be a list or contain a samples list")
        return "json", rows
    if suffix == ".jsonl":
        return "jsonl", [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if suffix == ".parquet":
        rows = pd.read_parquet(path).to_dict(orient="records")
        return "parquet", [{str(key): value for key, value in row.items()} for row in rows]
    if suffix in {".xml"}:
        return _xml_rows(path)
    raise ConfigurationError(
        f"Unsupported manifest format {suffix!r}; use CSV, JSON, JSONL, Parquet, PAGE XML, ALTO XML, or a directory"
    )


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xml_rows(path: Path) -> tuple[str, list[dict[str, Any]]]:
    root = ElementTree.parse(path).getroot()
    root_name = _local_name(root.tag).lower()
    rows: list[dict[str, Any]] = []
    if root_name == "alto":
        file_name = next(
            (
                element.text
                for element in root.iter()
                if _local_name(element.tag) == "fileName" and element.text
            ),
            None,
        )
        image_path = (path.parent / file_name).resolve() if file_name else path.with_suffix(".png")
        alto_pages = [
            element for element in root.iter() if _local_name(element.tag) == "Page"
        ]
        page_element = alto_pages[0] if alto_pages else None
        page_id = (
            page_element.attrib.get("ID", f"{path.stem}:page")
            if page_element is not None
            else f"{path.stem}:page"
        )
        rows.append(
            {
                "sample_id": page_id,
                "page_id": page_id,
                "path": str(image_path),
                "dataset_id": path.stem,
                "sample_type": "page",
                "script": "unknown",
                "width": int(float(page_element.attrib.get("WIDTH", 0)))
                if page_element is not None
                else None,
                "height": int(float(page_element.attrib.get("HEIGHT", 0)))
                if page_element is not None
                else None,
            }
        )
        for index, element in enumerate(root.iter()):
            if _local_name(element.tag) != "String":
                continue
            rows.append(
                {
                    "sample_id": element.attrib.get("ID", f"alto-{index}"),
                    "parent_id": page_id,
                    "page_id": page_id,
                    "path": str(image_path),
                    "dataset_id": path.stem,
                    "sample_type": "word",
                    "script": "unknown",
                    "transcription_raw": element.attrib.get("CONTENT"),
                    "bbox_xmin": float(element.attrib.get("HPOS", 0)),
                    "bbox_ymin": float(element.attrib.get("VPOS", 0)),
                    "bbox_xmax": float(element.attrib.get("HPOS", 0))
                    + float(element.attrib.get("WIDTH", 0)),
                    "bbox_ymax": float(element.attrib.get("VPOS", 0))
                    + float(element.attrib.get("HEIGHT", 0)),
                }
            )
        return "alto_xml", rows
    pages = [element for element in root.iter() if _local_name(element.tag) == "Page"]
    if not pages:
        raise ConfigurationError("PAGE XML does not contain a Page element")
    page_element = pages[0]
    page_id = page_element.attrib.get("id", f"{path.stem}:page")
    image_name = page_element.attrib.get("imageFilename")
    image_path = (path.parent / image_name).resolve() if image_name else path.with_suffix(".png")
    rows.append(
        {
            "sample_id": page_id,
            "page_id": page_id,
            "path": str(image_path),
            "dataset_id": path.stem,
            "sample_type": "page",
            "script": "unknown",
            "width": int(page_element.attrib["imageWidth"])
            if "imageWidth" in page_element.attrib
            else None,
            "height": int(page_element.attrib["imageHeight"])
            if "imageHeight" in page_element.attrib
            else None,
        }
    )
    parent_map = {child: parent for parent in root.iter() for child in parent}
    recognized = {"TextRegion", "TextLine", "Word", "Glyph"}
    for index, element in enumerate(root.iter()):
        name = _local_name(element.tag)
        if name not in recognized:
            continue
        coords = next(
            (child for child in element if _local_name(child.tag) == "Coords"),
            None,
        )
        points = []
        if coords is not None:
            for pair in coords.attrib.get("points", "").split():
                x, y = pair.split(",")
                points.append((float(x), float(y)))
        text = None
        for descendant in element.iter():
            if _local_name(descendant.tag) == "Unicode":
                text = descendant.text
                break
        sample_type = {
            "TextRegion": "region",
            "TextLine": "line",
            "Word": "word",
            "Glyph": "character",
        }[name]
        parent_identifier = page_id
        ancestor = parent_map.get(element)
        while ancestor is not None:
            if _local_name(ancestor.tag) in recognized:
                parent_identifier = ancestor.attrib.get("id", page_id)
                break
            ancestor = parent_map.get(ancestor)
        row: dict[str, Any] = {
            "sample_id": element.attrib.get("id", f"page-{index}"),
            "parent_id": parent_identifier,
            "page_id": page_id,
            "path": str(image_path),
            "dataset_id": path.stem,
            "sample_type": sample_type,
            "script": "unknown",
            "transcription_raw": text,
            "polygon": points or None,
        }
        if points:
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]
            row.update(
                bbox_xmin=min(xs),
                bbox_ymin=min(ys),
                bbox_xmax=max(xs),
                bbox_ymax=max(ys),
            )
        rows.append(row)
    return "page_xml", rows


@dataclass
class GenericManifestAdapter:
    """Adapter for a canonical-like local manifest or image directory."""

    config: DataConfig
    adapter_id: ClassVar[str] = "generic"
    plugin_metadata: ClassVar[PluginMetadata] = PluginMetadata(
        implementation_version="0.1.0",
        supported_scripts=list(ScriptLabel),
        dependency_requirements=["pandas", "pyarrow", "defusedxml"],
        code_license="Apache-2.0",
    )

    def ingest(
        self,
    ) -> tuple[list[RawImportRecord], list[CanonicalSample], DatasetCapability]:
        path = self.config.input_path
        if path is None:
            raise ConfigurationError("data.input_path is required for the generic adapter")
        if path.is_dir():
            rows = self._folder_rows(path)
            source_format = "folder"
            source_file = path
        elif path.is_file():
            source_format, rows = _rows_from_path(path)
            source_file = path
        else:
            raise ConfigurationError(f"Input path does not exist: {path}")
        raw: list[RawImportRecord] = []
        samples: list[CanonicalSample] = []
        for index, row in enumerate(rows):
            normalized = self._normalize_row(row, path.parent if path.is_file() else path)
            raw.append(
                _raw_record(
                    self.config.dataset_id,
                    source_format,
                    source_file if source_file.is_file() else Path(normalized["path"]),
                    str(index),
                    row,
                )
            )
            samples.append(CanonicalSample.model_validate(normalized))
        capability = DatasetCapability(
            dataset_id=self.config.dataset_id,
            version=self.config.dataset_version,
            official_source=self.config.source_uri,
            license=self.config.license,
            citation=self.config.citation,
            granularities=sorted({sample.sample_type for sample in samples}, key=lambda item: item.value),
            ground_truth_types=self._ground_truth_types(samples),
            writer_identity_available=all(sample.writer_id is not None for sample in samples),
            official_splits_available=any(sample.split.value != "unassigned" for sample in samples),
            redistribution_permitted=False,
            permitted_claims=["Metrics only for supplied annotation granularities"],
            restrictions=["User is responsible for dataset license and consent compliance"],
        )
        return raw, samples, capability

    def _folder_rows(self, root: Path) -> list[dict[str, Any]]:
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".pdf"}
        return [
            {
                "sample_id": f"{self.config.dataset_id}:{path.relative_to(root).as_posix()}",
                "path": str(path),
                "dataset_id": self.config.dataset_id,
                "sample_type": "page",
                "script": "unknown",
                "page_id": f"{self.config.dataset_id}:page:{index}",
            }
            for index, path in enumerate(sorted(root.rglob("*")))
            if path.is_file() and path.suffix.lower() in extensions
        ]

    def _normalize_row(self, row: dict[str, Any], base: Path) -> dict[str, Any]:
        normalized = dict(row)
        for key, value in list(normalized.items()):
            if isinstance(value, str) and not value.strip():
                if key == "split":
                    normalized[key] = "unassigned"
                elif key not in {"sample_id", "path", "dataset_id", "sample_type", "script"}:
                    normalized[key] = None
        normalized.setdefault("dataset_id", self.config.dataset_id)
        normalized.setdefault("license", self.config.license)
        normalized.setdefault("source_uri", self.config.source_uri)
        normalized.setdefault("source_version", self.config.dataset_version)
        candidate = Path(str(normalized["path"]))
        normalized["path"] = candidate if candidate.is_absolute() else (base / candidate).resolve()
        return normalized

    @staticmethod
    def _ground_truth_types(samples: list[CanonicalSample]) -> list[str]:
        types: set[str] = set()
        if any(sample.transcription_raw is not None for sample in samples):
            types.add("transcription")
        if any(sample.bbox is not None for sample in samples):
            types.add("geometry")
        if any(sample.reading_order is not None for sample in samples):
            types.add("reading_order")
        if all(sample.script is not ScriptLabel.UNKNOWN for sample in samples):
            types.add("script")
        return sorted(types)


@dataclass
class BanglaWritingAdapter(GenericManifestAdapter):
    """Local-only BanglaWriting adapter with noncommercial restrictions."""

    adapter_id: ClassVar[str] = "banglawriting"

    def ingest(
        self,
    ) -> tuple[list[RawImportRecord], list[CanonicalSample], DatasetCapability]:
        if not self.config.accepted_license:
            raise ConfigurationError(
                "BanglaWriting preparation requires data.accepted_license=true after reviewing CC BY-NC 3.0"
            )
        raw, samples, _ = super().ingest()
        for sample in samples:
            if sample.script is ScriptLabel.UNKNOWN:
                sample.script = ScriptLabel.BENGALI
            sample.license = "CC BY-NC 3.0"
        capability = DatasetCapability(
            dataset_id=self.config.dataset_id,
            version="1",
            official_source="https://data.mendeley.com/datasets/r43wkvdk4w/1",
            license="CC BY-NC 3.0",
            citation="10.17632/r43wkvdk4w.1",
            granularities=sorted({sample.sample_type for sample in samples}, key=lambda item: item.value),
            ground_truth_types=["geometry", "script", "transcription"],
            writer_identity_available=all(sample.writer_id is not None for sample in samples),
            official_splits_available=False,
            redistribution_permitted=False,
            permitted_claims=["Bengali page/word localization", "Bengali word recognition"],
            restrictions=["Noncommercial license", "Do not redistribute images", "No demographic analysis by default"],
        )
        return raw, samples, capability


@dataclass
class IIITHWDevAdapter(GenericManifestAdapter):
    """Local-only IIIT-HW-Dev word-crop adapter."""

    adapter_id: ClassVar[str] = "iiit_hw_dev"

    def ingest(
        self,
    ) -> tuple[list[RawImportRecord], list[CanonicalSample], DatasetCapability]:
        if not self.config.accepted_license:
            raise ConfigurationError(
                "IIIT-HW-Dev preparation requires data.accepted_license=true after reviewing the official terms"
            )
        raw, samples, _ = super().ingest()
        if any(sample.sample_type is not SampleType.WORD for sample in samples):
            raise ConfigurationError("IIIT-HW-Dev must be ingested as word crops only")
        for sample in samples:
            sample.script = ScriptLabel.DEVANAGARI
        capability = DatasetCapability(
            dataset_id=self.config.dataset_id,
            version=self.config.dataset_version,
            official_source="https://cvit.iiit.ac.in/research/projects/cvit-projects/indic-hw-data",
            license=self.config.license,
            citation="Offline Handwriting Recognition on Devanagari using a new Benchmark Dataset",
            granularities=[SampleType.WORD],
            ground_truth_types=["script", "transcription"],
            writer_identity_available=all(sample.writer_id is not None for sample in samples),
            official_splits_available=any(sample.split.value != "unassigned" for sample in samples),
            redistribution_permitted=False,
            permitted_claims=["Devanagari word recognition"],
            restrictions=["No page or line layout claims", "Follow current official access terms"],
        )
        return raw, samples, capability


@dataclass
class BanglaLekhaIsolatedAdapter(GenericManifestAdapter):
    """Auxiliary isolated-character adapter with demographics excluded."""

    adapter_id: ClassVar[str] = "banglalekha_isolated"

    def ingest(
        self,
    ) -> tuple[list[RawImportRecord], list[CanonicalSample], DatasetCapability]:
        raw, samples, _ = super().ingest()
        if any(sample.sample_type is not SampleType.CHARACTER for sample in samples):
            raise ConfigurationError("BanglaLekha-Isolated supports character samples only")
        for sample in samples:
            sample.script = ScriptLabel.BENGALI
        capability = DatasetCapability(
            dataset_id=self.config.dataset_id,
            version=self.config.dataset_version,
            official_source="https://doi.org/10.1016/j.dib.2017.03.035",
            license=self.config.license,
            citation="10.1016/j.dib.2017.03.035",
            granularities=[SampleType.CHARACTER],
            ground_truth_types=["class_label", "script"],
            writer_identity_available=all(sample.writer_id is not None for sample in samples),
            official_splits_available=False,
            redistribution_permitted=False,
            permitted_claims=["Auxiliary character classification", "Tokenizer smoke testing"],
            restrictions=["No full-OCR claims", "Demographic fields excluded by default"],
        )
        return raw, samples, capability
