# SPDX-License-Identifier: Apache-2.0
"""Canonical manifest persistence and cross-record validation."""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from indicscribe.exceptions import ManifestValidationError
from indicscribe.schemas import CanonicalSample, SampleType
from indicscribe.utils import atomic_write_json, ensure_within


def records_to_frame(records: list[CanonicalSample]) -> pd.DataFrame:
    """Convert records to Arrow-friendly values."""
    rows: list[dict[str, Any]] = []
    for record in records:
        row = record.model_dump(mode="json")
        if row["polygon"] is not None:
            row["polygon"] = json.dumps(row["polygon"], separators=(",", ":"))
        rows.append(row)
    return pd.DataFrame(rows)  # type: ignore[no-any-return]


def write_frame_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Write Parquet through a same-directory temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(suffix=".parquet", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Write UTF-8 CSV through a same-directory temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(suffix=".csv", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_manifest(records: list[CanonicalSample], path: Path) -> None:
    write_frame_atomic(records_to_frame(records), path)


def read_canonical_manifest(path: Path) -> list[CanonicalSample]:
    frame = pd.read_parquet(path)
    records: list[CanonicalSample] = []
    for row in frame.to_dict(orient="records"):
        for key, value in list(row.items()):
            if pd.isna(value) and not isinstance(value, (list, tuple, dict)):
                row[key] = None
        if isinstance(row.get("polygon"), str):
            row["polygon"] = json.loads(row["polygon"])
        records.append(CanonicalSample.model_validate(row))
    return records


class ManifestValidator:
    """Perform record, hierarchy, file, and capability-aware checks."""

    def __init__(self, data_roots: list[Path], *, check_images: bool = True) -> None:
        self.data_roots = data_roots
        self.check_images = check_images

    def validate(self, records: list[CanonicalSample]) -> dict[str, Any]:
        errors: list[dict[str, str]] = []
        warnings: list[dict[str, str]] = []
        identifiers = [record.sample_id for record in records]
        for identifier, count in Counter(identifiers).items():
            if count > 1:
                errors.append({"sample_id": identifier, "code": "duplicate_id", "message": f"Appears {count} times"})
        by_id = {record.sample_id: record for record in records}
        for record in records:
            self._validate_record(record, by_id, errors, warnings)
        report = {
            "schema_version": "1.0",
            "valid": not errors,
            "sample_count": len(records),
            "errors": errors,
            "warnings": warnings,
            "counts": {
                "by_sample_type": dict(Counter(record.sample_type.value for record in records)),
                "by_script": dict(Counter(record.script.value for record in records)),
                "by_split": dict(Counter(record.split.value for record in records)),
            },
        }
        return report

    def validate_or_raise(
        self,
        records: list[CanonicalSample],
        report_path: Path | None = None,
    ) -> dict[str, Any]:
        report = self.validate(records)
        if report_path is not None:
            atomic_write_json(report_path, report)
        if not report["valid"]:
            first = report["errors"][0]
            raise ManifestValidationError(
                f"Manifest validation failed ({first['code']}): {first['message']}"
            )
        return report

    def _validate_record(
        self,
        record: CanonicalSample,
        by_id: dict[str, CanonicalSample],
        errors: list[dict[str, str]],
        warnings: list[dict[str, str]],
    ) -> None:
        if record.parent_id:
            parent = by_id.get(record.parent_id)
            if parent is None:
                errors.append(self._issue(record, "missing_parent", f"Unknown parent_id {record.parent_id}"))
            elif parent.dataset_id != record.dataset_id:
                errors.append(self._issue(record, "cross_dataset_parent", "Parent belongs to another dataset"))
            elif not self._compatible(parent.sample_type, record.sample_type):
                errors.append(self._issue(record, "incompatible_parent", f"{parent.sample_type.value} cannot parent {record.sample_type.value}"))
        if record.page_id and record.sample_type is not SampleType.PAGE:
            page = by_id.get(record.page_id)
            if page is not None and page.sample_type is not SampleType.PAGE:
                errors.append(self._issue(record, "invalid_page_reference", "page_id does not refer to a page sample"))
        try:
            path = ensure_within(record.path, self.data_roots) if self.data_roots else record.path.resolve()
        except ValueError as error:
            errors.append(self._issue(record, "path_outside_root", str(error)))
            return
        if not path.is_file():
            errors.append(self._issue(record, "missing_file", str(path)))
            return
        if self.check_images:
            try:
                with Image.open(path) as image:
                    image.verify()
            except (OSError, UnidentifiedImageError) as error:
                errors.append(self._issue(record, "undecodable_image", str(error)))
        if not (record.writer_id or record.source_document_id or record.source_form_id or record.page_id):
            warnings.append(self._issue(record, "missing_group_identity", "Writer/document/page independence cannot be established"))
        if not record.license:
            warnings.append(self._issue(record, "missing_license", "No record-level license supplied"))

    @staticmethod
    def _issue(record: CanonicalSample, code: str, message: str) -> dict[str, str]:
        return {"sample_id": record.sample_id, "code": code, "message": message}

    @staticmethod
    def _compatible(parent: SampleType, child: SampleType) -> bool:
        order = {
            SampleType.PAGE: 0,
            SampleType.REGION: 1,
            SampleType.LINE: 2,
            SampleType.WORD: 3,
            SampleType.CHARACTER: 4,
        }
        return order[parent] < order[child]


def parse_canonical_rows(rows: list[dict[str, Any]]) -> list[CanonicalSample]:
    """Parse rows and aggregate Pydantic failures into one error."""
    records: list[CanonicalSample] = []
    failures: list[str] = []
    for index, row in enumerate(rows):
        try:
            records.append(CanonicalSample.model_validate(row))
        except ValidationError as error:
            failures.append(f"row {index}: {error}")
    if failures:
        raise ManifestValidationError("\n".join(failures[:10]))
    return records
