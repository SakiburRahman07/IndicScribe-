# SPDX-License-Identifier: Apache-2.0
"""Shared, download-free dataset preparation safeguards."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

IMAGE_SUFFIXES = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def inventory(source: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(item for item in source.rglob("*") if item.is_file()):
        rows.append(
            {
                "relative_path": path.relative_to(source).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows


def image_rows(
    source: Path,
    *,
    dataset_id: str,
    sample_type: str,
    script: str,
    split_from_path: bool = False,
) -> Iterable[dict[str, str]]:
    for index, path in enumerate(
        sorted(item for item in source.rglob("*") if item.suffix.lower() in IMAGE_SUFFIXES)
    ):
        relative = path.relative_to(source)
        split = ""
        if split_from_path:
            lowered = {part.lower() for part in relative.parts}
            split = next(
                (
                    name
                    for name in ("train", "validation", "calibration", "test")
                    if name in lowered
                ),
                "",
            )
        yield {
            "sample_id": f"{dataset_id}-{index:08d}",
            "path": str(path.resolve()),
            "dataset_id": dataset_id,
            "sample_type": sample_type,
            "script": script,
            "split": split or "unassigned",
            "transcription_raw": "",
            "source_document_id": relative.parts[0] if len(relative.parts) > 1 else "",
            "page_id": relative.parent.as_posix() if relative.parent != Path(".") else "",
            "writer_id": "",
        }


def _matching_labelme_json(image: Path) -> Path | None:
    """Return the sidecar JSON for an image, preferring the identical stem."""
    candidate = image.with_suffix(".json")
    if candidate.is_file():
        return candidate
    matches = sorted(image.parent.glob(f"{image.stem}.*.json"))
    return matches[0] if len(matches) == 1 else None


def banglawriting_rows(source: Path, *, dataset_id: str) -> list[dict[str, str]]:
    """Convert BanglaWriting LabelMe page annotations into canonical-like rows."""
    images = sorted(
        item for item in source.rglob("*") if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
    )
    missing_annotations = [image for image in images if _matching_labelme_json(image) is None]
    if missing_annotations:
        preview = ", ".join(path.relative_to(source).as_posix() for path in missing_annotations[:5])
        raise SystemExit(
            "BanglaWriting source has images without matching LabelMe JSON files: "
            f"{preview}. Use one complete raw.zip or converted.zip archive."
        )

    fieldnames = (
        "sample_id",
        "path",
        "dataset_id",
        "sample_type",
        "script",
        "parent_id",
        "page_id",
        "word_id",
        "split",
        "transcription_raw",
        "source_document_id",
        "writer_id",
        "bbox_xmin",
        "bbox_ymin",
        "bbox_xmax",
        "bbox_ymax",
        "reading_order",
        "width",
        "height",
        "annotation_version",
    )
    rows: list[dict[str, str]] = []
    for page_index, image in enumerate(images):
        annotation_path = _matching_labelme_json(image)
        assert annotation_path is not None
        try:
            payload = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Invalid BanglaWriting annotation {annotation_path}: {exc}") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("shapes"), list):
            raise SystemExit(
                f"Invalid BanglaWriting LabelMe JSON (missing shapes list): {annotation_path}"
            )

        stem = image.stem
        writer_id = stem.split("_", 1)[0].strip() or stem
        page_id = f"{dataset_id}-page-{page_index:08d}"
        base = {name: "" for name in fieldnames}
        base.update(
            {
                "sample_id": page_id,
                "path": str(image.resolve()),
                "dataset_id": dataset_id,
                "sample_type": "page",
                "script": "bengali",
                "page_id": page_id,
                "split": "unassigned",
                "source_document_id": page_id,
                "writer_id": writer_id,
                "width": str(payload.get("imageWidth") or ""),
                "height": str(payload.get("imageHeight") or ""),
                "annotation_version": str(payload.get("version") or "labelme"),
            }
        )
        rows.append(base)

        for shape_index, shape in enumerate(payload["shapes"]):
            if not isinstance(shape, dict):
                raise SystemExit(f"Invalid shape #{shape_index} in {annotation_path}")
            label = shape.get("label")
            points = shape.get("points")
            if not isinstance(label, str) or not label.strip():
                raise SystemExit(f"Missing Unicode label for shape #{shape_index} in {annotation_path}")
            if (
                not isinstance(points, list)
                or len(points) < 2
                or any(
                    not isinstance(point, list | tuple)
                    or len(point) != 2
                    or not all(isinstance(value, int | float) for value in point)
                    for point in points
                )
            ):
                raise SystemExit(f"Invalid points for shape #{shape_index} in {annotation_path}")
            xs = [float(point[0]) for point in points]
            ys = [float(point[1]) for point in points]
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            if xmin < 0 or ymin < 0 or xmax <= xmin or ymax <= ymin:
                raise SystemExit(f"Invalid bounding box for shape #{shape_index} in {annotation_path}")

            word_id = f"{page_id}-word-{shape_index:05d}"
            word = dict(base)
            word.update(
                {
                    "sample_id": word_id,
                    "sample_type": "word",
                    "parent_id": page_id,
                    "word_id": word_id,
                    "transcription_raw": label,
                    "bbox_xmin": str(xmin),
                    "bbox_ymin": str(ymin),
                    "bbox_xmax": str(xmax),
                    "bbox_ymax": str(ymax),
                    "reading_order": str(shape_index),
                }
            )
            rows.append(word)
    return rows


def prepare(
    *,
    source: Path,
    output: Path,
    accept_license: bool,
    dataset_id: str,
    dataset_version: str,
    license_name: str,
    license_url: str,
    citation: str,
    sample_type: str,
    script: str,
    required_globs: tuple[str, ...] = (),
    split_from_path: bool = False,
    annotation_format: str | None = None,
) -> None:
    source = source.expanduser().resolve()
    output = output.expanduser().resolve()
    if not accept_license:
        raise SystemExit(
            "Refusing preparation: review the official terms and pass --accept-license."
        )
    if not source.is_dir():
        raise SystemExit(f"Local source directory does not exist: {source}")
    if source == output or source in output.parents:
        raise SystemExit("Output must not be the source directory or a child of it.")
    missing = [pattern for pattern in required_globs if not any(source.glob(pattern))]
    if missing:
        raise SystemExit(f"Source structure verification failed; missing: {missing}")
    files = inventory(source)
    if not files:
        raise SystemExit("Source directory contains no files.")
    if annotation_format == "banglawriting_labelme":
        images = banglawriting_rows(source, dataset_id=dataset_id)
    else:
        images = list(
            image_rows(
                source,
                dataset_id=dataset_id,
                sample_type=sample_type,
                script=script,
                split_from_path=split_from_path,
            )
        )
    if not images:
        raise SystemExit("Source structure contains no supported image files.")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Output exists and is not empty: {output}")
    temp = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        with (temp / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(images[0]))
            writer.writeheader()
            writer.writerows(images)
        (temp / "sha256_inventory.json").write_text(
            json.dumps(files, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        catalog = {
            "schema_version": "1.0",
            "dataset_id": dataset_id,
            "dataset_version": dataset_version,
            "prepared_at": datetime.now(timezone.utc).isoformat(),
            "local_source": str(source),
            "license": license_name,
            "license_url": license_url,
            "license_accepted": True,
            "citation": citation,
            "sample_type": sample_type,
            "script": script,
            "image_count": sum(row["sample_type"] == "page" for row in images),
            "record_count": len(images),
            "annotation_format": annotation_format,
            "inventory_sha256": sha256_file(temp / "sha256_inventory.json"),
            "notes": [
                "No source data were downloaded or copied.",
                "The manifest contains absolute local paths and must not be redistributed.",
                "Writer identity and transcription fields require dataset-specific verification.",
            ],
        }
        (temp / "dataset_catalog.json").write_text(
            json.dumps(catalog, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temp, output)
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    page_count = sum(row["sample_type"] == "page" for row in images)
    recognition_count = len(images) - page_count
    print(
        f"Prepared {page_count} local images and {recognition_count} "
        f"annotation records in {output}"
    )
    print("Review and enrich manifest.csv before any scientific run.")
