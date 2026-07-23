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
            "split": split,
            "transcription_raw": "",
            "source_document_id": relative.parts[0] if len(relative.parts) > 1 else "",
            "page_id": relative.parent.as_posix() if relative.parent != Path(".") else "",
            "writer_id": "",
        }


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
            "image_count": len(images),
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
    print(f"Prepared {len(images)} local images in {output}")
    print("Review and enrich manifest.csv before any scientific run.")
