from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from indicscribe.config import SplitConfig
from indicscribe.data.manifest import (
    ManifestValidator,
    parse_canonical_rows,
    read_canonical_manifest,
    write_manifest,
)
from indicscribe.data.split import assign_group_splits, validate_split_integrity
from indicscribe.data.usage import UsageLedger
from indicscribe.exceptions import (
    ManifestValidationError,
    PartitionAccessError,
    SplitIntegrityError,
)
from indicscribe.schemas import CanonicalSample, SampleType, ScriptLabel, SplitName


def test_manifest_round_trip_and_validation(
    tmp_path: Path, page_and_word: list[CanonicalSample]
) -> None:
    path = tmp_path / "manifest.parquet"
    write_manifest(page_and_word, path)
    loaded = read_canonical_manifest(path)
    assert [item.sample_id for item in loaded] == ["page-1", "word-1"]
    report = ManifestValidator([tmp_path]).validate(loaded)
    assert report["valid"]
    assert report["counts"]["by_sample_type"] == {"page": 1, "word": 1}


def test_manifest_detects_duplicate_missing_parent_and_escape(
    tmp_path: Path, page_and_word: list[CanonicalSample]
) -> None:
    duplicate = page_and_word[0].model_copy()
    missing_parent = page_and_word[1].model_copy(update={"sample_id": "w2", "parent_id": "absent"})
    report = ManifestValidator([tmp_path]).validate([*page_and_word, duplicate, missing_parent])
    codes = {error["code"] for error in report["errors"]}
    assert {"duplicate_id", "missing_parent"} <= codes
    outside = page_and_word[0].model_copy(
        update={"sample_id": "outside", "path": Path("C:/outside.png")}
    )
    assert (
        ManifestValidator([tmp_path], check_images=False).validate([outside])["errors"][0]["code"]
        == "path_outside_root"
    )


def test_parse_rows_aggregates_validation_failures() -> None:
    with pytest.raises(ManifestValidationError, match="row 0"):
        parse_canonical_rows([{"sample_id": ""}])


def _pages(tmp_path: Path, count: int = 20) -> list[CanonicalSample]:
    records = []
    for index in range(count):
        path = tmp_path / f"{index}.png"
        assert cv2.imwrite(str(path), np.full((12, 12), 20 + index, dtype=np.uint8))
        records.append(
            CanonicalSample(
                sample_id=f"p{index}",
                path=path,
                dataset_id="d",
                sample_type=SampleType.PAGE,
                script=ScriptLabel.BENGALI if index % 2 else ScriptLabel.DEVANAGARI,
                writer_id=f"writer-{index // 2}",
                transcription_raw=f"text-{index}",
            )
        )
    return records


def test_split_is_deterministic_and_writer_safe(tmp_path: Path) -> None:
    first = assign_group_splits(_pages(tmp_path), SplitConfig(seed=7))
    second = assign_group_splits(_pages(tmp_path), SplitConfig(seed=7))
    mapping1 = {row["sample_id"]: row["split"] for row in first.assignment_rows}
    mapping2 = {row["sample_id"]: row["split"] for row in second.assignment_rows}
    assert mapping1 == mapping2
    by_writer: dict[str, set[SplitName]] = {}
    for record in first.records:
        by_writer.setdefault(record.writer_id or "", set()).add(record.split)
    assert all(len(values) == 1 for values in by_writer.values())
    assert validate_split_integrity(first.records)["valid"]


def test_split_preserves_locked_components(tmp_path: Path) -> None:
    records = _pages(tmp_path, 2)
    records[0].split = SplitName.TRAIN
    records[1].writer_id = records[0].writer_id
    records[1].split = SplitName.TEST
    with pytest.raises(SplitIntegrityError, match="conflicting"):
        assign_group_splits(records, SplitConfig(), lock_existing=True)


def test_required_identity_fails_safely(tmp_path: Path, sample_image: Path) -> None:
    record = CanonicalSample(
        sample_id="unverifiable",
        path=sample_image,
        dataset_id="d",
        sample_type=SampleType.PAGE,
        script=ScriptLabel.BENGALI,
    )
    with pytest.raises(SplitIntegrityError, match="independence"):
        assign_group_splits(
            [record],
            SplitConfig(require_group_identity=True),
        )


def test_usage_ledger_enforces_partition(page_and_word: list[CanonicalSample]) -> None:
    page_and_word[0].split = SplitName.TRAIN
    ledger = UsageLedger()
    assert ledger.require(
        [page_and_word[0]],
        stage="fit",
        purpose="fit parameters",
        allowed={SplitName.TRAIN},
    )
    assert ledger.events()[0]["observed_splits"] == ("train",)
    page_and_word[0].split = SplitName.TEST
    with pytest.raises(PartitionAccessError, match="forbidden"):
        ledger.require(
            [page_and_word[0]],
            stage="fit",
            purpose="fit parameters",
            allowed={SplitName.TRAIN},
        )
