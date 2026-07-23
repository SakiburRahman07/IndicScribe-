# SPDX-License-Identifier: Apache-2.0
"""Deterministic group-aware splitting and leakage checks."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from indicscribe.config import SplitConfig
from indicscribe.exceptions import SplitIntegrityError
from indicscribe.schemas import CanonicalSample, SplitName


class UnionFind:
    def __init__(self, values: list[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left != root_right:
            if root_left < root_right:
                self.parent[root_right] = root_left
            else:
                self.parent[root_left] = root_right


def _length_bin(sample: CanonicalSample) -> str:
    length = len(sample.transcription_nfc or "")
    if length <= 3:
        return "short"
    if length <= 8:
        return "medium"
    return "long"


def build_components(
    records: list[CanonicalSample],
    *,
    perceptual_hashes: dict[str, int] | None = None,
    near_duplicate_hamming: int = 4,
) -> tuple[dict[str, list[CanonicalSample]], list[str]]:
    """Union every identity, ancestry, exact-hash, and near-duplicate edge."""
    union = UnionFind([record.sample_id for record in records])
    lookup: dict[tuple[str, str, str], str] = {}
    warnings: list[str] = []
    by_id = {record.sample_id: record for record in records}
    for record in records:
        if record.parent_id and record.parent_id in by_id:
            union.union(record.sample_id, record.parent_id)
        identities = {
            "writer": record.writer_id,
            "document": record.source_document_id,
            "form": record.source_form_id,
            "page": record.page_id,
            "hash": record.source_hash,
        }
        present = False
        for kind, value in identities.items():
            if not value:
                continue
            present = True
            key = (record.dataset_id, kind, value)
            previous = lookup.setdefault(key, record.sample_id)
            union.union(previous, record.sample_id)
        if not present:
            warnings.append(
                f"{record.sample_id}: missing writer/document/form/page identity; independence is unverified"
            )
    if perceptual_hashes:
        items = sorted(perceptual_hashes.items())
        thumbnails: dict[str, np.ndarray] = {}

        def thumbnail(sample_id: str) -> np.ndarray | None:
            if sample_id in thumbnails:
                return thumbnails[sample_id]
            record = by_id.get(sample_id)
            if record is None:
                return None
            image = cv2.imread(str(record.path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                return None
            value = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA).astype(
                np.float32
            )
            thumbnails[sample_id] = value
            return value

        for index, (left_id, left_hash) in enumerate(items):
            if left_id not in by_id:
                continue
            for right_id, right_hash in items[index + 1 :]:
                if right_id not in by_id:
                    continue
                if (left_hash ^ right_hash).bit_count() > near_duplicate_hamming:
                    continue
                left_image, right_image = thumbnail(left_id), thumbnail(right_id)
                if left_image is None or right_image is None:
                    continue
                normalized_mae = float(np.mean(np.abs(left_image - right_image)) / 255.0)
                # Perceptual hashes are deliberately only a candidate filter:
                # documents sharing a form template are not necessarily
                # duplicates. The pixel check suppresses those false links.
                if normalized_mae <= 0.01:
                    union.union(left_id, right_id)
    components: dict[str, list[CanonicalSample]] = defaultdict(list)
    for record in records:
        components[union.find(record.sample_id)].append(record)
    return dict(components), warnings


@dataclass(frozen=True)
class SplitResult:
    records: list[CanonicalSample]
    assignment_rows: list[dict[str, Any]]
    report: dict[str, Any]


def assign_group_splits(
    records: list[CanonicalSample],
    config: SplitConfig,
    *,
    lock_existing: bool = True,
    perceptual_hashes: dict[str, int] | None = None,
) -> SplitResult:
    """Assign whole connected components using deterministic stratified balancing."""
    components, warnings = build_components(
        records,
        perceptual_hashes=perceptual_hashes,
        near_duplicate_hamming=config.near_duplicate_hamming,
    )
    if config.require_group_identity and warnings:
        raise SplitIntegrityError(warnings[0])
    split_names: list[SplitName] = [
        SplitName.TRAIN,
        SplitName.VALIDATION,
        SplitName.CALIBRATION,
        SplitName.TEST,
    ]
    targets = {SplitName(name): ratio * len(records) for name, ratio in config.ratios().items()}
    assigned_counts = Counter[SplitName]()
    strata_counts: dict[SplitName, Counter[str]] = {name: Counter() for name in split_names}
    assignments: dict[str, SplitName] = {}
    rng = np.random.default_rng(config.seed)
    sortable: list[tuple[int, float, str, list[CanonicalSample]]] = []
    for root, members in components.items():
        sortable.append((-len(members), float(rng.random()), root, members))
    for _, _, root, members in sorted(sortable):
        existing = {member.split for member in members if member.split is not SplitName.UNASSIGNED}
        chosen: SplitName
        if lock_existing and len(existing) > 1:
            raise SplitIntegrityError(f"Protected component {root} has conflicting locked splits: {existing}")
        if lock_existing and existing:
            chosen = next(iter(existing))
        else:
            member_strata = Counter(f"{member.script.value}:{_length_bin(member)}" for member in members)

            component_size = len(members)
            component_strata = member_strata

            def cost(
                candidate: SplitName,
                component_size: int = component_size,
                component_strata: Counter[str] = component_strata,
            ) -> tuple[float, str]:
                projected = assigned_counts[candidate] + component_size
                size_cost = ((projected - targets[candidate]) / max(targets[candidate], 1.0)) ** 2
                stratum_cost = sum(
                    (strata_counts[candidate][key] + value) ** 2
                    for key, value in component_strata.items()
                ) / max(projected, 1)
                return size_cost + 0.001 * stratum_cost, candidate.value

            chosen = split_names[0]
            best_cost = cost(chosen)
            for candidate in split_names[1:]:
                candidate_cost = cost(candidate)
                if candidate_cost < best_cost:
                    chosen = candidate
                    best_cost = candidate_cost
        assignments[root] = chosen
        for member in members:
            member.split = chosen
            assigned_counts[chosen] += 1
            strata_counts[chosen][f"{member.script.value}:{_length_bin(member)}"] += 1
    assignment_rows = [
        {
            "sample_id": record.sample_id,
            "component_id": root,
            "split": assignments[root].value,
            "dataset_id": record.dataset_id,
            "script": record.script.value,
        }
        for root, members in sorted(components.items())
        for record in sorted(members, key=lambda item: item.sample_id)
    ]
    integrity = validate_split_integrity(
        records,
        perceptual_hashes=perceptual_hashes,
        near_duplicate_hamming=config.near_duplicate_hamming,
        raise_on_error=True,
    )
    report = {
        **integrity,
        "seed": config.seed,
        "target_ratios": config.ratios(),
        "actual_counts": {name.value: assigned_counts[name] for name in split_names},
        "actual_ratios": {
            name.value: assigned_counts[name] / max(len(records), 1) for name in split_names
        },
        "ratio_deviation": {
            name.value: assigned_counts[name] / max(len(records), 1) - config.ratios()[name.value]
            for name in split_names
        },
        "warnings": warnings,
    }
    return SplitResult(records=records, assignment_rows=assignment_rows, report=report)


def validate_split_integrity(
    records: list[CanonicalSample],
    *,
    perceptual_hashes: dict[str, int] | None = None,
    near_duplicate_hamming: int = 4,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    errors: list[dict[str, str]] = []
    by_id = {record.sample_id: record for record in records}
    identities: dict[tuple[str, str, str], set[SplitName]] = defaultdict(set)
    for record in records:
        if record.split is SplitName.UNASSIGNED:
            errors.append({"code": "unassigned", "sample_id": record.sample_id})
        if record.parent_id and record.parent_id in by_id:
            parent = by_id[record.parent_id]
            if parent.split != record.split:
                errors.append({"code": "parent_leakage", "sample_id": record.sample_id})
        for kind, value in {
            "writer": record.writer_id,
            "document": record.source_document_id,
            "form": record.source_form_id,
            "page": record.page_id,
            "hash": record.source_hash,
        }.items():
            if value:
                identities[(record.dataset_id, kind, value)].add(record.split)
    for (dataset, kind, value), splits in identities.items():
        if len(splits) > 1:
            errors.append(
                {
                    "code": f"{kind}_leakage",
                    "sample_id": f"{dataset}:{value}",
                    "message": ",".join(sorted(split.value for split in splits)),
                }
            )
    if perceptual_hashes:
        items = sorted(perceptual_hashes.items())
        thumbnail_cache: dict[str, np.ndarray] = {}

        def load_thumbnail(sample_id: str) -> np.ndarray | None:
            if sample_id in thumbnail_cache:
                return thumbnail_cache[sample_id]
            record = by_id.get(sample_id)
            if record is None:
                return None
            image = cv2.imread(str(record.path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                return None
            result = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA).astype(
                np.float32
            )
            thumbnail_cache[sample_id] = result
            return result

        for index, (left, left_hash) in enumerate(items):
            for right, right_hash in items[index + 1 :]:
                if (
                    left not in by_id
                    or right not in by_id
                    or (left_hash ^ right_hash).bit_count() > near_duplicate_hamming
                ):
                    continue
                left_image, right_image = load_thumbnail(left), load_thumbnail(right)
                if left_image is None or right_image is None:
                    continue
                if (
                    float(np.mean(np.abs(left_image - right_image)) / 255.0)
                    <= 0.01
                    and by_id[left].split != by_id[right].split
                ):
                    errors.append(
                        {
                            "code": "near_duplicate_leakage",
                            "sample_id": f"{left}|{right}",
                        }
                    )
    report = {"valid": not errors, "errors": errors, "checked_samples": len(records)}
    if errors and raise_on_error:
        raise SplitIntegrityError(f"Split integrity failed: {errors[0]}")
    return report
