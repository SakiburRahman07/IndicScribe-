# SPDX-License-Identifier: Apache-2.0
"""Dataset ingestion, validation, and splitting."""

from indicscribe.data.adapters import GenericManifestAdapter
from indicscribe.data.manifest import (
    ManifestValidator,
    read_canonical_manifest,
    write_csv_atomic,
    write_manifest,
)
from indicscribe.data.split import assign_group_splits, validate_split_integrity

__all__ = [
    "GenericManifestAdapter",
    "ManifestValidator",
    "assign_group_splits",
    "read_canonical_manifest",
    "validate_split_integrity",
    "write_csv_atomic",
    "write_manifest",
]
