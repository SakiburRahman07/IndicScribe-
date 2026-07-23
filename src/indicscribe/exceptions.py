# SPDX-License-Identifier: Apache-2.0
"""Actionable package exceptions."""


class IndicScribeError(Exception):
    """Base exception for expected IndicScribe failures."""


class ConfigurationError(IndicScribeError):
    """Raised when a configuration cannot be resolved safely."""


class ManifestValidationError(IndicScribeError):
    """Raised when a canonical manifest is invalid."""


class SplitIntegrityError(IndicScribeError):
    """Raised when protected groups leak between partitions."""


class PartitionAccessError(IndicScribeError):
    """Raised when a pipeline stage attempts to read a forbidden split."""


class CalibrationError(IndicScribeError):
    """Raised when confidence calibration is unsafe or impossible."""


class OptionalDependencyError(IndicScribeError):
    """Raised when a selected feature needs an uninstalled extra."""


class CheckpointCompatibilityError(IndicScribeError):
    """Raised when checkpoint metadata does not match the runtime contract."""
