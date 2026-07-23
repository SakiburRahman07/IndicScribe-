# SPDX-License-Identifier: Apache-2.0
"""Canonical schemas shared by pipeline stages and plugins."""

from __future__ import annotations

import math
import unicodedata
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SchemaModel(BaseModel):
    """Strict serializable schema base."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class SampleType(str, Enum):
    PAGE = "page"
    REGION = "region"
    LINE = "line"
    WORD = "word"
    CHARACTER = "character"


class ScriptLabel(str, Enum):
    BENGALI = "bengali"
    DEVANAGARI = "devanagari"
    LATIN = "latin"
    OTHER = "other"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class SplitName(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    CALIBRATION = "calibration"
    TEST = "test"
    UNASSIGNED = "unassigned"


class BBox(SchemaModel):
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @model_validator(mode="after")
    def validate_extent(self) -> BBox:
        values = (self.xmin, self.ymin, self.xmax, self.ymax)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Bounding-box coordinates must be finite")
        if self.xmin < 0 or self.ymin < 0:
            raise ValueError("Bounding-box minimum coordinates must be nonnegative")
        if self.xmax <= self.xmin or self.ymax <= self.ymin:
            raise ValueError("Bounding box must have positive width and height")
        return self

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    @property
    def area(self) -> float:
        return self.width * self.height


class CanonicalSample(SchemaModel):
    """One canonical page, region, line, word, or character record."""

    schema_version: str = "1.0"
    sample_id: str
    path: Path
    dataset_id: str
    sample_type: SampleType
    script: ScriptLabel
    parent_id: str | None = None
    page_id: str | None = None
    region_id: str | None = None
    line_id: str | None = None
    word_id: str | None = None
    writer_id: str | None = None
    source_document_id: str | None = None
    source_form_id: str | None = None
    split: SplitName = SplitName.UNASSIGNED
    transcription_raw: str | None = None
    transcription_nfc: str | None = None
    language: str | None = None
    bbox_xmin: float | None = None
    bbox_ymin: float | None = None
    bbox_xmax: float | None = None
    bbox_ymax: float | None = None
    polygon: list[tuple[float, float]] | None = None
    reading_order: int | None = None
    width: int | None = None
    height: int | None = None
    dpi: float | None = None
    capture_device: str | None = None
    capture_type: str | None = None
    quality_label: str | None = None
    source_uri: str | None = None
    source_version: str | None = None
    source_hash: str | None = None
    annotation_version: str | None = None
    license: str | None = None
    consent_scope: str | None = None
    notes: str | None = None
    sensitive: bool = False

    @field_validator("sample_id", "dataset_id")
    @classmethod
    def nonempty_identifier(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Identifiers must not be blank")
        return value

    @field_validator("transcription_raw", "transcription_nfc")
    @classmethod
    def valid_unicode(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value.encode("utf-8", errors="strict")
        if any(0xD800 <= ord(character) <= 0xDFFF for character in value):
            raise ValueError("Transcription contains an unpaired surrogate")
        return value

    @model_validator(mode="after")
    def normalize_and_validate_geometry(self) -> CanonicalSample:
        if self.transcription_raw is not None:
            expected = unicodedata.normalize("NFC", self.transcription_raw)
            if self.transcription_nfc is None:
                self.transcription_nfc = expected
            elif self.transcription_nfc != expected:
                raise ValueError("transcription_nfc does not equal NFC(transcription_raw)")
        coordinates = (self.bbox_xmin, self.bbox_ymin, self.bbox_xmax, self.bbox_ymax)
        if any(value is not None for value in coordinates):
            if any(value is None for value in coordinates):
                raise ValueError("All four bounding-box coordinates are required together")
            bbox = self.bbox
            if self.width is not None and bbox is not None and bbox.xmax > self.width:
                raise ValueError("Bounding box extends beyond image width")
            if self.height is not None and bbox is not None and bbox.ymax > self.height:
                raise ValueError("Bounding box extends beyond image height")
        if self.polygon is not None:
            if len(self.polygon) < 3:
                raise ValueError("A polygon requires at least three vertices")
            if any(x < 0 or y < 0 or not math.isfinite(x + y) for x, y in self.polygon):
                raise ValueError("Polygon coordinates must be finite and nonnegative")
        if self.sample_type is SampleType.PAGE and self.parent_id is not None:
            raise ValueError("A page sample cannot have a parent_id")
        if self.sample_type is not SampleType.PAGE and not (self.parent_id or self.page_id):
            raise ValueError("Derived samples require parent_id or page_id")
        return self

    @property
    def bbox(self) -> BBox | None:
        values = (self.bbox_xmin, self.bbox_ymin, self.bbox_xmax, self.bbox_ymax)
        if any(value is None for value in values):
            return None
        return BBox(xmin=values[0], ymin=values[1], xmax=values[2], ymax=values[3])  # type: ignore[arg-type]


class RawImportRecord(SchemaModel):
    """Lossless provenance record for one imported annotation."""

    raw_record_id: str
    dataset_id: str
    source_format: str
    source_file: Path
    row_locator: str
    payload_json: str
    source_hash: str


class DatasetCapability(SchemaModel):
    """Dataset-level provenance and claim constraints."""

    dataset_id: str
    version: str
    official_source: str | None = None
    license: str
    citation: str | None = None
    granularities: list[SampleType]
    ground_truth_types: list[str]
    writer_identity_available: bool
    official_splits_available: bool
    redistribution_permitted: bool
    permitted_claims: list[str]
    restrictions: list[str] = Field(default_factory=list)


class PluginMetadata(SchemaModel):
    """Machine-readable compatibility and provenance contract for a plugin."""

    plugin_api_version: str = "1.0"
    implementation_version: str
    supported_scripts: list[ScriptLabel]
    preprocessing_contract: dict[str, Any] = Field(default_factory=dict)
    dependency_requirements: list[str] = Field(default_factory=list)
    code_license: str
    checkpoint_source: str | None = None
    checkpoint_version: str | None = None
    checkpoint_license: str | None = None


class QualityMetrics(SchemaModel):
    blur: float
    contrast: float
    skew_degrees: float
    clipping: float
    foreground_ratio: float
    resolution: float
    illumination_variation: float
    composite: float


class GeometryTransform(SchemaModel):
    """Homogeneous original-to-processed and inverse matrices."""

    forward: list[list[float]]
    inverse: list[list[float]]
    original_size: tuple[int, int]
    processed_size: tuple[int, int]
    operations: list[dict[str, Any]]


class RegionPrediction(SchemaModel):
    sample_id: str
    parent_id: str | None = None
    sample_type: SampleType
    bbox: BBox
    polygon: list[tuple[float, float]] | None = None
    reading_order: int
    confidence: float = Field(ge=0.0, le=1.0)
    failure_reason: str | None = None


class ScriptPrediction(SchemaModel):
    sample_id: str
    probabilities: dict[ScriptLabel, float]
    predicted_script: ScriptLabel
    calibrated: bool

    @model_validator(mode="after")
    def validate_probabilities(self) -> ScriptPrediction:
        required = set(ScriptLabel)
        if set(self.probabilities) != required:
            raise ValueError("Script probabilities must contain every script class")
        if any(
            value < 0 or value > 1 or not math.isfinite(value)
            for value in self.probabilities.values()
        ):
            raise ValueError("Script probabilities must be finite values in [0, 1]")
        if abs(sum(self.probabilities.values()) - 1.0) > 1e-6:
            raise ValueError("Script probabilities must sum to one")
        return self


class RecognitionPrediction(SchemaModel):
    sample_id: str
    model_id: str
    supported_script: ScriptLabel | None = None
    hypothesis_raw: str
    hypothesis_nfc: str
    hypothesis_rescored: str | None = None
    sequence_score: float
    calibrated_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    token_scores: list[float] | None = None
    entropy: float | None = Field(default=None, ge=0.0)
    blank_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    recognizer_agreement: float | None = Field(default=None, ge=0.0, le=1.0)
    operation_log: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float | None = None


class RouteAction(str, Enum):
    SELECT_MODEL = "select_model"
    COMPARE_MODELS = "compare_models"
    ABSTAIN = "abstain"


class RouteOutcome(str, Enum):
    BENGALI_SELECTED = "bengali_selected"
    DEVANAGARI_SELECTED = "devanagari_selected"
    JOINT_SELECTED = "joint_selected"
    MULTI_MODEL_COMPARED = "multi_model_compared"
    MIXED_CONTENT = "mixed_content"
    UNSUPPORTED_SCRIPT = "unsupported_script"
    LOW_QUALITY = "low_quality"
    LOW_CONFIDENCE = "low_confidence"
    NO_MODEL = "no_model"
    ABSTAINED = "abstained"


class RoutingDecision(SchemaModel):
    sample_id: str
    action: RouteAction
    outcome: RouteOutcome
    candidate_models: list[str]
    selected_model: str | None
    selected_script: ScriptLabel | None
    confidence: float = Field(ge=0.0, le=1.0)
    reason_codes: list[str]
    threshold_version: str
    prediction: RecognitionPrediction | None = None


class ArtifactRecord(SchemaModel):
    relative_path: str
    sha256: str
    size_bytes: int
    stage: str


class CalibrationRecord(SchemaModel):
    method: str
    event: str
    feature_names: list[str]
    fitted_on_split: Literal["calibration"]
    threshold: float
    target_risk: float
    sample_count: int
    degenerate: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
