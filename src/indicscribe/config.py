# SPDX-License-Identifier: Apache-2.0
"""Strict, path-aware IndicScribe configuration."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from indicscribe.exceptions import ConfigurationError
from indicscribe.utils import hash_mapping


class StrictModel(BaseModel):
    """Base model that rejects misspelled or unknown fields."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Profile(str, Enum):
    """Execution safety profile."""

    DEMO = "demo"
    QUICK = "quick"
    PAPER = "paper"


class DataConfig(StrictModel):
    """Input manifest, adapter, and allowed roots."""

    adapter: str = "generic"
    input_path: Path | None = None
    data_roots: list[Path] = Field(default_factory=list)
    dataset_id: str = "synthetic_demo"
    dataset_version: str = "generated"
    source_uri: str | None = None
    license: str = "generated synthetic fixture"
    citation: str | None = None
    paper_grade: bool = False
    lock_official_splits: bool = True
    accepted_license: bool = False


class SplitConfig(StrictModel):
    """Four-way deterministic split policy."""

    train: float = 0.70
    validation: float = 0.10
    calibration: float = 0.10
    test: float = 0.10
    seed: int = 1729
    near_duplicate_hamming: int = 4
    require_group_identity: bool = False

    @model_validator(mode="after")
    def ratios_sum_to_one(self) -> SplitConfig:
        total = self.train + self.validation + self.calibration + self.test
        if abs(total - 1.0) > 1e-8:
            raise ValueError(f"Split ratios must sum to 1.0, got {total}")
        if min(self.train, self.validation, self.calibration, self.test) <= 0:
            raise ValueError("Every logical partition must have a positive target ratio")
        return self

    def ratios(self) -> dict[str, float]:
        """Return split targets in stable order."""
        return {
            "train": self.train,
            "validation": self.validation,
            "calibration": self.calibration,
            "test": self.test,
        }


class PreprocessingConfig(StrictModel):
    """Deterministic page preprocessing settings."""

    enabled: bool = True
    grayscale: bool = True
    illumination_correction: bool = True
    contrast_normalization: bool = True
    denoise: bool = True
    binarization: Literal["none", "otsu", "adaptive"] = "otsu"
    detect_page_boundary: bool = True
    deskew: bool = True
    perspective_correction: bool = False
    target_dpi: int | None = None
    target_height: int = 64
    max_width: int = 1024
    padding: int = 8


class LayoutConfig(StrictModel):
    """CPU baseline layout settings."""

    enabled: bool = True
    min_component_area: int = 12
    line_kernel_ratio: float = 0.025
    word_kernel_ratio: float = 0.008
    iou_thresholds: list[float] = Field(default_factory=lambda: [0.5, 0.75])


class ModelConfig(StrictModel):
    """Recognizer and script-classifier settings."""

    script_backend: str = "synthetic_template"
    recognizer_backend: str = "synthetic_template"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    precision: Literal["float32", "float16"] = "float32"
    tokenizer: Literal["codepoint", "grapheme"] = "grapheme"
    script_checkpoint: Path | None = None
    bengali_checkpoint: Path | None = None
    devanagari_checkpoint: Path | None = None
    joint_checkpoint: Path | None = None
    epochs: int = 3
    batch_size: int = 8
    learning_rate: float = 0.001
    beam_search: bool = False
    deterministic: bool = True


class CalibrationConfig(StrictModel):
    """Sequence correctness and script-confidence calibration."""

    method: Literal["logistic", "isotonic", "none"] = "logistic"
    correctness_event: Literal["exact", "cer_below"] = "exact"
    cer_threshold: float = 0.10
    minimum_samples: int = 6
    target_risk: float = 0.20
    target_coverage: float | None = None


class RouterConfig(StrictModel):
    """Transparent routing and abstention policy."""

    script_threshold: float = 0.70
    ambiguity_margin: float = 0.15
    abstain_threshold: float = 0.55
    quality_threshold: float = 0.10
    allow_multi_model: bool = True
    allow_joint: bool = True
    target_risk: float = 0.20


class OutputConfig(StrictModel):
    """Output and privacy-sensitive rendering settings."""

    root: Path = Path("outputs")
    overlays: bool = False
    gallery: bool = False
    max_gallery_size: int = 12
    hocr: bool = True
    searchable_pdf: bool = False
    bundle_zip: bool = True


class RobustnessConfig(StrictModel):
    """Controlled degradation benchmark settings."""

    enabled: bool = True
    degradations: list[str] = Field(
        default_factory=lambda: ["gaussian_blur", "noise", "rotation", "low_contrast"]
    )
    severities: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4])
    seed: int = 2718


class PostprocessingConfig(StrictModel):
    """Conservative immutable text post-processing."""

    whitespace_normalization: bool = False
    language_rescoring: bool = False
    ngram_order: int = Field(default=3, ge=1, le=6)
    minimum_log_gain: float = Field(default=0.0, ge=0.0)


class ReportConfig(StrictModel):
    """Report generation policy."""

    enabled: bool = True
    title: str = "IndicScribe evaluation report"
    include_qualitative_gallery: bool = False


class IndicScribeConfig(StrictModel):
    """Complete public configuration object."""

    schema_version: str = "1.0"
    profile: Profile = Profile.DEMO
    seed: int = 1729
    deterministic: bool = True
    data: DataConfig = Field(default_factory=DataConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    layout: LayoutConfig = Field(default_factory=LayoutConfig)
    models: ModelConfig = Field(default_factory=ModelConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    robustness: RobustnessConfig = Field(default_factory=RobustnessConfig)
    postprocessing: PostprocessingConfig = Field(default_factory=PostprocessingConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)
    config_path: Path | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def enforce_profile_contracts(self) -> IndicScribeConfig:
        if self.profile is Profile.PAPER:
            if not self.data.paper_grade:
                raise ValueError("paper profile requires data.paper_grade=true")
            if not self.data.accepted_license:
                raise ValueError("paper profile requires explicit data.accepted_license=true")
            if not self.split.require_group_identity:
                raise ValueError("paper profile requires split.require_group_identity=true")
            if self.models.script_backend.startswith("synthetic"):
                raise ValueError("Synthetic script backends are forbidden in paper profile")
            if self.models.recognizer_backend.startswith("synthetic"):
                raise ValueError("Synthetic recognizers are forbidden in paper profile")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> IndicScribeConfig:
        """Load strict YAML and resolve relative paths against its directory."""
        config_path = Path(path).expanduser().resolve()
        if not config_path.is_file():
            raise ConfigurationError(f"Configuration file does not exist: {config_path}")
        try:
            payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as error:
            raise ConfigurationError(f"Could not read YAML configuration: {error}") from error
        if not isinstance(payload, dict):
            raise ConfigurationError("Configuration root must be a mapping")
        try:
            config = cls.model_validate(payload)
        except Exception as error:
            raise ConfigurationError(str(error)) from error
        config.config_path = config_path
        config._resolve_paths(config_path.parent)
        return config

    def _resolve_paths(self, base: Path) -> None:
        def resolve(path: Path | None) -> Path | None:
            if path is None:
                return None
            return path.expanduser().resolve() if path.is_absolute() else (base / path).resolve()

        self.data.input_path = resolve(self.data.input_path)
        self.data.data_roots = [
            resolved for item in self.data.data_roots if (resolved := resolve(item)) is not None
        ]
        self.output.root = resolve(self.output.root) or (base / "outputs").resolve()
        self.models.bengali_checkpoint = resolve(self.models.bengali_checkpoint)
        self.models.devanagari_checkpoint = resolve(self.models.devanagari_checkpoint)
        self.models.joint_checkpoint = resolve(self.models.joint_checkpoint)
        self.models.script_checkpoint = resolve(self.models.script_checkpoint)

    def resolved_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible, fully resolved configuration."""
        return self.model_dump(mode="json", exclude={"config_path"})

    @property
    def config_hash(self) -> str:
        """Stable hash of the resolved configuration."""
        return hash_mapping(self.resolved_dict())
