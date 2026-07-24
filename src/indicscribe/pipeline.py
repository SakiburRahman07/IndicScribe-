# SPDX-License-Identifier: Apache-2.0
"""End-to-end orchestration with immutable artifacts and split auditing."""

from __future__ import annotations

import json
import logging
import sys
import time
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, cast

import cv2
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix, log_loss, precision_recall_fscore_support

from indicscribe.calibration import (
    SequenceCorrectnessCalibrator,
    calibration_metrics,
    select_threshold,
)
from indicscribe.config import IndicScribeConfig, Profile
from indicscribe.data.adapters import (
    BanglaLekhaIsolatedAdapter,
    BanglaWritingAdapter,
    GenericManifestAdapter,
    IIITHWDevAdapter,
)
from indicscribe.data.manifest import (
    ManifestValidator,
    write_csv_atomic,
    write_frame_atomic,
    write_manifest,
)
from indicscribe.data.split import assign_group_splits
from indicscribe.data.usage import UsageLedger
from indicscribe.demo import generate_demo_dataset
from indicscribe.evaluation.metrics import (
    bbox_iou,
    layout_metrics,
    recognition_metrics,
    risk_coverage,
    routing_metrics,
    sequence_metrics,
)
from indicscribe.evaluation.statistics import (
    group_bootstrap_ci,
    holm_correction,
    paired_permutation_test,
)
from indicscribe.exceptions import (
    CalibrationError,
    CheckpointCompatibilityError,
    ConfigurationError,
    OptionalDependencyError,
)
from indicscribe.exporters import export_all
from indicscribe.layout import OpenCVWordSegmenter, crop_region
from indicscribe.plugins import DatasetAdapter, Recognizer, ScriptClassifier, load_entry_point
from indicscribe.postprocessing import (
    CharacterNgramLanguageRescorer,
    postprocess_prediction,
)
from indicscribe.preprocessing import ImagePreprocessor, map_bbox, perceptual_dhash
from indicscribe.privacy import load_or_create_key, pseudonymize
from indicscribe.provenance import utc_now, write_run_manifest
from indicscribe.recognition import SyntheticTemplateRecognizer
from indicscribe.recognition.crnn import CRNNConfig, CRNNCTCRecognizer
from indicscribe.reporting import create_report
from indicscribe.robustness import degrade
from indicscribe.routing import UncertaintyRouter
from indicscribe.schemas import (
    BBox,
    CanonicalSample,
    DatasetCapability,
    GeometryTransform,
    QualityMetrics,
    RawImportRecord,
    RecognitionPrediction,
    RouteAction,
    RoutingDecision,
    SampleType,
    ScriptLabel,
    ScriptPrediction,
    SplitName,
)
from indicscribe.script_id import SyntheticTemplateScriptClassifier
from indicscribe.script_id.cnn import TorchScriptClassifier
from indicscribe.unicode_utils import CTCTokenizer
from indicscribe.utils import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    hash_mapping,
    sha256_file,
)


@dataclass(frozen=True)
class PipelineResult:
    """Public result paths for one completed run."""

    run_dir: Path
    report_path: Path
    summary_path: Path
    manifest_path: Path
    bundle_path: Path | None
    status: str


class _CalibratedRecognizer:
    """Attach one calibration scale to predictions from a base recognizer."""

    def __init__(
        self,
        name: str,
        base: Any,
        calibrator: SequenceCorrectnessCalibrator | None,
        sample_info: dict[str, tuple[float, float]],
    ) -> None:
        self.name = name
        self.base = base
        self.calibrator = calibrator
        self.sample_info = sample_info
        self.recognizer_id = base.recognizer_id
        self.supported_scripts = base.supported_scripts
        self.preprocessing_contract = base.preprocessing_contract
        self.plugin_metadata = base.plugin_metadata
        self._prediction_cache: dict[str, RecognitionPrediction] = {}

    def fit(self, records: Any, validation: Any) -> dict[str, Any]:
        return cast(dict[str, Any], self.base.fit(records, validation))

    def predict_batch(
        self,
        images: Sequence[np.ndarray],
        sample_ids: Sequence[str],
    ) -> list[RecognitionPrediction]:
        if all(sample_id in self._prediction_cache for sample_id in sample_ids):
            return [self._prediction_cache[sample_id] for sample_id in sample_ids]
        predictions = self.base.predict_batch(images, sample_ids)
        updated: list[RecognitionPrediction] = []
        for prediction in predictions:
            script_probability, quality = self.sample_info.get(prediction.sample_id, (0.5, 0.5))
            feature = _calibration_feature(prediction, script_probability, quality)
            if self.calibrator is not None:
                confidence = float(self.calibrator.predict_proba(feature[None, :])[0])
            else:
                confidence = float(prediction.calibrated_confidence or 0.0)
            calibrated = prediction.model_copy(update={"calibrated_confidence": confidence})
            updated.append(calibrated)
            self._prediction_cache[prediction.sample_id] = calibrated
        return updated

    def prime_cache(
        self,
        images: Sequence[np.ndarray],
        sample_ids: Sequence[str],
    ) -> None:
        """Populate calibrated predictions in bounded backend batches."""
        self.predict_batch(images, sample_ids)

    def save_checkpoint(self, path: Path) -> None:
        self.base.save_checkpoint(path)

    def load_checkpoint(self, path: Path) -> None:
        self.base.load_checkpoint(path)

    def tokenizer_metadata(self) -> dict[str, Any]:
        return cast(dict[str, Any], self.base.tokenizer_metadata())

    def device_metadata(self) -> dict[str, Any]:
        return cast(dict[str, Any], self.base.device_metadata())


class IndicScribePipeline:
    """Run IndicScribe stages with immutable outputs and access controls."""

    STAGES: ClassVar[list[str]] = [
        "ingest",
        "validate",
        "split",
        "preprocess",
        "train-script",
        "train-recognizer",
        "calibrate",
        "infer",
        "evaluate",
        "robustness",
        "report",
    ]
    STAGE_INPUTS: ClassVar[dict[str, tuple[str, ...]]] = {
        "ingest": (),
        "validate": ("raw_import.parquet",),
        "split": ("raw_import.parquet", "manifest_validation.json"),
        "preprocess": ("canonical_manifest.parquet",),
        "train-script": ("canonical_manifest.parquet", "preprocessing_index.parquet"),
        "train-recognizer": ("canonical_manifest.parquet", "preprocessing_index.parquet"),
        "calibrate": (
            "canonical_manifest.parquet",
            "script_predictions.csv",
            "checkpoints/bengali_recognizer.npz",
            "checkpoints/devanagari_recognizer.npz",
        ),
        "infer": ("calibration_metrics.json", "script_predictions.csv"),
        "evaluate": ("ocr_predictions.jsonl", "layout_predictions.jsonl"),
        "robustness": ("ocr_predictions.jsonl", "calibration_metrics.json"),
        "report": ("recognition_metrics.json", "routing_metrics.json", "robustness_metrics.json"),
    }

    def __init__(
        self,
        config: IndicScribeConfig,
        *,
        console_progress: bool = False,
    ) -> None:
        self.config = config
        self.console_progress = console_progress
        self.project_root = (
            config.config_path.parent.parent
            if config.config_path is not None and config.config_path.parent.name == "configs"
            else Path.cwd().resolve()
        )
        self.usage = UsageLedger()
        self.warnings: list[str] = []
        self.missing_experiments = [
            "BanglaWriting real-data experiment: NOT RUN (licensed local data not supplied).",
            "IIIT-HW-Dev real-data experiment: NOT RUN (licensed local data not supplied).",
            "Paper-grade multi-seed statistical comparisons: NOT RUN.",
        ]
        self._resume_dir: Path | None = None
        self._logger: logging.Logger | None = None
        self._run_dir: Path | None = None
        self._run_wall_start: float | None = None
        self._current_stage: str | None = None
        self._stage_wall_start: dict[str, float] = {}
        self._progress_buckets: dict[str, int] = {}

    def run(
        self,
        *,
        command: list[str] | None = None,
        through_stage: str | None = None,
    ) -> PipelineResult:
        """Execute the full pipeline or all dependencies through one stage."""
        if through_stage is not None and through_stage not in self.STAGES:
            raise ConfigurationError(f"Unknown stage {through_stage!r}")
        started = utc_now()
        wall_start = time.perf_counter()
        run_dir = self._prepare_run_dir()
        self._run_dir = run_dir
        self._run_wall_start = wall_start
        logger = self._configure_logging(run_dir)
        logger.info(
            "RUN START | profile=%s | config=%s | seed=%d | device=%s | output=%s",
            self.config.profile.value,
            self.config.config_hash[:12],
            self.config.seed,
            self._runtime_device_summary(),
            run_dir,
        )
        self._write_resolved_config(run_dir)
        self._start_stage("ingest")
        if self.config.profile is Profile.DEMO:
            raw_records, records, capability = generate_demo_dataset(
                run_dir / "synthetic_source",
                seed=self.config.seed,
            )
            validation_roots = [run_dir / "synthetic_source"]
        else:
            raw_records, records, capability = self._ingest_configured_data()
            dataset_name = capability.dataset_id.lower()
            if "banglawriting" in dataset_name:
                self.missing_experiments = [
                    item for item in self.missing_experiments if "BanglaWriting" not in item
                ]
            if "iiit" in dataset_name:
                self.missing_experiments = [
                    item for item in self.missing_experiments if "IIIT-HW-Dev" not in item
                ]
            configured_input = self.config.data.input_path
            fallback_roots: list[Path] = []
            if configured_input is not None:
                fallback_roots = [
                    configured_input.parent if configured_input.is_file() else configured_input
                ]
            validation_roots = self.config.data.data_roots or fallback_roots
        self._write_raw_import(raw_records, run_dir / "raw_import.parquet")
        logger.info(
            "Dataset summary | dataset=%s | records=%d | granularities=%s",
            capability.dataset_id,
            len(records),
            ",".join(item.value for item in capability.granularities),
        )
        self._write_stage(run_dir, "ingest", ["raw_import.parquet"], {"records": len(records)})
        if through_stage == "ingest":
            return self._partial_result(run_dir, through_stage)
        self._start_stage("validate")
        validator = ManifestValidator([root for root in validation_roots if root is not None])
        validation = validator.validate_or_raise(records, run_dir / "manifest_validation.json")
        if validation["warnings"]:
            logger.warning("Validation completed with %d warning(s)", len(validation["warnings"]))
        if self.config.profile is Profile.PAPER and validation["warnings"]:
            first = validation["warnings"][0]
            raise ConfigurationError(
                f"Paper profile refuses validation warning {first['code']}: {first['message']}"
            )
        self._write_stage(run_dir, "validate", ["manifest_validation.json"], validation)
        if through_stage == "validate":
            return self._partial_result(run_dir, through_stage)
        self._start_stage("split")
        hashes = self._page_hashes(records)
        split_result = assign_group_splits(
            records,
            self.config.split,
            lock_existing=True,
            perceptual_hashes=hashes,
        )
        records = split_result.records
        logger.info("Partition counts | %s", self._format_counts(split_result.report["actual_counts"]))
        if self.config.profile is Profile.PAPER:
            empty_partitions = [
                name for name, count in split_result.report["actual_counts"].items() if count == 0
            ]
            if empty_partitions:
                raise ConfigurationError(
                    "Paper profile requires nonempty train/validation/calibration/test "
                    f"partitions; empty: {empty_partitions}"
                )
        write_manifest(records, run_dir / "canonical_manifest.parquet")
        write_csv_atomic(
            pd.DataFrame(split_result.assignment_rows),
            run_dir / "split_assignment.csv",
        )
        atomic_write_json(run_dir / "split_integrity.json", split_result.report)
        atomic_write_json(run_dir / "dataset_catalog.json", [capability.model_dump(mode="json")])
        self._write_stage(
            run_dir,
            "split",
            ["canonical_manifest.parquet", "split_assignment.csv", "split_integrity.json"],
            split_result.report,
        )
        if through_stage == "split":
            return self._partial_result(run_dir, through_stage)

        self._start_stage("preprocess")
        preprocessing_index = run_dir / "preprocessing_index.parquet"
        if self._resume_dir is not None and preprocessing_index.is_file():
            logger.info("Resume | loading completed preprocessing cache from %s", run_dir)
            images, qualities, transforms, preprocessing_rows = (
                self._load_preprocessed_cache(records, preprocessing_index)
            )
        else:
            images, qualities, transforms, preprocessing_rows = self._preprocess(records, run_dir)
        write_frame_atomic(
            pd.DataFrame(preprocessing_rows), run_dir / "preprocessing_index.parquet"
        )
        self._write_stage(
            run_dir,
            "preprocess",
            ["preprocessing_index.parquet"],
            {"processed_samples": len(images)},
        )
        if through_stage == "preprocess":
            return self._partial_result(run_dir, through_stage)

        self._start_stage("train-script", detail="layout analysis and script classifier")
        layout_predictions, layout_summary, predicted_boxes = self._analyze_layout(
            records,
            images,
            transforms,
            run_dir,
        )
        self._write_jsonl(run_dir / "layout_predictions.jsonl", layout_predictions)
        atomic_write_json(run_dir / "layout_metrics.json", layout_summary)

        word_records = [record for record in records if record.sample_type is SampleType.WORD]
        script_classifier = self._train_script_classifier(word_records, images, run_dir)
        raw_script_predictions = script_classifier.predict_batch(
            [images[record.sample_id] for record in word_records],
            [record.sample_id for record in word_records],
        )
        script_predictions, temperature = self._calibrate_script_probabilities(
            raw_script_predictions,
            word_records,
        )
        script_by_id = {prediction.sample_id: prediction for prediction in script_predictions}
        self._write_script_predictions(run_dir, script_predictions, word_records)
        script_summary = self._script_metrics(script_predictions, word_records)
        atomic_write_json(run_dir / "script_metrics.json", script_summary)
        self._write_stage(
            run_dir,
            "train-script",
            [
                "script_predictions.csv",
                "script_metrics.json",
                (
                    "checkpoints/script_classifier.npz"
                    if self.config.profile is Profile.DEMO
                    else "checkpoints/script_classifier.pt"
                ),
            ],
            {
                "temperature": temperature,
                "plugin": script_classifier.plugin_metadata.model_dump(mode="json"),
            },
        )
        if through_stage == "train-script":
            return self._partial_result(run_dir, through_stage)

        self._start_stage("train-recognizer")
        recognizers, recognizer_metadata = self._train_recognizers(
            word_records,
            images,
            run_dir,
        )
        self._write_stage(
            run_dir,
            "train-recognizer",
            [
                str(model_metadata["checkpoint"])
                for model_metadata in recognizer_metadata.values()
                if model_metadata.get("checkpoint")
            ],
            recognizer_metadata,
        )
        if through_stage == "train-recognizer":
            return self._partial_result(run_dir, through_stage)

        self._start_stage("calibrate")
        calibrator, calibration_summary, sample_info, threshold = self._fit_calibration(
            word_records,
            images,
            qualities,
            script_by_id,
            recognizers,
        )
        atomic_write_json(run_dir / "calibration_metrics.json", calibration_summary)
        logger.info(
            "Calibration summary | method=%s | threshold=%.4f | fallback=%s",
            calibration_summary.get("method", "unknown"),
            threshold,
            calibration_summary.get("fallback", False),
        )
        self._write_stage(
            run_dir,
            "calibrate",
            ["calibration_metrics.json"],
            {
                "threshold": threshold,
                "calibrator": calibrator.metadata() if calibrator else {"fitted": False},
            },
        )
        if through_stage == "calibrate":
            return self._partial_result(run_dir, through_stage)

        self._start_stage("infer")
        wrapped = {
            name: _CalibratedRecognizer(name, recognizer, calibrator, sample_info)
            for name, recognizer in recognizers.items()
        }
        router_config = self.config.router.model_copy(update={"abstain_threshold": threshold})
        threshold_version = hash_mapping(
            {
                "router": router_config.model_dump(mode="json"),
                "calibration": calibration_summary,
            }
        )
        atomic_write_json(
            run_dir / "model_metadata.json",
            {
                "script_classifier": script_classifier.plugin_metadata.model_dump(mode="json"),
                "recognizers": recognizer_metadata,
                "calibrator": (
                    calibrator.metadata()
                    if calibrator is not None
                    else {"fitted": False, "method": calibration_summary["method"]}
                ),
                "routing_threshold_version": threshold_version,
                "routing_threshold": threshold,
            },
        )
        router = UncertaintyRouter(
            router_config,
            wrapped,
            threshold_version=threshold_version,
        )
        language_rescorer: CharacterNgramLanguageRescorer | None = None
        if self.config.postprocessing.language_rescoring:
            permitted_text = [
                record.transcription_nfc
                for record in word_records
                if record.split is SplitName.TRAIN and record.transcription_nfc
            ]
            permitted_records = [
                record
                for record in word_records
                if record.split is SplitName.TRAIN and record.transcription_nfc
            ]
            self.usage.require(
                permitted_records,
                stage="postprocess",
                purpose="fit local character language rescorer",
                allowed={SplitName.TRAIN},
            )
            language_rescorer = CharacterNgramLanguageRescorer(
                self.config.postprocessing.ngram_order,
                minimum_log_gain=self.config.postprocessing.minimum_log_gain,
            )
            language_rescorer.fit([str(text) for text in permitted_text])
        test_words = [record for record in word_records if record.split is SplitName.TEST]
        self.usage.require(
            test_words,
            stage="infer",
            purpose="one final evaluation after thresholds were frozen",
            allowed={SplitName.TEST},
        )
        for record in test_words:
            sample_info[record.sample_id] = (
                _relevant_script_probability(
                    script_by_id[record.sample_id],
                    record.script,
                ),
                qualities[record.sample_id].composite,
            )
        if len(wrapped) == 1 and test_words:
            only_name, only_recognizer = next(iter(wrapped.items()))
            logger.info(
                "Inference optimization | precomputing %d predictions with %s",
                len(test_words),
                only_name,
            )
            only_recognizer.prime_cache(
                [images[record.sample_id] for record in test_words],
                [record.sample_id for record in test_words],
            )
        decisions: list[RoutingDecision] = []
        self._progress("infer", "routing and OCR", 0, len(test_words))
        for index, record in enumerate(test_words, start=1):
            decision = router.route(
                images[record.sample_id],
                script_by_id[record.sample_id],
                qualities[record.sample_id],
            )
            if decision.prediction:
                prediction = postprocess_prediction(
                    decision.prediction,
                    whitespace=self.config.postprocessing.whitespace_normalization,
                )
                if language_rescorer is not None and len(decision.candidate_models) > 1:
                    alternatives = [
                        wrapped[name]
                        .predict_batch(
                            [images[record.sample_id]],
                            [record.sample_id],
                        )[0]
                        .hypothesis_nfc
                        for name in decision.candidate_models
                        if name in wrapped
                    ]
                    ordered = [
                        prediction.hypothesis_nfc,
                        *[
                            hypothesis
                            for hypothesis in alternatives
                            if hypothesis != prediction.hypothesis_nfc
                        ],
                    ]
                    rescored, gain = language_rescorer.rescore(ordered)
                    if rescored != prediction.hypothesis_nfc:
                        prediction = prediction.model_copy(
                            update={
                                "hypothesis_rescored": rescored,
                                "operation_log": [
                                    *prediction.operation_log,
                                    {
                                        "operation": "character_ngram_rescore",
                                        "before": prediction.hypothesis_nfc,
                                        "after": rescored,
                                        "normalized_log_gain": gain,
                                        "fitted_on_split": "train",
                                    },
                                ],
                            }
                        )
                decision = decision.model_copy(update={"prediction": prediction})
            decisions.append(decision)
            self._progress("infer", "routing and OCR", index, len(test_words))
        self._write_routing(run_dir, decisions)
        self._write_ocr_predictions(run_dir, decisions, test_words)
        self._write_stage(
            run_dir,
            "infer",
            ["routing_decisions.csv", "ocr_predictions.jsonl", "model_metadata.json"],
            {"test_samples": len(test_words)},
        )
        if through_stage == "infer":
            return self._partial_result(run_dir, through_stage)

        self._start_stage("evaluate")
        recognition_rows = self._per_sample_recognition_rows(decisions, test_words)
        recognition_summary = recognition_metrics(recognition_rows)
        atomic_write_json(run_dir / "recognition_metrics.json", recognition_summary)
        routing_summary = routing_metrics(decisions, test_words)
        selective = risk_coverage(
            [decision.confidence for decision in decisions],
            [
                sequence_metrics(
                    record.transcription_nfc or "",
                    (decision.prediction.hypothesis_nfc if decision.prediction else ""),
                    mode="grapheme",
                )["error_rate"]
                if record.transcription_nfc is not None
                else 1.0
                for decision, record in zip(decisions, test_words, strict=True)
            ],
        )
        atomic_write_json(run_dir / "routing_metrics.json", routing_summary)
        atomic_write_json(run_dir / "selective_metrics.json", selective)
        key, warning = load_or_create_key(run_dir)
        if warning:
            self.warnings.append(warning)
        error_rows, attribution_summary = self._error_attribution(
            test_words,
            images,
            qualities,
            script_classifier,
            script_by_id,
            recognizers,
            wrapped,
            router,
            predicted_boxes,
            sample_info,
        )
        error_record_by_id = {record.sample_id: record for record in test_words}
        for row in error_rows:
            raw_sample_id = str(row["sample_id"])
            record = error_record_by_id[raw_sample_id]
            row["sample_id"] = pseudonymize(raw_sample_id, key, prefix="sample")
            row["group_id"] = pseudonymize(
                record.writer_id or record.source_document_id or record.page_id or raw_sample_id,
                key,
                prefix="group",
            )
        write_csv_atomic(pd.DataFrame(error_rows), run_dir / "error_attribution.csv")
        statistical_analysis = self._statistical_analysis(error_rows)
        atomic_write_json(
            run_dir / "statistical_analysis.json",
            statistical_analysis,
        )
        per_sample = self._privacy_safe_rows(
            recognition_rows,
            test_words,
            decisions,
            key,
        )
        write_frame_atomic(pd.DataFrame(per_sample), run_dir / "per_sample_metrics.parquet")
        atomic_write_json(run_dir / "partition_access_ledger.json", self.usage.events())
        self._write_stage(
            run_dir,
            "evaluate",
            [
                "recognition_metrics.json",
                "routing_metrics.json",
                "selective_metrics.json",
                "layout_metrics.json",
                "per_sample_metrics.parquet",
                "error_attribution.csv",
                "statistical_analysis.json",
                "partition_access_ledger.json",
            ],
            {
                "recognition": recognition_summary,
                "routing": routing_summary,
                "selective": selective,
            },
        )
        if through_stage == "evaluate":
            return self._partial_result(run_dir, through_stage)

        self._start_stage("robustness")
        robustness_rows = self._robustness(
            test_words,
            images,
            qualities,
            script_classifier,
            router,
            sample_info,
        )
        write_csv_atomic(
            pd.DataFrame(robustness_rows),
            run_dir / "robustness_metrics.csv",
        )
        atomic_write_json(run_dir / "robustness_metrics.json", robustness_rows)
        self._write_stage(
            run_dir,
            "robustness",
            ["robustness_metrics.csv", "robustness_metrics.json"],
            {"rows": len(robustness_rows)},
        )
        if through_stage == "robustness":
            return self._partial_result(run_dir, through_stage)

        self._start_stage("report", detail="exports, report, provenance, and bundle")
        export_samples = [
            record
            for record in records
            if record.split is SplitName.TEST
            and record.sample_type in {SampleType.PAGE, SampleType.LINE, SampleType.WORD}
        ]
        export_paths = export_all(
            decisions,
            export_samples,
            run_dir / "exports",
            include_hocr=self.config.output.hocr,
            include_searchable_pdf=self.config.output.searchable_pdf,
        )
        hierarchical_jsonl = next(
            (path for path in export_paths if path.name == "predictions.jsonl"),
            None,
        )
        if hierarchical_jsonl is not None:
            atomic_write_bytes(
                run_dir / "predictions.jsonl",
                hierarchical_jsonl.read_bytes(),
            )
        if self.config.output.overlays:
            self._write_overlays(
                run_dir,
                records,
                predicted_boxes,
            )
        elapsed = time.perf_counter() - wall_start
        latencies = [
            decision.prediction.latency_ms
            for decision in decisions
            if decision.prediction and decision.prediction.latency_ms is not None
        ]
        efficiency = {
            "wall_time_seconds": elapsed,
            "inference_latency_ms_mean": float(np.mean(latencies)) if latencies else None,
            "inference_latency_ms_p95": float(np.percentile(latencies, 95)) if latencies else None,
            "throughput_samples_per_second": len(decisions) / max(elapsed, 1e-9),
            "device": "cpu",
            "model_parameters": 0,
            "checkpoint_bytes": sum(
                path.stat().st_size
                for path in (run_dir / "checkpoints").glob("*")
                if path.is_file()
            ),
            "note": "Template models are demo-only; CRNN efficiency is measured in ML tests or real runs.",
        }
        atomic_write_json(run_dir / "efficiency_metrics.json", efficiency)
        report_path, summary_path = create_report(
            run_dir,
            title=self.config.report.title,
            datasets=[capability.model_dump(mode="json")],
            split=split_result.report,
            recognition=recognition_summary,
            routing=routing_summary,
            script_metrics=script_summary,
            calibration=calibration_summary,
            selective=selective,
            layout=layout_summary,
            robustness_rows=robustness_rows,
            attribution_summary=attribution_summary,
            statistical_analysis=statistical_analysis,
            efficiency=efficiency,
            config_hash=self.config.config_hash,
            seed=self.config.seed,
            command=command or ["indicscribe", "run"],
            missing_experiments=self.missing_experiments,
            profile=self.config.profile.value,
        )
        ended = utc_now()
        manifest_path = write_run_manifest(
            run_dir,
            project_root=self.project_root,
            command=command or ["indicscribe", "run"],
            start_time=started,
            end_time=ended,
            config=self.config.resolved_dict(),
            config_hash=self.config.config_hash,
            seed=self.config.seed,
            deterministic=self.config.deterministic,
            datasets=[capability.model_dump(mode="json")],
            usage_ledger=self.usage.events(),
            warnings=self.warnings,
            missing_experiments=self.missing_experiments,
        )
        self._write_stage(
            run_dir,
            "report",
            ["report.html", "report_summary.json", "run_manifest.json"],
            {"status": "complete"},
        )
        bundle_path = self._bundle(run_dir) if self.config.output.bundle_zip else None
        total_elapsed = time.perf_counter() - wall_start
        logger.info(
            "RUN COMPLETE | elapsed=%s | report=%s | bundle=%s",
            self._format_duration(total_elapsed),
            report_path,
            bundle_path or "disabled",
        )
        return PipelineResult(
            run_dir=run_dir,
            report_path=report_path,
            summary_path=summary_path,
            manifest_path=manifest_path,
            bundle_path=bundle_path,
            status="complete",
        )

    def resume(
        self,
        run_dir: str | Path,
        *,
        command: list[str] | None = None,
    ) -> PipelineResult:
        """Return a completed hash-compatible run or resume an interrupted one."""
        candidate = Path(run_dir).resolve()
        resolved_path = candidate / "resolved_config.yaml"
        if not resolved_path.is_file():
            raise ConfigurationError(f"Cannot resume without {resolved_path}")
        payload = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
        if hash_mapping(payload) != self.config.config_hash:
            raise ConfigurationError("Resume refused: resolved configuration hash does not match")
        for stage in self.STAGES:
            manifest_path = candidate / ".stages" / f"{stage}.json"
            if not manifest_path.is_file():
                break
            stage_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if stage_manifest.get("configuration_hash") != self.config.config_hash:
                raise ConfigurationError(
                    f"Resume refused: stage {stage!r} configuration hash differs"
                )
            for category in ("input_hashes", "artifact_hashes"):
                hashes = stage_manifest.get(category, {})
                if not isinstance(hashes, dict):
                    raise ConfigurationError(
                        f"Resume refused: stage {stage!r} has an invalid {category}"
                    )
                for relative, expected in hashes.items():
                    if category == "input_hashes" and relative == "configured_input":
                        artifact = self.config.data.input_path
                        if artifact is None:
                            raise ConfigurationError(
                                "Resume refused: configured input is no longer available"
                            )
                    else:
                        artifact = candidate / str(relative)
                    if not artifact.is_file() or sha256_file(artifact) != expected:
                        raise ConfigurationError(
                            f"Resume refused: stage {stage!r} {category} changed at {relative}"
                        )
        if (candidate / "run_manifest.json").is_file() and (candidate / "report.html").is_file():
            bundle = candidate.with_suffix(".zip")
            return PipelineResult(
                run_dir=candidate,
                report_path=candidate / "report.html",
                summary_path=candidate / "report_summary.json",
                manifest_path=candidate / "run_manifest.json",
                bundle_path=bundle if bundle.is_file() else None,
                status="complete",
            )
        self._resume_dir = candidate
        return self.run(command=command)

    def _ingest_configured_data(
        self,
    ) -> tuple[list[RawImportRecord], list[CanonicalSample], DatasetCapability]:
        """Load one local dataset through a built-in or entry-point adapter."""
        adapters = {
            "generic": GenericManifestAdapter,
            "banglawriting": BanglaWritingAdapter,
            "iiit_hw_dev": IIITHWDevAdapter,
            "banglalekha_isolated": BanglaLekhaIsolatedAdapter,
        }
        adapter_type = adapters.get(self.config.data.adapter)
        if adapter_type is None:
            try:
                adapter_type = load_entry_point(
                    "indicscribe.dataset_adapters",
                    self.config.data.adapter,
                )
            except LookupError as error:
                raise ConfigurationError(
                    f"Unknown dataset adapter {self.config.data.adapter!r}; "
                    "install a plugin registered in indicscribe.dataset_adapters"
                ) from error
        adapter = adapter_type(self.config.data)
        if not isinstance(adapter, DatasetAdapter):
            raise ConfigurationError(
                f"Adapter {self.config.data.adapter!r} does not implement DatasetAdapter"
            )
        return adapter.ingest()

    def _model_device(self) -> str:
        requested = self.config.models.device
        if requested != "auto":
            return requested
        try:
            import torch
        except ImportError as error:
            raise OptionalDependencyError(
                "Neural backends require the ml extra: pip install 'indicscribe[ml]'"
            ) from error
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _runtime_device_summary(self) -> str:
        if (
            self.config.models.script_backend == "synthetic_template"
            and self.config.models.recognizer_backend == "synthetic_template"
        ):
            return "cpu (synthetic template backends)"
        try:
            return self._model_device()
        except OptionalDependencyError:
            return "unavailable (install the ml extra)"

    def _tokenizer_from_checkpoint(self, path: Path) -> CTCTokenizer:
        metadata_path = path.with_suffix(path.suffix + ".json")
        if not metadata_path.is_file():
            raise CheckpointCompatibilityError(f"Checkpoint metadata is missing: {metadata_path}")
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        tokenizer = payload.get("tokenizer")
        if not isinstance(tokenizer, dict):
            raise CheckpointCompatibilityError("Checkpoint tokenizer metadata is missing")
        if tokenizer.get("mode") != self.config.models.tokenizer:
            raise CheckpointCompatibilityError(
                "Checkpoint tokenizer mode differs from models.tokenizer"
            )
        return CTCTokenizer(
            tokens=tuple(str(token) for token in tokenizer.get("tokens", [])),
            mode=self.config.models.tokenizer,
            blank_token=str(tokenizer.get("blank_token", "<blank>")),
            unknown_token=str(tokenizer.get("unknown_token", "<unk>")),
        )

    def _prepare_run_dir(self) -> Path:
        if self._resume_dir is not None:
            self._resume_dir.mkdir(parents=True, exist_ok=True)
            return self._resume_dir
        root = self.config.output.root.resolve()
        root.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        stem = f"{self.config.profile.value}-{timestamp}-{self.config.config_hash[:8]}"
        candidate = root / stem
        suffix = 1
        while candidate.exists():
            candidate = root / f"{stem}-{suffix}"
            suffix += 1
        candidate.mkdir(parents=False)
        return candidate

    def _configure_logging(self, run_dir: Path) -> logging.Logger:
        logger = logging.getLogger(f"indicscribe.{id(self)}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        file_handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        )
        logger.addHandler(file_handler)
        if self.console_progress:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(
                logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
            )
            logger.addHandler(console_handler)
        logger.propagate = False
        self._logger = logger
        return logger

    @staticmethod
    def _format_duration(seconds: float) -> str:
        if seconds < 60:
            return f"{seconds:.1f}s"
        minutes, remainder = divmod(seconds, 60)
        if minutes < 60:
            return f"{int(minutes)}m {remainder:.0f}s"
        hours, minutes = divmod(minutes, 60)
        return f"{int(hours)}h {int(minutes)}m"

    @staticmethod
    def _format_counts(counts: dict[str, Any]) -> str:
        return " | ".join(f"{name}={counts[name]}" for name in sorted(counts))

    def _start_stage(self, stage: str, *, detail: str | None = None) -> None:
        if self._logger is None:
            return
        self._current_stage = stage
        self._stage_wall_start[stage] = time.perf_counter()
        position = self.STAGES.index(stage) + 1
        suffix = f" | {detail}" if detail else ""
        self._logger.info(
            "[%02d/%02d] START %s%s",
            position,
            len(self.STAGES),
            stage,
            suffix,
        )

    def _progress(
        self,
        stage: str,
        activity: str,
        completed: int,
        total: int,
    ) -> None:
        if self._logger is None:
            return
        if total <= 0:
            key = f"{stage}:{activity}"
            if key not in self._progress_buckets:
                self._progress_buckets[key] = 10
                self._logger.info("%s | %s | no items", stage, activity)
            return
        completed = min(max(completed, 0), total)
        bucket = min(10, (completed * 10) // total)
        key = f"{stage}:{activity}"
        previous = self._progress_buckets.get(key, -1)
        if bucket <= previous and completed != total:
            return
        self._progress_buckets[key] = bucket
        self._logger.info(
            "%s | %s | %3d%% (%d/%d)",
            stage,
            activity,
            round(completed * 100 / total),
            completed,
            total,
        )

    def _training_progress(self, model: str, event: str, values: dict[str, Any]) -> None:
        if self._logger is None:
            return
        if event == "predict_batch":
            self._progress(
                self._current_stage or "inference",
                f"{model} prediction batches",
                int(values["completed"]),
                int(values["total"]),
            )
            return
        if event == "batch":
            epoch = int(values["epoch"])
            epochs = int(values["epochs"])
            completed = int(values["completed"])
            total = int(values["total"])
            self._progress(
                self._current_stage or "training",
                f"{model} epoch {epoch}/{epochs} batches",
                completed,
                total,
            )
            return
        if event == "epoch":
            parts = [
                f"epoch={int(values['epoch'])}/{int(values['epochs'])}",
                f"loss={float(values['training_loss']):.6f}",
            ]
            if values.get("validation_grapheme_cer") is not None:
                parts.append(
                    f"validation_grapheme_cer={float(values['validation_grapheme_cer']):.6f}"
                )
            if values.get("best_validation_grapheme_cer") is not None:
                parts.append(
                    "best_validation_grapheme_cer="
                    f"{float(values['best_validation_grapheme_cer']):.6f}"
                )
            parts.append(f"learning_rate={float(values['learning_rate']):.6g}")
            self._logger.info("%s | %s", model, " | ".join(parts))
            return
        if event == "early_stop":
            self._logger.info(
                "%s | early stopping after epoch %d | patience=%d",
                model,
                int(values["epoch"]),
                int(values["patience"]),
            )

    def log_failure(self, error: BaseException) -> None:
        """Write one privacy-safe terminal failure message to console and run log."""
        if self._logger is None:
            return
        elapsed = (
            time.perf_counter() - self._run_wall_start
            if self._run_wall_start is not None
            else 0.0
        )
        self._logger.error(
            "RUN FAILED | stage=%s | elapsed=%s | error=%s | log=%s",
            self._current_stage or "startup",
            self._format_duration(elapsed),
            type(error).__name__,
            (self._run_dir / "run.log") if self._run_dir is not None else "unavailable",
        )

    def _write_resolved_config(self, run_dir: Path) -> None:
        atomic_write_text(
            run_dir / "resolved_config.yaml",
            yaml.safe_dump(
                self.config.resolved_dict(),
                allow_unicode=True,
                sort_keys=True,
            ),
        )

    def _write_raw_import(self, records: list[Any], path: Path) -> None:
        rows = [record.model_dump(mode="json") for record in records]
        write_frame_atomic(pd.DataFrame(rows), path)

    def _page_hashes(self, records: list[CanonicalSample]) -> dict[str, int]:
        hashes: dict[str, int] = {}
        for record in records:
            if record.sample_type is not SampleType.PAGE:
                continue
            image = cv2.imread(str(record.path), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                # A 256-bit dHash avoids treating pages with the same template
                # but different handwriting as duplicates. The configured
                # Hamming threshold remains intentionally conservative.
                hashes[record.sample_id] = perceptual_dhash(image, hash_size=16)
        return hashes

    def _preprocess(
        self,
        records: list[CanonicalSample],
        run_dir: Path,
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, QualityMetrics],
        dict[str, Any],
        list[dict[str, Any]],
    ]:
        preprocessor = ImagePreprocessor(self.config.preprocessing)
        images: dict[str, np.ndarray] = {}
        qualities: dict[str, QualityMetrics] = {}
        transforms: dict[str, Any] = {}
        rows: list[dict[str, Any]] = []
        cache_dir = run_dir / "cache" / "preprocessed"
        eligible = [
            record
            for record in records
            if record.sample_type in {SampleType.PAGE, SampleType.WORD}
        ]
        cached_source_path: Path | None = None
        cached_source: np.ndarray | None = None
        self._progress("preprocess", "images", 0, len(eligible))
        for index, record in enumerate(eligible, start=1):
            if record.path != cached_source_path:
                cached_source = cv2.imread(str(record.path), cv2.IMREAD_GRAYSCALE)
                if cached_source is None:
                    raise ValueError(f"Could not decode {record.path}")
                cached_source_path = record.path
            assert cached_source is not None
            source = cached_source
            if record.sample_type is SampleType.WORD and record.bbox is not None:
                source = crop_region(source, record.bbox, padding=3)
            processed = preprocessor.process_array(source)
            images[record.sample_id] = processed.image
            qualities[record.sample_id] = processed.quality
            transforms[record.sample_id] = processed.transform
            output_path = cache_dir / f"{_safe_id(record.sample_id)}.png"
            success, payload = cv2.imencode(".png", processed.image)
            if not success:
                raise OSError("OpenCV PNG encoding failed")
            atomic_write_bytes(output_path, payload.tobytes())
            rows.append(
                {
                    "sample_id": record.sample_id,
                    "sample_type": record.sample_type.value,
                    "output_path": str(output_path),
                    "forward_transform": json.dumps(processed.transform.forward),
                    "inverse_transform": json.dumps(processed.transform.inverse),
                    **processed.quality.model_dump(mode="json"),
                }
            )
            self._progress("preprocess", "images", index, len(eligible))
        return images, qualities, transforms, rows

    def _load_preprocessed_cache(
        self,
        records: list[CanonicalSample],
        index_path: Path,
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, QualityMetrics],
        dict[str, GeometryTransform],
        list[dict[str, Any]],
    ]:
        frame = pd.read_parquet(index_path)
        rows = cast(list[dict[str, Any]], frame.to_dict(orient="records"))
        eligible = {
            record.sample_id: record
            for record in records
            if record.sample_type in {SampleType.PAGE, SampleType.WORD}
        }
        if len(rows) != len(eligible):
            raise ConfigurationError(
                "Resume preprocessing cache row count does not match the canonical manifest"
            )
        images: dict[str, np.ndarray] = {}
        qualities: dict[str, QualityMetrics] = {}
        transforms: dict[str, GeometryTransform] = {}
        self._progress("preprocess", "cached images", 0, len(rows))
        for index, row in enumerate(rows, start=1):
            sample_id = str(row["sample_id"])
            record = eligible.get(sample_id)
            if record is None:
                raise ConfigurationError(
                    "Resume preprocessing cache contains an unknown sample"
                )
            output_path = Path(str(row["output_path"]))
            image = cv2.imread(str(output_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ConfigurationError("Resume preprocessing cache contains a missing image")
            images[sample_id] = image
            qualities[sample_id] = QualityMetrics(
                **{
                    name: float(row[name])
                    for name in QualityMetrics.model_fields
                }
            )
            original_width = record.width or image.shape[1]
            original_height = record.height or image.shape[0]
            transforms[sample_id] = GeometryTransform(
                forward=json.loads(str(row["forward_transform"])),
                inverse=json.loads(str(row["inverse_transform"])),
                original_size=(original_width, original_height),
                processed_size=(image.shape[1], image.shape[0]),
                operations=[],
            )
            self._progress("preprocess", "cached images", index, len(rows))
        return images, qualities, transforms, rows

    def _analyze_layout(
        self,
        records: list[CanonicalSample],
        images: dict[str, np.ndarray],
        transforms: dict[str, Any],
        run_dir: Path,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, list[BBox]]]:
        segmenter = OpenCVWordSegmenter(self.config.layout)
        output_rows: list[dict[str, Any]] = []
        per_page: dict[str, Any] = {}
        predicted_boxes: dict[str, list[BBox]] = {}
        pages = [
            record
            for record in records
            if record.sample_type is SampleType.PAGE and record.split is SplitName.TEST
        ]
        self._progress("train-script", "layout pages", 0, len(pages))
        for index, page in enumerate(pages, start=1):
            predictions = segmenter.analyze(images[page.sample_id], page.sample_id)
            mapped_predictions = [
                prediction.model_copy(
                    update={
                        "bbox": map_bbox(
                            prediction.bbox,
                            transforms[page.sample_id].inverse,
                        )
                    }
                )
                for prediction in predictions
            ]
            predicted_boxes[page.sample_id] = [prediction.bbox for prediction in mapped_predictions]
            truths = [
                record.bbox
                for record in records
                if record.page_id == page.sample_id
                and record.sample_type is SampleType.WORD
                and record.bbox is not None
            ]
            per_page[page.sample_id] = layout_metrics(
                truths,
                mapped_predictions,
                thresholds=self.config.layout.iou_thresholds,
            )
            output_rows.extend(
                {
                    "page_id": page.sample_id,
                    **prediction.model_dump(mode="json"),
                    "coordinate_space": "original",
                }
                for prediction in mapped_predictions
            )
            self._progress("train-script", "layout pages", index, len(pages))
        aggregate: dict[str, Any] = {
            "evaluated_pages": len(per_page),
            "per_page": per_page,
        }
        for threshold in self.config.layout.iou_thresholds:
            key = str(threshold)
            values = [
                page_metrics[key] for page_metrics in per_page.values() if key in page_metrics
            ]
            aggregate[key] = {
                metric: float(np.mean([value[metric] for value in values])) if values else None
                for metric in [
                    "precision",
                    "recall",
                    "f1",
                    "mean_iou",
                    "over_segmentation",
                    "under_segmentation",
                ]
            }
        return output_rows, aggregate, predicted_boxes

    def _train_script_classifier(
        self,
        words: list[CanonicalSample],
        images: dict[str, np.ndarray],
        run_dir: Path,
    ) -> ScriptClassifier:
        training = [record for record in words if record.split is SplitName.TRAIN]
        validation = [record for record in words if record.split is SplitName.VALIDATION]
        if self.config.models.script_checkpoint is None:
            self.usage.require(
                training,
                stage="train-script",
                purpose="fit script classifier",
                allowed={SplitName.TRAIN},
            )
            self.usage.require(
                validation,
                stage="train-script",
                purpose="validate script classifier",
                allowed={SplitName.VALIDATION},
            )
        if self.config.models.script_backend == "synthetic_template":
            classifier: ScriptClassifier = SyntheticTemplateScriptClassifier(profile="demo")
            checkpoint_path = run_dir / "checkpoints" / "script_classifier.npz"
        elif self.config.models.script_backend == "compact_cnn":
            classifier = TorchScriptClassifier(
                device=self._model_device(),
                epochs=self.config.models.epochs,
                batch_size=self.config.models.batch_size,
                learning_rate=self.config.models.learning_rate,
                seed=self.config.seed,
                progress_callback=lambda event, values: self._training_progress(
                    "script-cnn",
                    event,
                    values,
                ),
            )
            checkpoint_path = run_dir / "checkpoints" / "script_classifier.pt"
        else:
            try:
                classifier_type = load_entry_point(
                    "indicscribe.script_classifiers",
                    self.config.models.script_backend,
                )
                classifier = classifier_type()
            except LookupError as error:
                raise ConfigurationError(
                    f"Unknown script classifier {self.config.models.script_backend!r}"
                ) from error
            checkpoint_path = run_dir / "checkpoints" / "script_classifier.plugin"
        if not isinstance(classifier, ScriptClassifier):
            raise ConfigurationError(
                f"Script classifier {self.config.models.script_backend!r} does not "
                "implement the versioned ScriptClassifier contract"
            )
        if self.config.models.script_checkpoint is not None:
            classifier.load_checkpoint(self.config.models.script_checkpoint)
        else:
            classifier.fit(
                [images[record.sample_id] for record in training],
                [record.script for record in training],
            )
        classifier.save_checkpoint(checkpoint_path)
        return classifier

    def _calibrate_script_probabilities(
        self,
        predictions: list[ScriptPrediction],
        records: list[CanonicalSample],
    ) -> tuple[list[ScriptPrediction], float]:
        record_by_id = {record.sample_id: record for record in records}
        calibration = [
            prediction
            for prediction in predictions
            if record_by_id[prediction.sample_id].split is SplitName.CALIBRATION
        ]
        self.usage.require(
            [record_by_id[prediction.sample_id] for prediction in calibration],
            stage="calibrate",
            purpose="fit script temperature",
            allowed={SplitName.CALIBRATION},
        )
        classes = list(ScriptLabel)
        best_temperature, best_loss = 1.0, float("inf")
        for temperature in np.linspace(0.5, 3.0, 51):
            transformed = [
                _temperature_transform(prediction.probabilities, float(temperature))
                for prediction in calibration
            ]
            if not transformed:
                break
            labels = [
                classes.index(record_by_id[prediction.sample_id].script)
                for prediction in calibration
            ]
            matrix = np.array([[values[label] for label in classes] for values in transformed])
            loss = log_loss(labels, matrix, labels=list(range(len(classes))))
            if loss < best_loss:
                best_loss, best_temperature = float(loss), float(temperature)
        calibrated = []
        for prediction in predictions:
            probabilities = _temperature_transform(
                prediction.probabilities,
                best_temperature,
            )
            calibrated.append(
                prediction.model_copy(
                    update={
                        "probabilities": probabilities,
                        "predicted_script": max(
                            probabilities,
                            key=probabilities.get,  # type: ignore[arg-type]
                        ),
                        "calibrated": True,
                    }
                )
            )
        return calibrated, best_temperature

    def _write_script_predictions(
        self,
        run_dir: Path,
        predictions: list[ScriptPrediction],
        records: list[CanonicalSample],
    ) -> None:
        actual = {record.sample_id: record for record in records}
        rows = []
        for prediction in predictions:
            row: dict[str, Any] = {
                "sample_id": prediction.sample_id,
                "split": actual[prediction.sample_id].split.value,
                "actual_script": actual[prediction.sample_id].script.value,
                "predicted_script": prediction.predicted_script.value,
                "calibrated": prediction.calibrated,
            }
            row.update(
                {
                    f"probability_{label.value}": prediction.probabilities[label]
                    for label in ScriptLabel
                }
            )
            rows.append(row)
        write_csv_atomic(pd.DataFrame(rows), run_dir / "script_predictions.csv")

    def _script_metrics(
        self,
        predictions: list[ScriptPrediction],
        records: list[CanonicalSample],
    ) -> dict[str, Any]:
        record_by_id = {record.sample_id: record for record in records}
        selected = [
            prediction
            for prediction in predictions
            if record_by_id[prediction.sample_id].split is SplitName.TEST
        ]
        labels = list(ScriptLabel)
        if not selected:
            return {
                "sample_count": 0,
                "classes": [label.value for label in labels],
                "macro_f1": None,
                "accuracy": None,
                "per_class": {
                    label.value: {
                        "precision": None,
                        "recall": None,
                        "f1": None,
                        "support": 0,
                    }
                    for label in labels
                },
                "confusion_matrix": np.zeros(
                    (len(labels), len(labels)),
                    dtype=int,
                ).tolist(),
                "multiclass_brier": None,
                "nll": None,
                "ece": None,
                "status": "not_evaluated_before_test_stage",
            }
        actual = [record_by_id[prediction.sample_id].script for prediction in selected]
        predicted = [prediction.predicted_script for prediction in selected]
        actual_ids = [labels.index(label) for label in actual]
        predicted_ids = [labels.index(label) for label in predicted]
        precision, recall, f1, support = precision_recall_fscore_support(
            actual_ids,
            predicted_ids,
            labels=list(range(len(labels))),
            zero_division=0,
        )
        probability_matrix = np.array(
            [[prediction.probabilities[label] for label in labels] for prediction in selected],
            dtype=float,
        )
        one_hot = np.eye(len(labels))[actual_ids] if actual_ids else np.empty((0, len(labels)))
        top_confidence = probability_matrix.max(axis=1) if len(probability_matrix) else np.array([])
        correct = (
            np.asarray(actual_ids) == np.asarray(predicted_ids) if actual_ids else np.array([])
        )
        top_calibration = calibration_metrics(top_confidence, correct.astype(int))
        return {
            "sample_count": len(selected),
            "classes": [label.value for label in labels],
            "macro_f1": float(np.mean(f1)) if len(f1) else None,
            "accuracy": float(np.mean(correct)) if len(correct) else None,
            "per_class": {
                label.value: {
                    "precision": float(precision[index]),
                    "recall": float(recall[index]),
                    "f1": float(f1[index]),
                    "support": int(support[index]),
                }
                for index, label in enumerate(labels)
            },
            "confusion_matrix": confusion_matrix(
                actual_ids,
                predicted_ids,
                labels=list(range(len(labels))),
            ).tolist(),
            "multiclass_brier": float(np.mean((probability_matrix - one_hot) ** 2))
            if len(selected)
            else None,
            "nll": float(log_loss(actual_ids, probability_matrix, labels=list(range(len(labels)))))
            if len(selected)
            else None,
            "ece": top_calibration["ece"],
        }

    def _train_recognizers(
        self,
        words: list[CanonicalSample],
        images: dict[str, np.ndarray],
        run_dir: Path,
    ) -> tuple[dict[str, Recognizer], dict[str, Any]]:
        train = [
            record
            for record in words
            if record.split is SplitName.TRAIN
            and record.transcription_raw is not None
            and record.script in {ScriptLabel.BENGALI, ScriptLabel.DEVANAGARI}
        ]
        validation = [
            record
            for record in words
            if record.split is SplitName.VALIDATION
            and record.transcription_raw is not None
            and record.script in {ScriptLabel.BENGALI, ScriptLabel.DEVANAGARI}
        ]
        if any(
            checkpoint is None
            for checkpoint in (
                self.config.models.bengali_checkpoint,
                self.config.models.devanagari_checkpoint,
                self.config.models.joint_checkpoint,
            )
        ):
            self.usage.require(
                train,
                stage="train-recognizer",
                purpose="fit recognizer parameters",
                allowed={SplitName.TRAIN},
            )
            self.usage.require(
                validation,
                stage="train-recognizer",
                purpose="model selection",
                allowed={SplitName.VALIDATION},
            )
        checkpoint_sources = {
            "bengali": self.config.models.bengali_checkpoint,
            "devanagari": self.config.models.devanagari_checkpoint,
            "joint": self.config.models.joint_checkpoint,
        }
        observed_scripts = {record.script for record in [*train, *validation]}
        definitions: dict[str, tuple[ScriptLabel, ...]] = {}
        if (
            ScriptLabel.BENGALI in observed_scripts
            or checkpoint_sources["bengali"] is not None
        ):
            definitions["bengali"] = (ScriptLabel.BENGALI,)
        if (
            ScriptLabel.DEVANAGARI in observed_scripts
            or checkpoint_sources["devanagari"] is not None
        ):
            definitions["devanagari"] = (ScriptLabel.DEVANAGARI,)
        if (
            {
                ScriptLabel.BENGALI,
                ScriptLabel.DEVANAGARI,
            }.issubset(observed_scripts)
            or checkpoint_sources["joint"] is not None
        ):
            definitions["joint"] = (
                ScriptLabel.BENGALI,
                ScriptLabel.DEVANAGARI,
            )
        if self._logger is not None:
            self._logger.info(
                "Recognizer plan | models=%s | train_samples=%d | validation_samples=%d",
                ",".join(definitions),
                len(train),
                len(validation),
            )
        recognizers: dict[str, Recognizer] = {}
        metadata: dict[str, Any] = {}
        for name, scripts in definitions.items():
            train_records = [
                (images[record.sample_id], record.transcription_raw or "")
                for record in train
                if record.script in scripts
            ]
            validation_records = [
                (images[record.sample_id], record.transcription_raw or "")
                for record in validation
                if record.script in scripts
            ]
            source_checkpoint = checkpoint_sources[name]
            if self.config.models.recognizer_backend == "synthetic_template":
                recognizer: Recognizer = SyntheticTemplateRecognizer(
                    f"synthetic_template_{name}_v1",
                    scripts,
                    profile="demo",
                )
                checkpoint_path = run_dir / "checkpoints" / f"{name}_recognizer.npz"
            elif self.config.models.recognizer_backend == "crnn_ctc":
                if source_checkpoint is not None:
                    tokenizer = self._tokenizer_from_checkpoint(source_checkpoint)
                else:
                    if not train_records or not validation_records:
                        continue
                    tokenizer = CTCTokenizer.from_texts(
                        [text for _, text in train_records],
                        mode=self.config.models.tokenizer,
                    )
                recognizer = CRNNCTCRecognizer(
                    f"crnn_ctc_{name}_v1",
                    scripts,
                    tokenizer,
                    config=CRNNConfig(
                        image_height=self.config.preprocessing.target_height,
                        max_width=self.config.preprocessing.max_width,
                        epochs=self.config.models.epochs,
                        batch_size=self.config.models.batch_size,
                        learning_rate=self.config.models.learning_rate,
                        seed=self.config.seed,
                        amp=self.config.models.precision == "float16",
                        beam_search=self.config.models.beam_search,
                        tokenizer_mode=self.config.models.tokenizer,
                    ),
                    device=self._model_device(),
                    precision=self.config.models.precision,
                    progress_callback=partial(self._training_progress, f"crnn-{name}"),
                )
                checkpoint_path = run_dir / "checkpoints" / f"{name}_recognizer.pt"
            else:
                try:
                    recognizer_type = load_entry_point(
                        "indicscribe.recognizers",
                        self.config.models.recognizer_backend,
                    )
                except LookupError as error:
                    raise ConfigurationError(
                        f"Unknown recognizer {self.config.models.recognizer_backend!r}"
                    ) from error
                recognizer = recognizer_type(
                    name=name,
                    supported_scripts=scripts,
                    config=self.config.models,
                )
                checkpoint_path = run_dir / "checkpoints" / f"{name}_recognizer.plugin"
            if not isinstance(recognizer, Recognizer):
                raise ConfigurationError(
                    f"Recognizer {self.config.models.recognizer_backend!r} does not "
                    "implement the versioned Recognizer contract"
                )
            if source_checkpoint is not None:
                recognizer.load_checkpoint(source_checkpoint)
                model_metadata: dict[str, Any] = {
                    "loaded_checkpoint": str(source_checkpoint),
                    "trained": False,
                }
            else:
                if not train_records or not validation_records:
                    continue
                model_metadata = recognizer.fit(train_records, validation_records)
                model_metadata["trained"] = True
            recognizer.save_checkpoint(checkpoint_path)
            model_metadata["checkpoint"] = checkpoint_path.relative_to(run_dir).as_posix()
            model_metadata["checkpoint_sha256"] = sha256_file(checkpoint_path)
            model_metadata["tokenizer"] = recognizer.tokenizer_metadata()
            model_metadata["device"] = recognizer.device_metadata()
            model_metadata["plugin"] = recognizer.plugin_metadata.model_dump(mode="json")
            metadata[name] = model_metadata
            recognizers[name] = recognizer
        if not recognizers:
            raise ConfigurationError(
                "No recognizer could be trained or loaded; each model needs compatible "
                "training/validation text or an explicit checkpoint"
            )
        return recognizers, metadata

    def _fit_calibration(
        self,
        words: list[CanonicalSample],
        images: dict[str, np.ndarray],
        qualities: dict[str, QualityMetrics],
        script_predictions: dict[str, ScriptPrediction],
        recognizers: dict[str, Recognizer],
    ) -> tuple[
        SequenceCorrectnessCalibrator | None,
        dict[str, Any],
        dict[str, tuple[float, float]],
        float,
    ]:
        calibration_records = [
            record
            for record in words
            if record.split is SplitName.CALIBRATION
            and record.transcription_nfc is not None
            and record.script in {ScriptLabel.BENGALI, ScriptLabel.DEVANAGARI}
        ]
        self.usage.require(
            calibration_records,
            stage="calibrate",
            purpose="fit sequence correctness and abstention threshold",
            allowed={SplitName.CALIBRATION},
        )
        features: list[np.ndarray] = []
        labels: list[int] = []
        sample_info: dict[str, tuple[float, float]] = {}
        predictions: list[RecognitionPrediction] = []
        records_by_model: dict[str, list[CanonicalSample]] = defaultdict(list)
        for record in calibration_records:
            model_name = (
                record.script.value if record.script.value in recognizers else "joint"
            )
            if model_name not in recognizers:
                raise ConfigurationError(
                    f"No compatible recognizer for calibration script {record.script.value}"
                )
            records_by_model[model_name].append(record)
        prediction_by_id: dict[str, RecognitionPrediction] = {}
        for recognizer_name, model_records in records_by_model.items():
            model_predictions = recognizers[recognizer_name].predict_batch(
                [images[record.sample_id] for record in model_records],
                [record.sample_id for record in model_records],
            )
            prediction_by_id.update(
                {
                    prediction.sample_id: prediction
                    for prediction in model_predictions
                }
            )
        for record in calibration_records:
            prediction = prediction_by_id[record.sample_id]
            probability = _relevant_script_probability(
                script_predictions[record.sample_id],
                record.script,
            )
            quality = qualities[record.sample_id].composite
            sample_info[record.sample_id] = (probability, quality)
            features.append(_calibration_feature(prediction, probability, quality))
            labels.append(int(prediction.hypothesis_nfc == record.transcription_nfc))
            predictions.append(prediction)
        feature_matrix = np.vstack(features) if features else np.empty((0, 7))
        label_array = np.asarray(labels, dtype=int)
        active_calibrator = SequenceCorrectnessCalibrator(
            "logistic"
            if self.config.calibration.method == "none"
            else self.config.calibration.method,
            minimum_samples=self.config.calibration.minimum_samples,
        )
        calibrator: SequenceCorrectnessCalibrator | None = active_calibrator
        try:
            if self.config.calibration.method == "none":
                raise CalibrationError("Calibration explicitly disabled by configuration")
            active_calibrator.fit(feature_matrix, label_array)
            probabilities = active_calibrator.predict_proba(feature_matrix)
            fitted = True
        except CalibrationError as error:
            if self.config.profile is Profile.PAPER:
                raise
            prefix = (
                "Calibration ablation"
                if self.config.calibration.method == "none"
                else "Calibration fallback"
            )
            self.warnings.append(f"{prefix}: {error}")
            calibrator = None
            probabilities = np.array(
                [prediction.calibrated_confidence or 0.0 for prediction in predictions]
            )
            fitted = False
        threshold_selection = select_threshold(
            probabilities,
            label_array,
            target_risk=self.config.calibration.target_risk,
            target_coverage=self.config.calibration.target_coverage,
        )
        summary = {
            **calibration_metrics(probabilities, label_array),
            "method": (
                self.config.calibration.method
                if fitted
                else "uncalibrated_ablation"
                if self.config.calibration.method == "none"
                else "conservative_raw_fallback"
            ),
            "event": self.config.calibration.correctness_event,
            "feature_names": [
                "length_normalized_log_score",
                "entropy",
                "blank_ratio",
                "predicted_length",
                "script_probability",
                "quality",
                "recognizer_agreement",
            ],
            "fitted_on_split": "calibration",
            "threshold_selection": threshold_selection,
            "threshold": threshold_selection["threshold"],
            "fitted": fitted,
        }
        return calibrator, summary, sample_info, float(threshold_selection["threshold"])

    def _write_routing(self, run_dir: Path, decisions: list[RoutingDecision]) -> None:
        rows = [
            {
                "sample_id": decision.sample_id,
                "action": decision.action.value,
                "outcome": decision.outcome.value,
                "candidate_models": "|".join(decision.candidate_models),
                "selected_model": decision.selected_model,
                "selected_script": decision.selected_script.value
                if decision.selected_script
                else None,
                "confidence": decision.confidence,
                "reason_codes": "|".join(decision.reason_codes),
                "threshold_version": decision.threshold_version,
            }
            for decision in decisions
        ]
        write_csv_atomic(pd.DataFrame(rows), run_dir / "routing_decisions.csv")

    def _write_ocr_predictions(
        self,
        run_dir: Path,
        decisions: list[RoutingDecision],
        records: list[CanonicalSample],
    ) -> None:
        by_id = {record.sample_id: record for record in records}
        rows = []
        for decision in decisions:
            record = by_id[decision.sample_id]
            prediction = decision.prediction
            rows.append(
                {
                    "schema_version": "1.0",
                    "sample_id": decision.sample_id,
                    "page_id": record.page_id,
                    "geometry": record.bbox.model_dump(mode="json") if record.bbox else None,
                    "route_outcome": decision.outcome.value,
                    "route_confidence": decision.confidence,
                    "model_id": prediction.model_id if prediction else None,
                    "hypothesis_raw": prediction.hypothesis_raw if prediction else "",
                    "hypothesis_nfc": prediction.hypothesis_nfc if prediction else "",
                    "hypothesis_rescored": prediction.hypothesis_rescored if prediction else None,
                    "operation_log": prediction.operation_log if prediction else [],
                    "abstained": decision.action is RouteAction.ABSTAIN,
                }
            )
        self._write_jsonl(run_dir / "ocr_predictions.jsonl", rows)

    def _per_sample_recognition_rows(
        self,
        decisions: list[RoutingDecision],
        records: list[CanonicalSample],
    ) -> list[dict[str, Any]]:
        rows = []
        self._progress("evaluate", "per-sample metrics", 0, len(records))
        for index, (decision, record) in enumerate(
            zip(decisions, records, strict=True),
            start=1,
        ):
            if record.transcription_raw is None:
                continue
            prediction = decision.prediction
            raw = prediction.hypothesis_raw if prediction else ""
            nfc = prediction.hypothesis_nfc if prediction else ""
            metrics = sequence_metrics(record.transcription_nfc or "", nfc, mode="grapheme")
            rows.append(
                {
                    "sample_id": record.sample_id,
                    "page_id": record.page_id,
                    "script": record.script.value,
                    "dataset": record.dataset_id,
                    "sample_type": record.sample_type.value,
                    "quality": record.quality_label,
                    "transcription_length": len(record.transcription_nfc or ""),
                    "reference_raw": record.transcription_raw,
                    "reference_nfc": record.transcription_nfc,
                    "hypothesis_raw": raw,
                    "hypothesis_nfc": nfc,
                    "confidence": decision.confidence,
                    "abstained": decision.action is RouteAction.ABSTAIN,
                    "grapheme_cer": metrics["error_rate"],
                    "exact": metrics["exact"],
                    "insertions": metrics["insertions"],
                    "deletions": metrics["deletions"],
                    "substitutions": metrics["substitutions"],
                }
            )
            self._progress("evaluate", "per-sample metrics", index, len(records))
        return rows

    def _privacy_safe_rows(
        self,
        rows: list[dict[str, Any]],
        records: list[CanonicalSample],
        decisions: list[RoutingDecision],
        key: bytes,
    ) -> list[dict[str, Any]]:
        record_by_id = {record.sample_id: record for record in records}
        decision_by_id = {decision.sample_id: decision for decision in decisions}
        result = []
        for row in rows:
            record = record_by_id[row["sample_id"]]
            safe = {
                key_name: value
                for key_name, value in row.items()
                if key_name not in {"reference_raw", "reference_nfc", "sample_id", "page_id"}
            }
            safe["sample_id"] = pseudonymize(record.sample_id, key, prefix="sample")
            safe["page_id"] = pseudonymize(record.page_id or "missing", key, prefix="page")
            safe["writer_id"] = pseudonymize(record.writer_id or "missing", key, prefix="writer")
            safe["route_outcome"] = decision_by_id[record.sample_id].outcome.value
            result.append(safe)
        return result

    def _error_attribution(
        self,
        test_words: list[CanonicalSample],
        images: dict[str, np.ndarray],
        qualities: dict[str, QualityMetrics],
        script_classifier: ScriptClassifier,
        script_by_id: dict[str, ScriptPrediction],
        recognizers: dict[str, Recognizer],
        wrapped: dict[str, _CalibratedRecognizer],
        router: UncertaintyRouter,
        predicted_boxes: dict[str, list[BBox]],
        sample_info: dict[str, tuple[float, float]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        source_cache: dict[Path, np.ndarray] = {}
        preprocessor = ImagePreprocessor(self.config.preprocessing)
        for record in test_words:
            if record.transcription_nfc is None or record.script not in {
                ScriptLabel.BENGALI,
                ScriptLabel.DEVANAGARI,
            }:
                continue
            oracle_name = record.script.value if record.script.value in recognizers else "joint"
            if oracle_name not in recognizers:
                continue
            oracle = recognizers[oracle_name].predict_batch(
                [images[record.sample_id]],
                [record.sample_id],
            )[0]
            mode_a = sequence_metrics(
                record.transcription_nfc,
                oracle.hypothesis_nfc,
                mode="grapheme",
            )["error_rate"]
            source = source_cache.get(record.path)
            if source is None:
                loaded_source = cv2.imread(str(record.path), cv2.IMREAD_GRAYSCALE)
                if loaded_source is not None:
                    source_cache[record.path] = loaded_source
                    source = loaded_source
            predicted = _best_box(record.bbox, predicted_boxes.get(record.page_id or "", []))
            predicted_image: np.ndarray | None = None
            if predicted is not None and source is not None:
                predicted_image = preprocessor.process_array(
                    crop_region(source, predicted, padding=3)
                ).image
            if predicted_image is not None:
                predicted_oracle = recognizers[oracle_name].predict_batch(
                    [predicted_image],
                    [record.sample_id],
                )[0]
                mode_b = sequence_metrics(
                    record.transcription_nfc,
                    predicted_oracle.hypothesis_nfc,
                    mode="grapheme",
                )["error_rate"]
            else:
                mode_b = 1.0
            decision_c = router.route(
                images[record.sample_id],
                script_by_id[record.sample_id],
                qualities[record.sample_id],
            )
            hypothesis_c = decision_c.prediction.hypothesis_nfc if decision_c.prediction else ""
            mode_c = sequence_metrics(
                record.transcription_nfc,
                hypothesis_c,
                mode="grapheme",
            )["error_rate"]
            if predicted_image is not None:
                predicted_script = script_classifier.predict_batch(
                    [predicted_image],
                    [record.sample_id],
                )[0]
                predicted_script = predicted_script.model_copy(update={"calibrated": False})
                predicted_quality = preprocessor.process_array(predicted_image).quality
                sample_info[record.sample_id] = (
                    _relevant_script_probability(predicted_script, record.script),
                    predicted_quality.composite,
                )
                decision_d = router.route(
                    predicted_image,
                    predicted_script,
                    predicted_quality,
                )
                hypothesis_d = decision_d.prediction.hypothesis_raw if decision_d.prediction else ""
                hypothesis_e = (
                    postprocess_prediction(decision_d.prediction).hypothesis_nfc
                    if decision_d.prediction
                    else ""
                )
            else:
                hypothesis_d = hypothesis_e = ""
            mode_d = sequence_metrics(
                record.transcription_nfc,
                hypothesis_d,
                mode="grapheme",
            )["error_rate"]
            mode_e = sequence_metrics(
                record.transcription_nfc,
                hypothesis_e,
                mode="grapheme",
            )["error_rate"]
            rows.append(
                {
                    "sample_id": record.sample_id,
                    "mode_a_oracle_crop_oracle_script": mode_a,
                    "mode_b_predicted_crop_oracle_script": mode_b,
                    "mode_c_oracle_crop_predicted_router": mode_c,
                    "mode_d_predicted_crop_predicted_router": mode_d,
                    "mode_e_full_postprocessed": mode_e,
                    "layout_contribution": mode_b - mode_a,
                    "routing_contribution": mode_c - mode_a,
                    "combined_contribution": mode_d - mode_a,
                    "normalization_change": mode_e - mode_d,
                    "automatic_taxonomy": _error_taxonomy(record.transcription_nfc, hypothesis_e),
                    "requires_manual_review": True,
                }
            )
        summary: dict[str, Any] = {
            key: float(np.mean([row[key] for row in rows])) if rows else None
            for key in [
                "mode_a_oracle_crop_oracle_script",
                "mode_b_predicted_crop_oracle_script",
                "mode_c_oracle_crop_predicted_router",
                "mode_d_predicted_crop_predicted_router",
                "mode_e_full_postprocessed",
                "layout_contribution",
                "routing_contribution",
                "combined_contribution",
                "normalization_change",
            ]
        }
        summary["taxonomy_counts"] = dict(Counter(row["automatic_taxonomy"] for row in rows))
        summary["taxonomy_note"] = (
            "Automatic Unicode heuristics; manual review is required for publication."
        )
        return rows, summary

    def _statistical_analysis(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Compute group-aware intervals and paired predeclared mode tests."""
        if not rows:
            return {
                "status": "not_available",
                "reason": "No eligible paired test samples",
                "confidence_intervals": {},
                "paired_comparisons": [],
            }
        mode_fields = {
            "A": "mode_a_oracle_crop_oracle_script",
            "B": "mode_b_predicted_crop_oracle_script",
            "C": "mode_c_oracle_crop_predicted_router",
            "D": "mode_d_predicted_crop_predicted_router",
            "E": "mode_e_full_postprocessed",
        }
        groups = [str(row["group_id"]) for row in rows]
        confidence_intervals = {
            mode: group_bootstrap_ci(
                [float(row[field]) for row in rows],
                groups,
                replicates=2000,
                seed=self.config.seed,
            )
            for mode, field in mode_fields.items()
        }
        comparisons = []
        for left, right in [("A", "B"), ("A", "C"), ("A", "D"), ("D", "E")]:
            result = paired_permutation_test(
                [float(row[mode_fields[left]]) for row in rows],
                [float(row[mode_fields[right]]) for row in rows],
                permutations=10000,
                seed=self.config.seed,
            )
            comparisons.append(
                {
                    "comparison": f"{left}_vs_{right}",
                    "left_mode": left,
                    "right_mode": right,
                    **result,
                }
            )
        corrected = holm_correction([float(comparison["p_value"]) for comparison in comparisons])
        for comparison, adjusted in zip(comparisons, corrected, strict=True):
            comparison["holm_adjusted_p_value"] = adjusted
        return {
            "status": "complete",
            "grouping": "HMAC-pseudonymized writer/document/page fallback",
            "primary_endpoints": ["nfc_grapheme_cer", "aurc"],
            "confidence_intervals": confidence_intervals,
            "paired_comparisons": comparisons,
        }

    def _robustness(
        self,
        test_words: list[CanonicalSample],
        images: dict[str, np.ndarray],
        qualities: dict[str, QualityMetrics],
        classifier: ScriptClassifier,
        router: UncertaintyRouter,
        sample_info: dict[str, tuple[float, float]],
    ) -> list[dict[str, Any]]:
        if not self.config.robustness.enabled:
            return []
        transcribed = [
            record
            for record in test_words
            if record.transcription_nfc is not None
            and record.script in {ScriptLabel.BENGALI, ScriptLabel.DEVANAGARI}
        ]
        rows: list[dict[str, Any]] = []
        preprocessor = ImagePreprocessor(self.config.preprocessing)
        total = (
            len(self.config.robustness.degradations)
            * len(self.config.robustness.severities)
            * len(transcribed)
        )
        completed = 0
        self._progress("robustness", "degraded samples", completed, total)
        for degradation_name in self.config.robustness.degradations:
            by_severity: dict[int, list[float]] = defaultdict(list)
            by_abstention: dict[int, list[float]] = defaultdict(list)
            for severity in self.config.robustness.severities:
                for index, record in enumerate(transcribed):
                    result = degrade(
                        images[record.sample_id],
                        [],
                        degradation_name,
                        severity,
                        seed=self.config.robustness.seed + index,
                    )
                    script_prediction = classifier.predict_batch(
                        [result.image],
                        [record.sample_id],
                    )[0]
                    quality = preprocessor.process_array(result.image).quality
                    sample_info[record.sample_id] = (
                        _relevant_script_probability(script_prediction, record.script),
                        quality.composite,
                    )
                    decision = router.route(result.image, script_prediction, quality)
                    hypothesis = decision.prediction.hypothesis_nfc if decision.prediction else ""
                    loss = sequence_metrics(
                        record.transcription_nfc or "",
                        hypothesis,
                        mode="grapheme",
                    )["error_rate"]
                    by_severity[severity].append(float(loss))
                    by_abstention[severity].append(float(decision.action is RouteAction.ABSTAIN))
                    completed += 1
                    self._progress("robustness", "degraded samples", completed, total)
            baseline = float(np.mean(by_severity.get(0, [0.0])))
            for severity in self.config.robustness.severities:
                absolute = float(np.mean(by_severity[severity]))
                rows.append(
                    {
                        "degradation": degradation_name,
                        "severity": severity,
                        "grapheme_cer": absolute,
                        "absolute_change": absolute - baseline,
                        "relative_change": (absolute - baseline) / baseline
                        if baseline > 0
                        else None,
                        "abstention_rate": float(np.mean(by_abstention[severity])),
                        "sample_count": len(by_severity[severity]),
                        "seed": self.config.robustness.seed,
                    }
                )
        return rows

    def _write_overlays(
        self,
        run_dir: Path,
        records: list[CanonicalSample],
        predicted_boxes: dict[str, list[BBox]],
    ) -> None:
        destination = run_dir / "overlays"
        for page_id, boxes in predicted_boxes.items():
            page = next(record for record in records if record.sample_id == page_id)
            image = cv2.imread(str(page.path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            for box in boxes:
                cv2.rectangle(
                    image,
                    (int(box.xmin), int(box.ymin)),
                    (int(box.xmax), int(box.ymax)),
                    (20, 120, 210),
                    2,
                )
            success, payload = cv2.imencode(".png", image)
            if success:
                atomic_write_bytes(
                    destination / f"{_safe_id(page_id)}.png",
                    payload.tobytes(),
                )

    def _bundle(self, run_dir: Path) -> Path:
        destination = run_dir.with_suffix(".zip")
        with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(run_dir.rglob("*")):
                if path.is_file() and path.name != ".id_key":
                    archive.write(path, path.relative_to(run_dir.parent))
        return destination

    def _write_stage(
        self,
        run_dir: Path,
        stage: str,
        artifacts: list[str],
        metadata: dict[str, Any],
    ) -> None:
        rows: dict[str, str] = {}
        for relative in artifacts:
            path = run_dir / relative
            if path.is_file():
                rows[relative] = sha256_file(path)
        input_hashes: dict[str, str] = {}
        for relative in self.STAGE_INPUTS.get(stage, ()):
            path = run_dir / relative
            if path.is_file():
                input_hashes[relative] = sha256_file(path)
        if stage == "ingest" and self.config.data.input_path:
            source = self.config.data.input_path
            if source.is_file():
                input_hashes["configured_input"] = sha256_file(source)
        atomic_write_json(
            run_dir / ".stages" / f"{stage}.json",
            {
                "stage": stage,
                "configuration_hash": self.config.config_hash,
                "input_hashes": input_hashes,
                "artifact_hashes": rows,
                "metadata": metadata,
                "completed_at": utc_now(),
            },
        )
        if self._logger is not None:
            position = self.STAGES.index(stage) + 1
            elapsed = time.perf_counter() - self._stage_wall_start.get(stage, time.perf_counter())
            summary = ""
            if stage == "ingest":
                summary = f" | records={metadata.get('records', 0)}"
            elif stage == "split" and isinstance(metadata.get("actual_counts"), dict):
                summary = f" | {self._format_counts(metadata['actual_counts'])}"
            elif stage == "preprocess":
                summary = f" | processed={metadata.get('processed_samples', 0)}"
            elif stage == "infer":
                summary = f" | test_samples={metadata.get('test_samples', 0)}"
            elif stage == "robustness":
                summary = f" | rows={metadata.get('rows', 0)}"
            artifact_names = ",".join(Path(item).name for item in artifacts) or "none"
            self._logger.info(
                "[%02d/%02d] DONE  %s | elapsed=%s | artifacts=%s%s",
                position,
                len(self.STAGES),
                stage,
                self._format_duration(elapsed),
                artifact_names,
                summary,
            )

    def _partial_result(self, run_dir: Path, stage: str | None) -> PipelineResult:
        status_path = run_dir / "partial_status.json"
        atomic_write_json(
            status_path,
            {
                "status": "partial",
                "completed_through": stage,
                "warning": "No scientific evaluation has been completed.",
            },
        )
        return PipelineResult(
            run_dir=run_dir,
            report_path=run_dir / "report.html",
            summary_path=status_path,
            manifest_path=run_dir / "run_manifest.json",
            bundle_path=None,
            status=f"completed_through_{stage}",
        )

    @staticmethod
    def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
        atomic_write_text(
            path,
            "\n".join(
                json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) for row in rows
            )
            + "\n",
        )


def _temperature_transform(
    probabilities: dict[ScriptLabel, float],
    temperature: float,
) -> dict[ScriptLabel, float]:
    powered = {
        label: max(value, 1e-12) ** (1.0 / max(temperature, 1e-6))
        for label, value in probabilities.items()
    }
    total = sum(powered.values())
    return {label: value / total for label, value in powered.items()}


def _calibration_feature(
    prediction: RecognitionPrediction,
    script_probability: float,
    quality: float,
) -> np.ndarray:
    length = max(len(prediction.hypothesis_nfc), 1)
    return np.array(
        [
            prediction.sequence_score / length,
            float(prediction.entropy or 0.0),
            float(prediction.blank_ratio or 0.0),
            float(length),
            float(script_probability),
            float(quality),
            float(
                prediction.recognizer_agreement
                if prediction.recognizer_agreement is not None
                else 1.0
            ),
        ],
        dtype=float,
    )


def _relevant_script_probability(
    prediction: ScriptPrediction,
    script: ScriptLabel,
) -> float:
    if script in {ScriptLabel.BENGALI, ScriptLabel.DEVANAGARI}:
        return prediction.probabilities[script]
    return max(prediction.probabilities.values())


def _best_box(reference: BBox | None, candidates: list[BBox]) -> BBox | None:
    if reference is None or not candidates:
        return None
    best = max(candidates, key=lambda box: bbox_iou(reference, box))
    return best if bbox_iou(reference, best) >= 0.05 else None


def _error_taxonomy(reference: str, hypothesis: str) -> str:
    if not hypothesis:
        return "deletion_or_abstained"
    metric = sequence_metrics(reference, hypothesis, mode="grapheme")
    if metric["exact"]:
        return "correct"
    if any(character.isspace() for character in reference + hypothesis):
        return "whitespace_error"
    if any(character.isdigit() for character in reference + hypothesis):
        return "digit_error"
    if metric["insertions"] > metric["deletions"] + metric["substitutions"]:
        return "insertion"
    if metric["deletions"] > metric["insertions"] + metric["substitutions"]:
        return "deletion"
    return "base_or_modifier_substitution"


def _safe_id(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_" for character in value
    )
