# SPDX-License-Identifier: Apache-2.0
"""Transparent calibrated recognizer routing and abstention."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from indicscribe.config import RouterConfig
from indicscribe.plugins import Recognizer
from indicscribe.schemas import (
    QualityMetrics,
    RecognitionPrediction,
    RouteAction,
    RouteOutcome,
    RoutingDecision,
    ScriptLabel,
    ScriptPrediction,
)


class UncertaintyRouter:
    """Route each image with explicit policy branches and reason codes."""

    def __init__(
        self,
        config: RouterConfig,
        recognizers: Mapping[str, Recognizer],
        *,
        threshold_version: str,
    ) -> None:
        self.config = config
        self.recognizers = dict(recognizers)
        self.threshold_version = threshold_version

    def route(
        self,
        image: np.ndarray,
        script_prediction: ScriptPrediction,
        quality: QualityMetrics,
    ) -> RoutingDecision:
        sample_id = script_prediction.sample_id
        if quality.composite < self.config.quality_threshold:
            return self._abstain(sample_id, RouteOutcome.LOW_QUALITY, ["quality_below_threshold"])
        probabilities = script_prediction.probabilities
        top = sorted(probabilities.items(), key=lambda item: (-item[1], item[0].value))
        top_script, top_probability = top[0]
        _, second_probability = top[1]
        if top_script in {ScriptLabel.LATIN, ScriptLabel.OTHER}:
            return self._abstain(sample_id, RouteOutcome.UNSUPPORTED_SCRIPT, ["unsupported_script"])
        if top_script is ScriptLabel.UNKNOWN and top_probability >= self.config.script_threshold:
            return self._abstain(sample_id, RouteOutcome.LOW_CONFIDENCE, ["script_unknown"])
        candidates: list[str] = []
        if top_script is ScriptLabel.MIXED:
            if self.config.allow_joint and "joint" in self.recognizers:
                candidates = ["joint"]
            elif self.config.allow_multi_model:
                candidates = [
                    name for name in ("bengali", "devanagari") if name in self.recognizers
                ]
            if not candidates:
                return self._abstain(sample_id, RouteOutcome.MIXED_CONTENT, ["mixed_without_model"])
        elif (
            top_probability < self.config.script_threshold
            or top_probability - second_probability < self.config.ambiguity_margin
        ):
            if self.config.allow_multi_model:
                candidates = [
                    name for name in ("bengali", "devanagari") if name in self.recognizers
                ]
            elif self.config.allow_joint and "joint" in self.recognizers:
                candidates = ["joint"]
            else:
                return self._abstain(sample_id, RouteOutcome.LOW_CONFIDENCE, ["ambiguous_script"])
        else:
            model_name = {
                ScriptLabel.BENGALI: "bengali",
                ScriptLabel.DEVANAGARI: "devanagari",
            }.get(top_script)
            if model_name and model_name in self.recognizers:
                candidates = [model_name]
            elif self.config.allow_joint and "joint" in self.recognizers:
                candidates = ["joint"]
            else:
                return self._abstain(sample_id, RouteOutcome.NO_MODEL, ["no_compatible_model"])
        predictions: list[RecognitionPrediction] = []
        for candidate in candidates:
            predictions.extend(self.recognizers[candidate].predict_batch([image], [sample_id]))
        if not predictions:
            return self._abstain(sample_id, RouteOutcome.NO_MODEL, ["empty_model_response"])
        best = max(
            predictions,
            key=lambda prediction: (
                prediction.calibrated_confidence
                if prediction.calibrated_confidence is not None
                else 0.0,
                prediction.model_id,
            ),
        )
        confidence = best.calibrated_confidence or 0.0
        if confidence < self.config.abstain_threshold:
            decision = self._abstain(
                sample_id,
                RouteOutcome.LOW_CONFIDENCE,
                ["recognition_confidence_below_threshold", "abstained"],
            )
            return decision.model_copy(update={"candidate_models": candidates})
        if len(candidates) > 1:
            outcome = RouteOutcome.MULTI_MODEL_COMPARED
            action = RouteAction.COMPARE_MODELS
        elif candidates[0] == "bengali":
            outcome = RouteOutcome.BENGALI_SELECTED
            action = RouteAction.SELECT_MODEL
        elif candidates[0] == "devanagari":
            outcome = RouteOutcome.DEVANAGARI_SELECTED
            action = RouteAction.SELECT_MODEL
        else:
            outcome = RouteOutcome.JOINT_SELECTED
            action = RouteAction.SELECT_MODEL
        return RoutingDecision(
            sample_id=sample_id,
            action=action,
            outcome=outcome,
            candidate_models=candidates,
            selected_model=best.model_id,
            selected_script=top_script,
            confidence=confidence,
            reason_codes=[
                "calibrated_script" if script_prediction.calibrated else "uncalibrated_script",
                "calibrated_sequence" if best.calibrated_confidence is not None else "raw_sequence",
            ],
            threshold_version=self.threshold_version,
            prediction=best,
        )

    def _abstain(
        self,
        sample_id: str,
        outcome: RouteOutcome,
        reasons: list[str],
    ) -> RoutingDecision:
        return RoutingDecision(
            sample_id=sample_id,
            action=RouteAction.ABSTAIN,
            outcome=outcome,
            candidate_models=[],
            selected_model=None,
            selected_script=None,
            confidence=0.0,
            reason_codes=[*reasons, "abstained"],
            threshold_version=self.threshold_version,
            prediction=None,
        )
