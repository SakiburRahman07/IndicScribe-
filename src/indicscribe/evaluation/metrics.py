# SPDX-License-Identifier: Apache-2.0
"""Transparent metric implementations with Unicode-aware tokenization."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

from indicscribe.schemas import BBox, CanonicalSample, RegionPrediction, RoutingDecision
from indicscribe.unicode_utils import canonical_equivalent, tokenize


def edit_counts(reference: Sequence[str], hypothesis: Sequence[str]) -> dict[str, int]:
    """Levenshtein distance with deterministic insertion/deletion/substitution traceback."""
    rows, columns = len(reference) + 1, len(hypothesis) + 1
    costs = np.zeros((rows, columns), dtype=int)
    operations = np.empty((rows, columns), dtype=object)
    for row in range(1, rows):
        costs[row, 0] = row
        operations[row, 0] = "deletion"
    for column in range(1, columns):
        costs[0, column] = column
        operations[0, column] = "insertion"
    priority = {"equal": 0, "substitution": 1, "deletion": 2, "insertion": 3}
    for row in range(1, rows):
        for column in range(1, columns):
            options = [
                (
                    costs[row - 1, column - 1] + (reference[row - 1] != hypothesis[column - 1]),
                    "equal" if reference[row - 1] == hypothesis[column - 1] else "substitution",
                ),
                (costs[row - 1, column] + 1, "deletion"),
                (costs[row, column - 1] + 1, "insertion"),
            ]
            cost, operation = min(options, key=lambda item: (item[0], priority[item[1]]))
            costs[row, column] = cost
            operations[row, column] = operation
    counts = Counter({"insertion": 0, "deletion": 0, "substitution": 0})
    row, column = len(reference), len(hypothesis)
    while row or column:
        operation = operations[row, column]
        if operation in {"equal", "substitution"}:
            if operation == "substitution":
                counts[operation] += 1
            row -= 1
            column -= 1
        elif operation == "deletion":
            counts[operation] += 1
            row -= 1
        else:
            counts["insertion"] += 1
            column -= 1
    return {
        "distance": int(costs[-1, -1]),
        "insertions": counts["insertion"],
        "deletions": counts["deletion"],
        "substitutions": counts["substitution"],
    }


def sequence_metrics(
    reference: str,
    hypothesis: str,
    *,
    mode: Literal["codepoint", "grapheme", "word"] = "grapheme",
) -> dict[str, Any]:
    if mode == "word":
        reference_tokens, hypothesis_tokens = reference.split(), hypothesis.split()
    else:
        reference_tokens = tokenize(reference, mode)
        hypothesis_tokens = tokenize(hypothesis, mode)
    counts = edit_counts(reference_tokens, hypothesis_tokens)
    denominator = max(len(reference_tokens), 1)
    return {
        **counts,
        "reference_length": len(reference_tokens),
        "hypothesis_length": len(hypothesis_tokens),
        "error_rate": counts["distance"] / denominator,
        "normalized_edit_distance": counts["distance"]
        / max(len(reference_tokens), len(hypothesis_tokens), 1),
        "exact": reference == hypothesis,
        "canonical_equivalence_only": canonical_equivalent(reference, hypothesis),
    }


def recognition_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate raw and NFC metrics from per-sample prediction rows."""
    aggregates: dict[str, Any] = {"sample_count": len(rows), "by_script": {}}
    for hypothesis_field, prefix in [
        ("hypothesis_raw", "raw"),
        ("hypothesis_nfc", "nfc"),
    ]:
        codepoint = [
            sequence_metrics(
                str(row["reference_raw"]), str(row[hypothesis_field]), mode="codepoint"
            )
            for row in rows
        ]
        grapheme = [
            sequence_metrics(str(row["reference_nfc"]), str(row[hypothesis_field]), mode="grapheme")
            for row in rows
        ]
        words = [
            sequence_metrics(str(row["reference_nfc"]), str(row[hypothesis_field]), mode="word")
            for row in rows
        ]
        aggregates[f"{prefix}_codepoint_cer"] = _micro_error_rate(codepoint)
        aggregates[f"{prefix}_grapheme_cer"] = _micro_error_rate(grapheme)
        aggregates[f"{prefix}_wer"] = _micro_error_rate(words)
        aggregates[f"{prefix}_exact_accuracy"] = (
            float(np.mean([metric["exact"] for metric in grapheme])) if grapheme else None
        )
    for script in sorted({str(row["script"]) for row in rows}):
        aggregates["by_script"][script] = (
            recognition_metrics([row for row in rows if str(row["script"]) == script])
            if len({str(row["script"]) for row in rows}) > 1
            else {
                "sample_count": sum(str(row["script"]) == script for row in rows),
                "nfc_grapheme_cer": aggregates.get("nfc_grapheme_cer"),
                "nfc_exact_accuracy": aggregates.get("nfc_exact_accuracy"),
            }
        )
    return aggregates


def _micro_error_rate(metrics: list[dict[str, Any]]) -> float | None:
    if not metrics:
        return None
    return float(
        sum(metric["distance"] for metric in metrics)
        / max(
            sum(metric["reference_length"] for metric in metrics),
            1,
        )
    )


def bbox_iou(left: BBox, right: BBox) -> float:
    intersection_width = max(0.0, min(left.xmax, right.xmax) - max(left.xmin, right.xmin))
    intersection_height = max(0.0, min(left.ymax, right.ymax) - max(left.ymin, right.ymin))
    intersection = intersection_width * intersection_height
    union = left.area + right.area - intersection
    return intersection / union if union else 0.0


def layout_metrics(
    ground_truth: Sequence[BBox],
    predictions: Sequence[RegionPrediction],
    *,
    thresholds: Sequence[float] = (0.5, 0.75),
) -> dict[str, Any]:
    """One-to-one Hungarian matching at each stated IoU threshold."""
    if ground_truth and predictions:
        matrix = np.array(
            [
                [bbox_iou(truth, prediction.bbox) for prediction in predictions]
                for truth in ground_truth
            ]
        )
        truth_indices, prediction_indices = linear_sum_assignment(1 - matrix)
        pairs = [
            (int(truth), int(prediction), float(matrix[truth, prediction]))
            for truth, prediction in zip(truth_indices, prediction_indices, strict=True)
        ]
    else:
        pairs = []
    results: dict[str, Any] = {
        "ground_truth_count": len(ground_truth),
        "prediction_count": len(predictions),
    }
    for threshold in thresholds:
        matches = [pair for pair in pairs if pair[2] >= threshold]
        true_positive = len(matches)
        precision = true_positive / max(len(predictions), 1)
        recall = true_positive / max(len(ground_truth), 1)
        results[str(threshold)] = {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "mean_iou": float(np.mean([pair[2] for pair in matches])) if matches else 0.0,
            "over_segmentation": max(0, len(predictions) - true_positive),
            "under_segmentation": max(0, len(ground_truth) - true_positive),
        }
    if ground_truth and predictions:
        predicted_order = [prediction.reading_order for prediction in predictions]
        results["reading_order_accuracy"] = float(
            np.mean(np.asarray(predicted_order) == np.arange(len(predicted_order)))
        )
    else:
        results["reading_order_accuracy"] = None
    return results


def risk_coverage(
    confidences: Sequence[float],
    losses: Sequence[float],
    *,
    coverages: Sequence[float] = (0.5, 0.7, 0.8, 0.9, 0.95, 1.0),
) -> dict[str, Any]:
    """Compute selective risk, AURC, and fixed-coverage review trade-offs."""
    confidence_array = np.asarray(confidences, dtype=float)
    loss_array = np.asarray(losses, dtype=float)
    if len(confidence_array) != len(loss_array):
        raise ValueError("confidences and losses must have equal length")
    if not len(loss_array):
        return {"sample_count": 0, "aurc": None, "curve": [], "fixed_coverages": {}}
    order = np.argsort(-confidence_array, kind="stable")
    ordered_losses = loss_array[order]
    cumulative_risk = np.cumsum(ordered_losses) / np.arange(1, len(loss_array) + 1)
    coverage_axis = np.arange(1, len(loss_array) + 1) / len(loss_array)
    aurc = float(np.trapezoid(cumulative_risk, coverage_axis))
    fixed = {}
    for target in coverages:
        count = max(1, int(np.ceil(target * len(loss_array))))
        fixed[str(target)] = {
            "coverage": count / len(loss_array),
            "risk": float(cumulative_risk[count - 1]),
            "review_rate": 1 - count / len(loss_array),
        }
    return {
        "sample_count": len(loss_array),
        "aurc": aurc,
        "curve": [
            {"coverage": float(coverage), "risk": float(risk)}
            for coverage, risk in zip(coverage_axis, cumulative_risk, strict=True)
        ],
        "fixed_coverages": fixed,
    }


def routing_metrics(
    decisions: Sequence[RoutingDecision],
    samples: Sequence[CanonicalSample],
) -> dict[str, Any]:
    by_id = {sample.sample_id: sample for sample in samples}
    supported = {
        sample.sample_id for sample in samples if sample.script.value in {"bengali", "devanagari"}
    }
    abstained = [decision for decision in decisions if decision.action.value == "abstain"]
    wrong_routes = 0
    for decision in decisions:
        sample = by_id.get(decision.sample_id)
        if sample is None or decision.selected_script is None:
            continue
        if (
            sample.script.value in {"bengali", "devanagari"}
            and decision.selected_script != sample.script
        ):
            wrong_routes += 1
    return {
        "sample_count": len(decisions),
        "abstention_rate": len(abstained) / max(len(decisions), 1),
        "wrong_route_rate": wrong_routes / max(len(supported), 1),
        "unsupported_content_rate": sum(
            decision.outcome.value == "unsupported_script" for decision in decisions
        )
        / max(len(decisions), 1),
        "outcome_counts": dict(Counter(decision.outcome.value for decision in decisions)),
    }


def stratify_rows(rows: list[dict[str, Any]], fields: Sequence[str]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = "|".join(str(row.get(field, "missing")) for field in fields)
        grouped[key].append(row)
    return {key: recognition_metrics(group) for key, group in sorted(grouped.items())}
