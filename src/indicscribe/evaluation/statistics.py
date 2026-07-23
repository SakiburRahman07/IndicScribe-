# SPDX-License-Identifier: Apache-2.0
"""Group-aware uncertainty and paired statistical comparisons."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import wilcoxon


def group_bootstrap_ci(
    values: Sequence[float],
    groups: Sequence[str],
    *,
    confidence: float = 0.95,
    replicates: int = 2000,
    seed: int = 1729,
) -> dict[str, float | int]:
    """Bootstrap whole writers/pages rather than individual correlated crops."""
    if len(values) != len(groups) or not values:
        raise ValueError("Paired nonempty values and groups are required")
    grouped: dict[str, list[float]] = defaultdict(list)
    for value, group in zip(values, groups, strict=True):
        grouped[group].append(float(value))
    names = sorted(grouped)
    rng = np.random.default_rng(seed)
    estimates = np.empty(replicates, dtype=float)
    for index in range(replicates):
        sampled = rng.choice(names, size=len(names), replace=True)
        observations = [value for group in sampled for value in grouped[str(group)]]
        estimates[index] = float(np.mean(observations))
    alpha = 1 - confidence
    return {
        "estimate": float(np.mean(values)),
        "lower": float(np.quantile(estimates, alpha / 2)),
        "upper": float(np.quantile(estimates, 1 - alpha / 2)),
        "confidence": confidence,
        "groups": len(names),
        "replicates": replicates,
        "seed": seed,
    }


def paired_permutation_test(
    left: Sequence[float],
    right: Sequence[float],
    *,
    permutations: int = 10000,
    seed: int = 1729,
) -> dict[str, float | int]:
    """Two-sided paired sign-flip permutation test with effect size."""
    if len(left) != len(right) or not left:
        raise ValueError("Paired nonempty samples are required")
    differences = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    observed = float(np.mean(differences))
    rng = np.random.default_rng(seed)
    extreme = 1
    for _ in range(permutations):
        signs = rng.choice([-1.0, 1.0], size=len(differences))
        statistic = float(np.mean(differences * signs))
        extreme += int(abs(statistic) >= abs(observed))
    standard_deviation = float(np.std(differences, ddof=1)) if len(differences) > 1 else 0.0
    return {
        "mean_difference": observed,
        "standardized_effect": observed / standard_deviation if standard_deviation > 0 else 0.0,
        "p_value": extreme / (permutations + 1),
        "permutations": permutations,
        "seed": seed,
    }


def paired_wilcoxon(left: Sequence[float], right: Sequence[float]) -> dict[str, float]:
    """Paired Wilcoxon signed-rank test with rank-biserial direction."""
    if len(left) != len(right) or not left:
        raise ValueError("Paired nonempty samples are required")
    differences = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    if np.allclose(differences, 0):
        return {"statistic": 0.0, "p_value": 1.0, "rank_biserial": 0.0}
    result = wilcoxon(differences, alternative="two-sided")
    absolute_ranks = np.argsort(np.argsort(np.abs(differences))) + 1
    positive = float(absolute_ranks[differences > 0].sum())
    negative = float(absolute_ranks[differences < 0].sum())
    denominator = positive + negative
    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "rank_biserial": (positive - negative) / denominator if denominator else 0.0,
    }


def holm_correction(p_values: Sequence[float]) -> list[float]:
    """Holm family-wise error correction in original comparison order."""
    if any(value < 0 or value > 1 for value in p_values):
        raise ValueError("p-values must be in [0, 1]")
    count = len(p_values)
    order = np.argsort(np.asarray(p_values))
    adjusted_sorted = np.empty(count, dtype=float)
    previous = 0.0
    for rank, index in enumerate(order):
        adjusted_value = min(1.0, (count - rank) * float(p_values[int(index)]))
        previous = max(previous, adjusted_value)
        adjusted_sorted[rank] = previous
    adjusted_values = np.empty(count, dtype=float)
    for rank, index in enumerate(order):
        adjusted_values[int(index)] = adjusted_sorted[rank]
    return [float(value) for value in adjusted_values]


def comparison_record(
    name: str,
    left: Sequence[float],
    right: Sequence[float],
    *,
    method: str = "permutation",
    seed: int = 1729,
) -> dict[str, Any]:
    """Build a saved-result record for one predeclared paired comparison."""
    result: dict[str, Any]
    if method == "permutation":
        result = paired_permutation_test(left, right, seed=seed)
    elif method == "wilcoxon":
        result = paired_wilcoxon(left, right)
    else:
        raise ValueError(f"Unsupported paired method: {method}")
    return {
        "comparison": name,
        "method": method,
        "sample_count": len(left),
        **result,
    }
