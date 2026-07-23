# SPDX-License-Identifier: Apache-2.0
"""Small local character language model for opt-in conservative rescoring."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import ClassVar

from indicscribe.schemas import PluginMetadata, ScriptLabel
from indicscribe.unicode_utils import normalize_nfc, tokenize


class CharacterNgramLanguageRescorer:
    """Rank supplied hypotheses using only explicitly permitted training text."""

    rescorer_id = "character_ngram_v1"
    plugin_metadata: ClassVar[PluginMetadata] = PluginMetadata(
        implementation_version="0.1.0",
        supported_scripts=[ScriptLabel.BENGALI, ScriptLabel.DEVANAGARI],
        preprocessing_contract={"unicode": "NFC", "tokenizer": "grapheme"},
        dependency_requirements=["regex"],
        code_license="Apache-2.0",
        checkpoint_source="permitted run-local training text",
    )

    def __init__(self, order: int = 3, *, minimum_log_gain: float = 0.0) -> None:
        if order < 1:
            raise ValueError("N-gram order must be positive")
        self.order = order
        self.minimum_log_gain = minimum_log_gain
        self.counts: Counter[tuple[str, ...]] = Counter()
        self.context_counts: Counter[tuple[str, ...]] = Counter()
        self.vocabulary: set[str] = set()

    def fit(self, texts: Sequence[str]) -> None:
        if not texts:
            raise ValueError("Language rescoring requires permitted training text")
        for text in texts:
            tokens = ["<s>", *tokenize(normalize_nfc(text), "grapheme"), "</s>"]
            self.vocabulary.update(tokens)
            padded = ["<s>"] * max(0, self.order - 1) + tokens
            for index in range(self.order - 1, len(padded)):
                gram = tuple(padded[index - self.order + 1 : index + 1])
                self.counts[gram] += 1
                self.context_counts[gram[:-1]] += 1

    def score(self, hypothesis: str) -> float:
        if not self.counts:
            raise RuntimeError("Language rescorer has not been fitted")
        tokens = ["<s>", *tokenize(normalize_nfc(hypothesis), "grapheme"), "</s>"]
        padded = ["<s>"] * max(0, self.order - 1) + tokens
        vocabulary_size = max(len(self.vocabulary), 1)
        score = 0.0
        for index in range(self.order - 1, len(padded)):
            gram = tuple(padded[index - self.order + 1 : index + 1])
            numerator = self.counts[gram] + 1
            denominator = self.context_counts[gram[:-1]] + vocabulary_size
            score += math.log(numerator / denominator)
        return score / max(len(tokens), 1)

    def rescore(self, hypotheses: Sequence[str]) -> tuple[str, float]:
        if not hypotheses:
            raise ValueError("At least one hypothesis is required")
        scores = [self.score(hypothesis) for hypothesis in hypotheses]
        best_index = max(range(len(scores)), key=scores.__getitem__)
        gain = scores[best_index] - scores[0]
        if best_index != 0 and gain < self.minimum_log_gain:
            return hypotheses[0], 0.0
        return hypotheses[best_index], float(gain)
