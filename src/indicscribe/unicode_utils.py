# SPDX-License-Identifier: Apache-2.0
"""Unicode normalization and tokenization for Indic OCR."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Literal, cast

import regex


def normalize_nfc(text: str) -> str:
    """Normalize to NFC without changing the caller's raw value."""
    return unicodedata.normalize("NFC", text)


def normalize_nfkc(text: str) -> str:
    """Opt-in compatibility normalization for analysis only."""
    return unicodedata.normalize("NFKC", text)


def normalize_whitespace(text: str) -> tuple[str, list[dict[str, str]]]:
    """Conservatively collapse Unicode whitespace and record the operation."""
    normalized = regex.sub(r"\s+", " ", text).strip()
    operations: list[dict[str, str]] = []
    if normalized != text:
        operations.append({"operation": "whitespace", "before": text, "after": normalized})
    return normalized, operations


def tokenize(text: str, mode: Literal["codepoint", "grapheme"] = "grapheme") -> list[str]:
    """Tokenize Unicode by scalar values or extended grapheme clusters."""
    if mode == "codepoint":
        return list(text)
    return cast(list[str], regex.findall(r"\X", text))


def canonical_equivalent(left: str, right: str) -> bool:
    """Return whether two strings differ only by canonical representation."""
    return left != right and normalize_nfc(left) == normalize_nfc(right)


@dataclass(frozen=True)
class CTCTokenizer:
    """Serializable CTC vocabulary with explicit blank and unknown symbols."""

    tokens: tuple[str, ...]
    mode: Literal["codepoint", "grapheme"] = "grapheme"
    blank_token: str = "<blank>"
    unknown_token: str = "<unk>"

    def __post_init__(self) -> None:
        if self.blank_token in self.tokens or self.unknown_token in self.tokens:
            raise ValueError("Vocabulary tokens must not duplicate reserved CTC symbols")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("Vocabulary tokens must be unique")

    @property
    def vocabulary(self) -> tuple[str, ...]:
        return (self.blank_token, self.unknown_token, *self.tokens)

    @property
    def blank_id(self) -> int:
        return 0

    @property
    def unknown_id(self) -> int:
        return 1

    def encode(self, text: str) -> list[int]:
        mapping = {token: index for index, token in enumerate(self.vocabulary)}
        return [mapping.get(token, self.unknown_id) for token in tokenize(text, self.mode)]

    def decode(self, identifiers: list[int], *, collapse_ctc: bool = True) -> str:
        vocabulary = self.vocabulary
        result: list[str] = []
        previous: int | None = None
        for identifier in identifiers:
            if identifier < 0 or identifier >= len(vocabulary):
                identifier = self.unknown_id
            if collapse_ctc and identifier == previous:
                continue
            previous = identifier
            if identifier == self.blank_id:
                continue
            result.append(vocabulary[identifier])
        return "".join(result)

    def to_metadata(self) -> dict[str, object]:
        return {
            "tokens": list(self.tokens),
            "mode": self.mode,
            "blank_token": self.blank_token,
            "unknown_token": self.unknown_token,
        }

    @classmethod
    def from_texts(
        cls,
        texts: list[str],
        mode: Literal["codepoint", "grapheme"] = "grapheme",
    ) -> CTCTokenizer:
        tokens = tuple(sorted({token for text in texts for token in tokenize(text, mode)}))
        return cls(tokens=tokens, mode=mode)
