# SPDX-License-Identifier: Apache-2.0
"""Sequence recognition backends and CTC tokenizer."""

from indicscribe.recognition.template import SyntheticTemplateRecognizer
from indicscribe.unicode_utils import CTCTokenizer

__all__ = ["CTCTokenizer", "SyntheticTemplateRecognizer"]
