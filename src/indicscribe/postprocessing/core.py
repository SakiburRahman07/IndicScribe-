# SPDX-License-Identifier: Apache-2.0
"""Keep recognizer output immutable while recording normalization."""

from __future__ import annotations

from indicscribe.schemas import RecognitionPrediction
from indicscribe.unicode_utils import normalize_nfc, normalize_whitespace


def postprocess_prediction(
    prediction: RecognitionPrediction,
    *,
    whitespace: bool = False,
    punctuation_map: dict[str, str] | None = None,
) -> RecognitionPrediction:
    """Return a copied prediction with separate NFC/rescored fields."""
    raw = prediction.hypothesis_raw
    nfc = normalize_nfc(raw)
    operation_log = list(prediction.operation_log)
    if nfc != raw:
        operation_log.append({"operation": "nfc", "before": raw, "after": nfc})
    rescored = nfc
    if whitespace:
        rescored, operations = normalize_whitespace(rescored)
        operation_log.extend(operations)
    if punctuation_map:
        mapped = "".join(punctuation_map.get(character, character) for character in rescored)
        if mapped != rescored:
            operation_log.append(
                {"operation": "punctuation_map", "before": rescored, "after": mapped}
            )
            rescored = mapped
    return prediction.model_copy(
        update={
            "hypothesis_nfc": nfc,
            "hypothesis_rescored": rescored if rescored != nfc else None,
            "operation_log": operation_log,
        }
    )
