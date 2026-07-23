from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest
from pydantic import ValidationError

from indicscribe.config import IndicScribeConfig
from indicscribe.exceptions import ConfigurationError
from indicscribe.schemas import BBox, CanonicalSample, SampleType, ScriptLabel, ScriptPrediction
from indicscribe.unicode_utils import (
    CTCTokenizer,
    canonical_equivalent,
    normalize_nfc,
    normalize_nfkc,
    normalize_whitespace,
    tokenize,
)


def test_config_is_strict_and_resolves_relative_paths(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "profile: demo\noutput:\n  root: generated\n"
        "data:\n  input_path: manifest.csv\n  data_roots: [images]\n",
        encoding="utf-8",
    )
    config = IndicScribeConfig.from_yaml(config_path)
    assert config.output.root == (tmp_path / "generated").resolve()
    assert config.data.input_path == (tmp_path / "manifest.csv").resolve()
    assert config.config_hash == config.config_hash


def test_bad_yaml_and_unknown_config_key_are_actionable(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("unknown_option: true\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="unknown_option"):
        IndicScribeConfig.from_yaml(bad)
    with pytest.raises(ConfigurationError, match="does not exist"):
        IndicScribeConfig.from_yaml(tmp_path / "missing.yaml")


def test_paper_profile_rejects_demo_backends() -> None:
    with pytest.raises(ValidationError, match="paper_grade"):
        IndicScribeConfig(profile="paper")


def test_bbox_and_sample_geometry_validation(sample_image: Path) -> None:
    bbox = BBox(xmin=1, ymin=2, xmax=11, ymax=8)
    assert (bbox.width, bbox.height, bbox.area) == (10, 6, 60)
    with pytest.raises(ValidationError):
        BBox(xmin=2, ymin=0, xmax=1, ymax=4)
    with pytest.raises(ValidationError, match="four"):
        CanonicalSample(
            sample_id="bad",
            path=sample_image,
            dataset_id="d",
            sample_type=SampleType.PAGE,
            script=ScriptLabel.BENGALI,
            bbox_xmin=0,
        )


def test_unicode_raw_nfc_and_graphemes(sample_image: Path) -> None:
    raw = "e\u0301"
    sample = CanonicalSample(
        sample_id="page",
        path=sample_image,
        dataset_id="d",
        sample_type=SampleType.PAGE,
        script=ScriptLabel.LATIN,
        transcription_raw=raw,
    )
    assert sample.transcription_raw == raw
    assert sample.transcription_nfc == "é"
    assert canonical_equivalent(raw, "é")
    assert normalize_nfc(raw) == "é"
    assert normalize_nfkc("①") == "1"
    assert tokenize("कि", "grapheme") == ["कि"]
    assert tokenize("कि", "codepoint") == ["क", "ि"]
    normalized, operations = normalize_whitespace(" a \t b\n")
    assert normalized == "a b"
    assert operations


def test_ctc_tokenizer_contract() -> None:
    tokenizer = CTCTokenizer.from_texts(["বাংলা", "भारत"], mode="grapheme")
    encoded = tokenizer.encode("বাংলা")
    assert tokenizer.decode([tokenizer.blank_id, *encoded, encoded[-1]]) == "বাংলা"
    assert tokenizer.unknown_id != tokenizer.blank_id
    assert tokenizer.encode("🙂") == [tokenizer.unknown_id]
    metadata = tokenizer.to_metadata()
    assert metadata["mode"] == "grapheme"
    with pytest.raises(ValueError, match="reserved"):
        CTCTokenizer(tokens=("<blank>",))


def test_script_probability_schema_requires_complete_simplex() -> None:
    probabilities = {label: 0.0 for label in ScriptLabel}
    probabilities[ScriptLabel.BENGALI] = 1.0
    prediction = ScriptPrediction(
        sample_id="x",
        probabilities=probabilities,
        predicted_script=ScriptLabel.BENGALI,
        calibrated=True,
    )
    assert sum(prediction.probabilities.values()) == 1.0
    probabilities.pop(ScriptLabel.UNKNOWN)
    with pytest.raises(ValidationError, match="every script"):
        ScriptPrediction(
            sample_id="x",
            probabilities=probabilities,
            predicted_script=ScriptLabel.BENGALI,
            calibrated=False,
        )


def test_bad_nfc_is_rejected(sample_image: Path) -> None:
    with pytest.raises(ValidationError, match="NFC"):
        CanonicalSample(
            sample_id="page",
            path=sample_image,
            dataset_id="d",
            sample_type=SampleType.PAGE,
            script=ScriptLabel.LATIN,
            transcription_raw="e\u0301",
            transcription_nfc=unicodedata.normalize("NFD", "é"),
        )
