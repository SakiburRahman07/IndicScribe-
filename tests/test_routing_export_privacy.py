from __future__ import annotations

import json
import os
from pathlib import Path
from typing import ClassVar
from xml.etree import ElementTree

import numpy as np
import pytest

from indicscribe.config import RouterConfig
from indicscribe.exporters import export_all
from indicscribe.plugins import Recognizer
from indicscribe.postprocessing import (
    CharacterNgramLanguageRescorer,
    postprocess_prediction,
)
from indicscribe.privacy import (
    escape_report_text,
    load_or_create_key,
    pseudonymize,
    redact_transcription,
)
from indicscribe.provenance import hash_if_present, write_run_manifest
from indicscribe.routing import UncertaintyRouter
from indicscribe.schemas import (
    PluginMetadata,
    QualityMetrics,
    RecognitionPrediction,
    RouteAction,
    RouteOutcome,
    RoutingDecision,
    ScriptLabel,
    ScriptPrediction,
)
from indicscribe.utils import (
    atomic_write_json,
    atomic_write_text,
    ensure_within,
    file_inventory,
    hash_mapping,
    sha256_file,
)


class DummyRecognizer:
    preprocessing_contract: ClassVar[dict[str, object]] = {"height": 32}
    plugin_metadata: ClassVar[PluginMetadata] = PluginMetadata(
        implementation_version="test",
        supported_scripts=[ScriptLabel.BENGALI, ScriptLabel.DEVANAGARI],
        code_license="test-only",
    )

    def __init__(self, name: str, confidence: float) -> None:
        self.recognizer_id = name
        self.supported_scripts = (ScriptLabel.BENGALI, ScriptLabel.DEVANAGARI)
        self.confidence = confidence

    def fit(self, records: object, validation: object) -> dict[str, object]:
        return {}

    def predict_batch(
        self, images: list[np.ndarray], sample_ids: list[str]
    ) -> list[RecognitionPrediction]:
        return [
            RecognitionPrediction(
                sample_id=sample_id,
                model_id=self.recognizer_id,
                hypothesis_raw="বাংলা",
                hypothesis_nfc="বাংলা",
                sequence_score=-0.1,
                calibrated_confidence=self.confidence,
            )
            for sample_id in sample_ids
        ]

    def save_checkpoint(self, path: Path) -> None:
        path.write_bytes(b"x")

    def load_checkpoint(self, path: Path) -> None:
        assert path.is_file()

    def tokenizer_metadata(self) -> dict[str, object]:
        return {}

    def device_metadata(self) -> dict[str, object]:
        return {"device": "cpu"}


def _script_prediction(
    sample_id: str = "word-1",
    top: ScriptLabel = ScriptLabel.BENGALI,
    probability: float = 0.9,
) -> ScriptPrediction:
    remainder = (1 - probability) / (len(ScriptLabel) - 1)
    values = {label: remainder for label in ScriptLabel}
    values[top] = probability
    return ScriptPrediction(
        sample_id=sample_id,
        probabilities=values,
        predicted_script=top,
        calibrated=True,
    )


def _quality(value: float = 0.8) -> QualityMetrics:
    return QualityMetrics(
        blur=1,
        contrast=1,
        skew_degrees=0,
        clipping=0,
        foreground_ratio=0.1,
        resolution=64,
        illumination_variation=0,
        composite=value,
    )


def test_recognizer_protocol_and_route_branches() -> None:
    models = {
        "bengali": DummyRecognizer("bn", 0.8),
        "devanagari": DummyRecognizer("dv", 0.7),
        "joint": DummyRecognizer("joint", 0.75),
    }
    assert isinstance(models["bengali"], Recognizer)
    router = UncertaintyRouter(RouterConfig(), models, threshold_version="hash")
    selected = router.route(np.zeros((10, 10)), _script_prediction(), _quality())
    assert selected.outcome is RouteOutcome.BENGALI_SELECTED
    assert selected.action is RouteAction.SELECT_MODEL
    assert selected.prediction is not None
    low_quality = router.route(np.zeros((10, 10)), _script_prediction(), _quality(0))
    assert low_quality.outcome is RouteOutcome.LOW_QUALITY
    unsupported = router.route(
        np.zeros((10, 10)),
        _script_prediction(top=ScriptLabel.LATIN),
        _quality(),
    )
    assert unsupported.outcome is RouteOutcome.UNSUPPORTED_SCRIPT
    mixed = router.route(
        np.zeros((10, 10)),
        _script_prediction(top=ScriptLabel.MIXED),
        _quality(),
    )
    assert mixed.outcome is RouteOutcome.JOINT_SELECTED


def test_ambiguous_route_compares_and_can_abstain() -> None:
    models = {
        "bengali": DummyRecognizer("bn", 0.3),
        "devanagari": DummyRecognizer("dv", 0.4),
    }
    router = UncertaintyRouter(
        RouterConfig(script_threshold=0.9, abstain_threshold=0.6),
        models,
        threshold_version="v",
    )
    decision = router.route(
        np.zeros((4, 4)),
        _script_prediction(probability=0.4),
        _quality(),
    )
    assert decision.action is RouteAction.ABSTAIN
    assert decision.candidate_models == ["bengali", "devanagari"]


def test_postprocessing_keeps_raw_immutable() -> None:
    raw = " e\u0301  "
    prediction = RecognitionPrediction(
        sample_id="x",
        model_id="m",
        hypothesis_raw=raw,
        hypothesis_nfc=raw,
        sequence_score=0,
    )
    result = postprocess_prediction(
        prediction,
        whitespace=True,
        punctuation_map={"é": "e"},
    )
    assert result.hypothesis_raw == raw
    assert result.hypothesis_nfc != result.hypothesis_raw
    assert result.hypothesis_rescored == "e"
    assert len(result.operation_log) == 3


def test_local_ngram_rescorer_uses_only_fitted_text() -> None:
    rescorer = CharacterNgramLanguageRescorer(order=2)
    rescorer.fit(["বাংলা বাংলা", "বাংলা লেখা"])
    selected, gain = rescorer.rescore(["অজানা", "বাংলা"])
    assert selected == "বাংলা"
    assert gain > 0
    with pytest.raises(ValueError, match="At least one"):
        rescorer.rescore([])


def test_exporters_produce_valid_unicode_and_xml(tmp_path: Path, page_and_word: list) -> None:
    prediction = RecognitionPrediction(
        sample_id="word-1",
        model_id="fixture",
        hypothesis_raw="বাংলা",
        hypothesis_nfc="বাংলা",
        sequence_score=0,
        calibrated_confidence=0.9,
    )
    decision = RoutingDecision(
        sample_id="word-1",
        action=RouteAction.SELECT_MODEL,
        outcome=RouteOutcome.BENGALI_SELECTED,
        candidate_models=["bengali"],
        selected_model="fixture",
        selected_script=ScriptLabel.BENGALI,
        confidence=0.9,
        reason_codes=["test"],
        threshold_version="v",
        prediction=prediction,
    )
    paths = export_all(
        [decision],
        page_and_word,
        tmp_path,
        include_hocr=True,
        include_searchable_pdf=False,
    )
    assert any(path.suffix == ".txt" for path in paths)
    jsonl = tmp_path / "jsonl" / "predictions.jsonl"
    payload = json.loads(jsonl.read_text(encoding="utf-8"))
    assert payload["route"]["prediction"]["hypothesis_nfc"] == "বাংলা"
    xml = next((tmp_path / "alto").glob("*.xml"))
    ElementTree.parse(xml)
    hocr = next((tmp_path / "hocr").glob("*.html"))
    assert "বাংলা" in hocr.read_text(encoding="utf-8")


def test_optional_searchable_pdf_export(tmp_path: Path, page_and_word: list) -> None:
    pytest.importorskip("reportlab")
    prediction = RecognitionPrediction(
        sample_id="word-1",
        model_id="fixture",
        hypothesis_raw="বাংলা",
        hypothesis_nfc="বাংলা",
        sequence_score=0,
        calibrated_confidence=0.9,
    )
    decision = RoutingDecision(
        sample_id="word-1",
        action=RouteAction.SELECT_MODEL,
        outcome=RouteOutcome.BENGALI_SELECTED,
        candidate_models=["bengali"],
        selected_model="fixture",
        selected_script=ScriptLabel.BENGALI,
        confidence=0.9,
        reason_codes=["test"],
        threshold_version="v",
        prediction=prediction,
    )
    paths = export_all(
        [decision],
        page_and_word,
        tmp_path,
        include_hocr=False,
        include_searchable_pdf=True,
    )
    pdfs = [path for path in paths if path.suffix == ".pdf"]
    assert pdfs and pdfs[0].read_bytes().startswith(b"%PDF")


def test_privacy_key_permissions_and_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("INDICSCRIBE_ID_KEY", raising=False)
    key, warning = load_or_create_key(tmp_path)
    assert warning
    assert len(key) >= 32
    assert pseudonymize("writer-7", key) == pseudonymize("writer-7", key)
    assert "writer-7" not in pseudonymize("writer-7", key)
    assert escape_report_text("<script>") == "&lt;script&gt;"
    assert redact_transcription("secret", True) == "[REDACTED]"
    assert redact_transcription("public", False) == "public"
    if os.name != "nt":
        assert (tmp_path / ".id_key").stat().st_mode & 0o077 == 0


def test_hashes_atomic_writes_and_manifest(tmp_path: Path) -> None:
    atomic_write_text(tmp_path / "a.txt", "hello")
    atomic_write_json(tmp_path / "b.json", {"x": 1})
    assert sha256_file(tmp_path / "a.txt") == hash_if_present(tmp_path / "a.txt")
    assert hash_mapping({"b": 2, "a": 1}) == hash_mapping({"a": 1, "b": 2})
    assert ensure_within(tmp_path / "a.txt", [tmp_path]).is_file()
    with pytest.raises(ValueError, match="outside"):
        ensure_within(Path("C:/outside"), [tmp_path])
    inventory = file_inventory(tmp_path)
    assert set(inventory) == {"a.txt", "b.json"}
    manifest_path = write_run_manifest(
        tmp_path,
        project_root=tmp_path,
        command=["test"],
        start_time="start",
        end_time="end",
        config={"profile": "demo"},
        config_hash="hash",
        seed=1,
        deterministic=True,
        datasets=[],
        usage_ledger=[],
        warnings=[],
        missing_experiments=[],
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert "run_manifest.json" not in manifest["artifact_hashes"]
