from __future__ import annotations

import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import pytest
from typer.testing import CliRunner

from indicscribe import IndicScribeConfig, IndicScribePipeline
from indicscribe.cli import app
from indicscribe.exceptions import ConfigurationError

SYNTHETIC_WARNING = "SYNTHETIC DEMO — NOT A SCIENTIFIC BENCHMARK"


@pytest.fixture(scope="module")
def completed_demo(tmp_path_factory: pytest.TempPathFactory) -> tuple[IndicScribeConfig, object]:
    root = tmp_path_factory.mktemp("demo")
    config = IndicScribeConfig(seed=1729)
    config.output.root = root
    config.output.overlays = True
    config.robustness.degradations = ["gaussian_blur"]
    config.robustness.severities = [0, 2]
    result = IndicScribePipeline(config).run(command=["pytest", "demo"])
    return config, result


def test_full_demo_artifact_contract(completed_demo: tuple[IndicScribeConfig, object]) -> None:
    _, result = completed_demo
    run_dir: Path = result.run_dir
    required = {
        "raw_import.parquet",
        "canonical_manifest.parquet",
        "dataset_catalog.json",
        "manifest_validation.json",
        "split_integrity.json",
        "partition_access_ledger.json",
        "script_metrics.json",
        "calibration_metrics.json",
        "recognition_metrics.json",
        "routing_metrics.json",
        "selective_metrics.json",
        "robustness_metrics.json",
        "predictions.jsonl",
        "report.html",
        "report_summary.json",
        "run_manifest.json",
    }
    assert not required - {path.name for path in run_dir.iterdir()}
    assert result.status == "complete"
    assert result.bundle_path and result.bundle_path.is_file()
    summary = json.loads((run_dir / "report_summary.json").read_text(encoding="utf-8"))
    assert SYNTHETIC_WARNING in json.dumps(summary, ensure_ascii=False)
    assert summary["recognition"]["sample_count"] > 0
    assert summary["unavailable_experiments"]


def test_demo_exports_and_privacy(completed_demo: tuple[IndicScribeConfig, object]) -> None:
    _, result = completed_demo
    run_dir: Path = result.run_dir
    for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        json.loads(line)
    for path in (run_dir / "exports" / "alto").glob("*.xml"):
        ElementTree.parse(path)
    report = (run_dir / "report.html").read_text(encoding="utf-8")
    log = (run_dir / "run.log").read_text(encoding="utf-8")
    assert SYNTHETIC_WARNING in report
    assert "synthetic-writer-" not in report
    assert "synthetic-writer-" not in log
    with zipfile.ZipFile(result.bundle_path) as archive:
        names = archive.namelist()
    assert all(not name.endswith(".id_key") for name in names)


def test_stage_manifests_have_hash_contract(
    completed_demo: tuple[IndicScribeConfig, object],
) -> None:
    _, result = completed_demo
    stages = list((result.run_dir / ".stages").glob("*.json"))
    assert len(stages) == len(IndicScribePipeline.STAGES)
    for path in stages:
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["configuration_hash"]
        assert "input_hashes" in payload
        assert payload["artifact_hashes"]


def test_resume_completed_run(completed_demo: tuple[IndicScribeConfig, object]) -> None:
    config, result = completed_demo
    resumed = IndicScribePipeline(config).resume(result.run_dir)
    assert resumed.run_dir == result.run_dir
    changed = config.model_copy(deep=True)
    changed.seed = 42
    with pytest.raises(ConfigurationError, match="hash"):
        IndicScribePipeline(changed).resume(result.run_dir)


def test_cli_help_doctor_and_failure(tmp_path: Path) -> None:
    runner = CliRunner()
    help_result = runner.invoke(app, ["--help"])
    assert help_result.exit_code == 0
    assert "reproduce-paper" in help_result.output
    doctor = runner.invoke(app, ["doctor", "--json"])
    assert doctor.exit_code == 0
    assert json.loads(doctor.output)["python_supported"]
    missing = tmp_path / "missing.yaml"
    failure = runner.invoke(app, ["run", "--config", str(missing)])
    assert failure.exit_code != 0


def test_pipeline_result_public_paths(completed_demo: tuple[IndicScribeConfig, object]) -> None:
    _, result = completed_demo
    assert result.report_path == result.run_dir / "report.html"
    assert result.summary_path == result.run_dir / "report_summary.json"
    assert result.manifest_path == result.run_dir / "run_manifest.json"
