from __future__ import annotations

import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import pytest
from typer.testing import CliRunner

import indicscribe.cli as cli_module
from indicscribe import IndicScribeConfig, IndicScribePipeline
from indicscribe.cli import app
from indicscribe.data.manifest import read_canonical_manifest
from indicscribe.exceptions import ConfigurationError
from indicscribe.pipeline import PipelineResult

SYNTHETIC_WARNING = "SYNTHETIC DEMO — NOT A SCIENTIFIC BENCHMARK"


@pytest.fixture(scope="module")
def completed_demo(tmp_path_factory: pytest.TempPathFactory) -> tuple[IndicScribeConfig, object]:
    root = tmp_path_factory.mktemp("demo")
    config = IndicScribeConfig(seed=1729)
    configured_input = root / "configured_input.json"
    configured_input.write_text("[]\n", encoding="utf-8")
    config.data.input_path = configured_input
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


def test_completed_preprocessing_cache_can_be_reloaded(
    completed_demo: tuple[IndicScribeConfig, object],
) -> None:
    config, result = completed_demo
    records = read_canonical_manifest(result.run_dir / "canonical_manifest.parquet")
    pipeline = IndicScribePipeline(config)
    images, qualities, transforms, rows = pipeline._load_preprocessed_cache(
        records,
        result.run_dir / "preprocessing_index.parquet",
    )
    expected = sum(record.sample_type.value in {"page", "word"} for record in records)
    assert len(images) == len(qualities) == len(transforms) == len(rows) == expected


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


def test_readable_console_progress_and_failure_are_privacy_safe(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = IndicScribeConfig(seed=1729)
    pipeline = IndicScribePipeline(config, console_progress=True)
    logger = pipeline._configure_logging(tmp_path)
    pipeline._run_dir = tmp_path
    pipeline._run_wall_start = 0.0
    pipeline._start_stage("ingest")
    for completed in range(101):
        pipeline._progress("ingest", "records", completed, 100)
    cli_module._emit_failure(RuntimeError("synthetic-writer-secret বাংলা"), pipeline)

    captured = capsys.readouterr()
    output = captured.out
    assert "[01/11] START ingest" in output
    assert "  0% (0/100)" in output
    assert "100% (100/100)" in output
    assert output.count("ingest | records") == 11
    assert "RUN FAILED | stage=ingest" in output
    assert "synthetic-writer-secret" not in output
    assert "বাংলা" not in output
    assert "synthetic-writer-secret" not in captured.err
    assert "বাংলা" not in captured.err
    log = (tmp_path / "run.log").read_text(encoding="utf-8")
    assert "RUN FAILED | stage=ingest" in log
    assert "synthetic-writer-secret" not in log
    for handler in logger.handlers:
        handler.close()


def test_cli_verbose_enables_pipeline_console_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, bool] = {}

    class FakePipeline:
        def __init__(
            self,
            config: IndicScribeConfig,
            *,
            console_progress: bool = False,
        ) -> None:
            observed["console_progress"] = console_progress

        def run(self, **_: object) -> PipelineResult:
            return PipelineResult(
                run_dir=tmp_path,
                report_path=tmp_path / "report.html",
                summary_path=tmp_path / "report_summary.json",
                manifest_path=tmp_path / "run_manifest.json",
                bundle_path=None,
                status="complete",
            )

        def log_failure(self, error: BaseException) -> None:
            raise AssertionError(f"Unexpected failure: {error}")

    monkeypatch.setattr(cli_module, "IndicScribePipeline", FakePipeline)
    result = CliRunner().invoke(
        cli_module.app,
        ["--verbose", "demo", "--output", str(tmp_path)],
    )
    assert result.exit_code == 0
    assert observed == {"console_progress": True}
