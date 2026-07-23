# SPDX-License-Identifier: Apache-2.0
"""Typer command-line interface for every reproducible pipeline stage."""

from __future__ import annotations

import importlib.util
import json
import platform
import sys
from pathlib import Path
from typing import Annotated

import typer

from indicscribe._version import __version__
from indicscribe.config import IndicScribeConfig, Profile
from indicscribe.exceptions import IndicScribeError
from indicscribe.pipeline import IndicScribePipeline, PipelineResult
from indicscribe.provenance import platform_manifest

app = typer.Typer(
    name="indicscribe",
    help="Reproducible, uncertainty-aware Bengali and Devanagari handwriting OCR.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)

ConfigPath = Annotated[Path, typer.Option("--config", exists=True, dir_okay=False, readable=True)]
_VERBOSE = False


def _emit_result(result: PipelineResult) -> None:
    typer.echo(f"status: {result.status}")
    typer.echo(f"run directory: {result.run_dir}")
    if result.report_path.is_file():
        typer.echo(f"report: {result.report_path}")
    if result.bundle_path is not None:
        typer.echo(f"bundle: {result.bundle_path}")


def _emit_failure(error: BaseException, pipeline: IndicScribePipeline | None) -> None:
    if pipeline is None:
        typer.echo(f"IndicScribe error: {error}", err=True)
        return
    pipeline.log_failure(error)
    typer.echo(
        f"IndicScribe error: {type(error).__name__}. "
        "See the RUN FAILED line and run.log for the failing stage.",
        err=True,
    )


def _execute(
    config_path: Path,
    stage: str | None,
    command: list[str],
    *,
    resume: Path | None = None,
) -> None:
    pipeline: IndicScribePipeline | None = None
    try:
        config = IndicScribeConfig.from_yaml(config_path)
        pipeline = IndicScribePipeline(config, console_progress=_VERBOSE)
        result = (
            pipeline.resume(resume, command=command)
            if resume is not None
            else pipeline.run(command=command, through_stage=stage)
        )
        _emit_result(result)
    except (IndicScribeError, ValueError, OSError, RuntimeError) as error:
        _emit_failure(error, pipeline)
        raise typer.Exit(code=2) from error


@app.callback(invoke_without_command=False)
def main(
    version: Annotated[
        bool,
        typer.Option("--version", help="Print the installed version and exit."),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Show stage-level progress."),
    ] = False,
) -> None:
    global _VERBOSE
    _VERBOSE = verbose
    if version:
        typer.echo(__version__)
        raise typer.Exit()


@app.command()
def doctor(
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON diagnostics.")] = False,
) -> None:
    """Inspect local runtime, optional features, and demo assets."""
    optional = {
        "ml": importlib.util.find_spec("torch") is not None,
        "report": importlib.util.find_spec("jinja2") is not None
        and importlib.util.find_spec("matplotlib") is not None,
        "pdf": importlib.util.find_spec("pypdfium2") is not None
        and importlib.util.find_spec("reportlab") is not None,
    }
    assets = Path(__file__).parent / "demo" / "assets"
    fonts = {
        name: (assets / name).is_file()
        for name in [
            "NotoSansBengali-Regular.ttf",
            "NotoSansDevanagari-Regular.ttf",
        ]
    }
    payload = {
        "status": "ok" if optional["report"] else "limited",
        "version": __version__,
        "python_supported": sys.version_info >= (3, 10),
        "platform": platform.platform(),
        "environment": platform_manifest(),
        "optional_extras": optional,
        "demo_fonts": fonts,
        "guidance": {
            "ml": "pip install 'indicscribe[ml]'",
            "report": "pip install 'indicscribe[report]'",
            "pdf": "pip install 'indicscribe[pdf]'",
        },
    }
    if json_output:
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        typer.echo(f"IndicScribe {__version__}")
        typer.echo(f"Python supported: {payload['python_supported']}")
        typer.echo(f"Optional extras: {optional}")
        typer.echo(f"Demo fonts: {fonts}")
        if not optional["report"]:
            typer.echo("Install report support with: pip install 'indicscribe[report]'")


@app.command()
def ingest(config: ConfigPath) -> None:
    """Ingest local annotations into lossless and canonical records."""
    _execute(config, "ingest", ["indicscribe", "ingest", "--config", str(config)])


@app.command()
def validate(config: ConfigPath) -> None:
    """Validate canonical data, geometry, provenance, and file access."""
    _execute(config, "validate", ["indicscribe", "validate", "--config", str(config)])


@app.command()
def split(config: ConfigPath) -> None:
    """Create and verify deterministic protected-group partitions."""
    _execute(config, "split", ["indicscribe", "split", "--config", str(config)])


@app.command()
def preprocess(config: ConfigPath) -> None:
    """Preprocess images and save invertible transform metadata."""
    _execute(config, "preprocess", ["indicscribe", "preprocess", "--config", str(config)])


@app.command("train-script")
def train_script(config: ConfigPath) -> None:
    """Train and calibrate the selected script classifier."""
    _execute(config, "train-script", ["indicscribe", "train-script", "--config", str(config)])


@app.command("train-recognizer")
def train_recognizer(config: ConfigPath) -> None:
    """Train recognizers using train/validation partitions only."""
    _execute(
        config,
        "train-recognizer",
        ["indicscribe", "train-recognizer", "--config", str(config)],
    )


@app.command()
def calibrate(config: ConfigPath) -> None:
    """Fit correctness calibration and routing thresholds."""
    _execute(config, "calibrate", ["indicscribe", "calibrate", "--config", str(config)])


@app.command()
def infer(config: ConfigPath) -> None:
    """Run script-aware routing and OCR inference."""
    _execute(config, "infer", ["indicscribe", "infer", "--config", str(config)])


@app.command()
def evaluate(config: ConfigPath) -> None:
    """Compute layout, recognition, calibration, and routing metrics."""
    _execute(config, "evaluate", ["indicscribe", "evaluate", "--config", str(config)])


@app.command()
def robustness(config: ConfigPath) -> None:
    """Evaluate controlled document degradations."""
    _execute(config, "robustness", ["indicscribe", "robustness", "--config", str(config)])


@app.command()
def report(config: ConfigPath) -> None:
    """Generate the escaped evidence-driven HTML report."""
    _execute(config, "report", ["indicscribe", "report", "--config", str(config)])


@app.command()
def run(
    config: ConfigPath,
    resume: Annotated[
        Path | None,
        typer.Option("--resume", exists=True, file_okay=False, help="Resume a compatible run."),
    ] = None,
) -> None:
    """Run the complete configured pipeline."""
    command = ["indicscribe", "run", "--config", str(config)]
    if resume is not None:
        command.extend(["--resume", str(resume)])
    _execute(config, None, command, resume=resume)


@app.command()
def demo(
    output: Annotated[Path, typer.Option("--output", file_okay=False)] = Path("outputs/demo"),
    seed: Annotated[int, typer.Option("--seed")] = 1729,
    overlays: Annotated[bool, typer.Option("--overlays/--no-overlays")] = True,
) -> None:
    """Run the CPU-only, network-independent synthetic demonstration."""
    config = IndicScribeConfig(seed=seed)
    config.output.root = output.expanduser().resolve()
    config.output.overlays = overlays
    config.report.title = "IndicScribe synthetic demonstration"
    pipeline = IndicScribePipeline(config, console_progress=_VERBOSE)
    try:
        result = pipeline.run(
            command=["indicscribe", "demo", "--output", str(output)]
        )
        _emit_result(result)
    except (IndicScribeError, ValueError, OSError, RuntimeError) as error:
        _emit_failure(error, pipeline)
        raise typer.Exit(code=2) from error


@app.command("reproduce-paper")
def reproduce_paper(config: ConfigPath) -> None:
    """Run a strict paper profile; refuse missing data or provenance."""
    pipeline: IndicScribePipeline | None = None
    try:
        resolved = IndicScribeConfig.from_yaml(config)
        if resolved.profile is not Profile.PAPER:
            raise ValueError("reproduce-paper requires profile: paper")
        pipeline = IndicScribePipeline(resolved, console_progress=_VERBOSE)
        result = pipeline.run(
            command=["indicscribe", "reproduce-paper", "--config", str(config)]
        )
        _emit_result(result)
    except (IndicScribeError, ValueError, OSError, RuntimeError) as error:
        _emit_failure(error, pipeline)
        raise typer.Exit(code=2) from error


if __name__ == "__main__":
    app()
