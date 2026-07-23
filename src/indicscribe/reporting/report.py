# SPDX-License-Identifier: Apache-2.0
"""Generate a self-contained report and external figure copies."""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any

import numpy as np

from indicscribe.demo import DEMO_WARNING
from indicscribe.exceptions import OptionalDependencyError
from indicscribe.utils import atomic_write_json, atomic_write_text

TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<style>
:root { color-scheme: light; --ink:#132238; --muted:#526071; --accent:#8f2d56; --paper:#fbfaf7; --line:#d9dce2; }
body { margin:0; font:15px/1.55 system-ui,sans-serif; color:var(--ink); background:#eef1f4; }
main { max-width:1080px; margin:24px auto; padding:36px; background:var(--paper); box-shadow:0 4px 24px #0002; }
h1,h2 { line-height:1.2; } h1 { margin-top:0; } h2 { border-bottom:1px solid var(--line); padding-bottom:6px; margin-top:32px; }
.warning { padding:14px 18px; border:2px solid var(--accent); background:#fff1f5; font-weight:750; }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; }
.card { border:1px solid var(--line); border-radius:8px; padding:14px; background:white; }
.value { font-size:1.6rem; font-weight:750; }
table { border-collapse:collapse; width:100%; } th,td { border:1px solid var(--line); padding:7px; text-align:left; }
th { background:#f0f2f5; } img { max-width:100%; height:auto; } code { overflow-wrap:anywhere; }
.muted { color:var(--muted); } details { margin:12px 0; } footer { margin-top:36px; color:var(--muted); }
</style></head><body><main>
{% if warning %}<p class="warning">{{ warning }}</p>{% endif %}
<h1>{{ title }}</h1>
<p>{{ status }}</p>
<div class="grid">
 <div class="card"><div class="value">{{ recognition.sample_count }}</div><div>evaluated word samples</div></div>
 <div class="card"><div class="value">{{ recognition.nfc_grapheme_cer|fmt }}</div><div>NFC grapheme CER</div></div>
 <div class="card"><div class="value">{{ routing.abstention_rate|pct }}</div><div>abstention rate</div></div>
 <div class="card"><div class="value">{{ selective.aurc|fmt }}</div><div>area under risk-coverage</div></div>
</div>
<h2>Dataset provenance and permitted claims</h2>
<table><tr><th>Dataset</th><th>Version</th><th>License</th><th>Permitted claims</th></tr>
{% for dataset in datasets %}<tr><td>{{ dataset.dataset_id }}</td><td>{{ dataset.version }}</td><td>{{ dataset.license }}</td><td>{{ dataset.permitted_claims|join(", ") }}</td></tr>{% endfor %}
</table>
{% if profile == "demo" %}<p class="muted">Real Bengali and Devanagari experiments: NOT RUN — licensed datasets were not supplied.</p>{% endif %}
<h2>Split integrity</h2>
<p>Integrity valid: <strong>{{ split.valid }}</strong>. Counts: {{ split.actual_counts }}</p>
<p>Ratio deviations are reported rather than breaking protected groups: {{ split.ratio_deviation }}</p>
<h2>Recognition</h2>
<table><tr><th>Representation</th><th>Code-point CER</th><th>Grapheme CER</th><th>WER</th><th>Exact accuracy</th></tr>
<tr><td>Raw recognizer output</td><td>{{ recognition.raw_codepoint_cer|fmt }}</td><td>{{ recognition.raw_grapheme_cer|fmt }}</td><td>{{ recognition.raw_wer|fmt }}</td><td>{{ recognition.raw_exact_accuracy|pct }}</td></tr>
<tr><td>NFC output</td><td>{{ recognition.nfc_codepoint_cer|fmt }}</td><td>{{ recognition.nfc_grapheme_cer|fmt }}</td><td>{{ recognition.nfc_wer|fmt }}</td><td>{{ recognition.nfc_exact_accuracy|pct }}</td></tr></table>
<h2>Routing and selective prediction</h2>
<p>Outcome counts: {{ routing.outcome_counts }}. Wrong-route rate: {{ routing.wrong_route_rate|pct }}.</p>
{% if figures.risk_coverage %}<img alt="Risk coverage curve" src="{{ figures.risk_coverage }}">{% endif %}
<h2>Script identification</h2>
<p>Macro-F1: {{ script_metrics.macro_f1|fmt }}; accuracy: {{ script_metrics.accuracy|pct }};
Brier score: {{ script_metrics.multiclass_brier|fmt }}; NLL: {{ script_metrics.nll|fmt }}.</p>
{% if figures.script_confusion %}<img alt="Script confusion matrix" src="{{ figures.script_confusion }}">{% endif %}
<h2>Calibration</h2>
<p>Method: {{ calibration.method }}; calibration samples: {{ calibration.sample_count }}; ECE: {{ calibration.ece|fmt }}; Brier: {{ calibration.brier|fmt }}.</p>
{% if figures.reliability %}<img alt="Reliability diagram" src="{{ figures.reliability }}">{% endif %}
<h2>Layout and robustness</h2>
<p>Layout metrics are reported only for pages carrying compatible word geometry. {{ layout }}</p>
{% if figures.robustness %}<img alt="Robustness profile" src="{{ figures.robustness }}">{% endif %}
<h2>Stage-level attribution</h2>
<p>{{ attribution_summary }}</p>
<p>Group-aware paired analysis: {{ statistical_analysis }}</p>
<h2>Efficiency and reproducibility</h2>
<p>{{ efficiency }}</p>
<p>Configuration hash: <code>{{ config_hash }}</code>; seed: <code>{{ seed }}</code>; command: <code>{{ command }}</code>.</p>
<h2>Limitations and omitted experiments</h2>
<ul>{% for item in missing_experiments %}<li>{{ item }}</li>{% endfor %}</ul>
<footer>IndicScribe is research software for assisted transcription. It is not a forensic, legal, identity-verification, clinical, or authorship system.</footer>
</main></body></html>"""


def _format_number(value: Any) -> str:
    if value is None:
        return "not available"
    if isinstance(value, (int, float)):
        return f"{value:.4f}"
    return str(value)


def _format_percent(value: Any) -> str:
    if value is None:
        return "not available"
    return f"{100 * float(value):.1f}%"


def _figure_data_uri(figure: Any, path: Path) -> str:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=140, bbox_inches="tight")
    payload = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return f"data:image/png;base64,{base64.b64encode(payload).decode('ascii')}"


def _make_figures(
    run_dir: Path,
    calibration: dict[str, Any],
    selective: dict[str, Any],
    robustness_rows: list[dict[str, Any]],
    script_metrics: dict[str, Any],
) -> dict[str, str | None]:
    matplotlib_cache = run_dir / ".matplotlib"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise OptionalDependencyError(
            "HTML figures require the report extra: pip install 'indicscribe[report]'"
        ) from error
    figure_dir = run_dir / "figures"
    figures: dict[str, str | None] = {
        "risk_coverage": None,
        "reliability": None,
        "robustness": None,
        "script_confusion": None,
    }
    curve = selective.get("curve", [])
    if curve:
        figure, axis = plt.subplots(figsize=(6, 3.5))
        axis.plot(
            [row["coverage"] for row in curve], [row["risk"] for row in curve], color="#8f2d56"
        )
        axis.set(xlabel="Automation coverage", ylabel="Selective risk", xlim=(0, 1))
        axis.grid(alpha=0.25)
        figures["risk_coverage"] = _figure_data_uri(figure, figure_dir / "risk_coverage.png")
        plt.close(figure)
    reliability = calibration.get("reliability", [])
    if reliability:
        figure, axis = plt.subplots(figsize=(5, 4))
        axis.plot([0, 1], [0, 1], "--", color="#8a929d")
        axis.plot(
            [row["confidence"] for row in reliability],
            [row["accuracy"] for row in reliability],
            marker="o",
            color="#0f6b6d",
        )
        axis.set(xlabel="Mean confidence", ylabel="Observed accuracy", xlim=(0, 1), ylim=(0, 1))
        axis.grid(alpha=0.25)
        figures["reliability"] = _figure_data_uri(figure, figure_dir / "reliability.png")
        plt.close(figure)
    if robustness_rows:
        grouped: dict[str, list[tuple[int, float]]] = {}
        for row in robustness_rows:
            grouped.setdefault(str(row["degradation"]), []).append(
                (int(row["severity"]), float(row["grapheme_cer"]))
            )
        figure, axis = plt.subplots(figsize=(7, 4))
        for name, values in sorted(grouped.items()):
            severity_values = sorted(values)
            axis.plot(
                [item[0] for item in severity_values],
                [item[1] for item in severity_values],
                marker="o",
                label=name,
            )
        axis.set(xlabel="Severity", ylabel="Grapheme CER", xticks=[0, 1, 2, 3, 4])
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        figures["robustness"] = _figure_data_uri(figure, figure_dir / "robustness.png")
        plt.close(figure)
    matrix = np.asarray(script_metrics.get("confusion_matrix", []))
    classes = script_metrics.get("classes", [])
    if matrix.size and classes:
        figure, axis = plt.subplots(figsize=(6, 5))
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        axis.set_yticks(range(len(classes)), classes)
        axis.set(xlabel="Predicted", ylabel="Reference")
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                axis.text(
                    column_index,
                    row_index,
                    str(matrix[row_index, column_index]),
                    ha="center",
                    va="center",
                )
        figure.colorbar(image, ax=axis, fraction=0.046)
        figures["script_confusion"] = _figure_data_uri(
            figure,
            figure_dir / "script_confusion.png",
        )
        plt.close(figure)
    return figures


def create_report(
    run_dir: Path,
    *,
    title: str,
    datasets: list[dict[str, Any]],
    split: dict[str, Any],
    recognition: dict[str, Any],
    routing: dict[str, Any],
    script_metrics: dict[str, Any],
    calibration: dict[str, Any],
    selective: dict[str, Any],
    layout: dict[str, Any],
    robustness_rows: list[dict[str, Any]],
    attribution_summary: dict[str, Any],
    statistical_analysis: dict[str, Any],
    efficiency: dict[str, Any],
    config_hash: str,
    seed: int,
    command: list[str],
    missing_experiments: list[str],
    profile: str,
) -> tuple[Path, Path]:
    """Render escaped HTML and a compact machine-readable summary."""
    try:
        from jinja2 import BaseLoader, Environment, StrictUndefined, select_autoescape
    except ImportError as error:
        raise OptionalDependencyError(
            "HTML reports require the report extra: pip install 'indicscribe[report]'"
        ) from error
    figures = _make_figures(
        run_dir,
        calibration,
        selective,
        robustness_rows,
        script_metrics,
    )
    environment = Environment(
        loader=BaseLoader(),
        autoescape=select_autoescape(default=True),
        undefined=StrictUndefined,
    )
    environment.filters["fmt"] = _format_number
    environment.filters["pct"] = _format_percent
    html = environment.from_string(TEMPLATE).render(
        title=title,
        warning=DEMO_WARNING if profile == "demo" else None,
        profile=profile,
        status=(
            "Completed synthetic end-to-end run with actual generated predictions and metrics."
            if profile == "demo"
            else "Completed local-data run; all displayed values were computed from saved artifacts."
        ),
        datasets=datasets,
        split=split,
        recognition=recognition,
        routing=routing,
        script_metrics=script_metrics,
        calibration=calibration,
        selective=selective,
        layout=layout,
        figures=figures,
        attribution_summary=attribution_summary,
        statistical_analysis=statistical_analysis,
        efficiency=efficiency,
        config_hash=config_hash,
        seed=seed,
        command=" ".join(command),
        missing_experiments=missing_experiments,
    )
    report_path = run_dir / "report.html"
    atomic_write_text(report_path, html)
    summary = {
        "warning": DEMO_WARNING if profile == "demo" else None,
        "status": "completed",
        "profile": profile,
        "recognition": recognition,
        "routing": routing,
        "script_identification": script_metrics,
        "calibration": {key: value for key, value in calibration.items() if key != "reliability"},
        "selective_prediction": {
            "aurc": selective.get("aurc"),
            "fixed_coverages": selective.get("fixed_coverages"),
        },
        "layout": layout,
        "statistical_analysis": statistical_analysis,
        "efficiency": efficiency,
        "config_hash": config_hash,
        "real_experiments": {
            "banglawriting": (
                "not run"
                if any("BanglaWriting" in item for item in missing_experiments)
                else "run in this artifact"
            ),
            "iiit_hw_dev": (
                "not run"
                if any("IIIT-HW-Dev" in item for item in missing_experiments)
                else "run in this artifact"
            ),
        },
        "unavailable_experiments": missing_experiments,
    }
    summary_path = run_dir / "report_summary.json"
    atomic_write_json(summary_path, summary)
    return report_path, summary_path
