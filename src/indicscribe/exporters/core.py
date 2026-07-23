# SPDX-License-Identifier: Apache-2.0
"""Hierarchy-preserving, Unicode-safe OCR export implementations."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

from indicscribe.exceptions import OptionalDependencyError
from indicscribe.schemas import CanonicalSample, RouteAction, RoutingDecision, SampleType
from indicscribe.utils import atomic_write_bytes, atomic_write_text

ALTO_NAMESPACE = "http://www.loc.gov/standards/alto/ns-v4#"


def _by_page(samples: list[CanonicalSample]) -> dict[str, list[CanonicalSample]]:
    result: dict[str, list[CanonicalSample]] = defaultdict(list)
    for sample in samples:
        page_id = sample.page_id or (
            sample.sample_id if sample.sample_type is SampleType.PAGE else "unknown"
        )
        result[page_id].append(sample)
    return result


def export_text(
    decisions: list[RoutingDecision],
    samples: list[CanonicalSample],
    output_dir: Path,
) -> list[Path]:
    destination = output_dir / "text"
    decision_by_id = {decision.sample_id: decision for decision in decisions}
    paths: list[Path] = []
    for page_id, page_samples in sorted(_by_page(samples).items()):
        words = sorted(
            [sample for sample in page_samples if sample.sample_type is SampleType.WORD],
            key=lambda sample: (
                sample.line_id or "",
                sample.reading_order if sample.reading_order is not None else 10**9,
            ),
        )
        lines: dict[str, list[str]] = defaultdict(list)
        for sample in words:
            decision = decision_by_id.get(sample.sample_id)
            if decision is None or decision.prediction is None:
                text = f"[{decision.outcome.value if decision else 'missing'}]"
            else:
                text = decision.prediction.hypothesis_rescored or decision.prediction.hypothesis_nfc
            lines[sample.line_id or "unassigned"].append(text)
        path = destination / f"{_safe_name(page_id)}.txt"
        atomic_write_text(path, "\n".join(" ".join(tokens) for tokens in lines.values()) + "\n")
        paths.append(path)
    return paths


def export_jsonl(
    decisions: list[RoutingDecision],
    samples: list[CanonicalSample],
    output_dir: Path,
) -> Path:
    path = output_dir / "jsonl" / "predictions.jsonl"
    decision_by_id = {decision.sample_id: decision for decision in decisions}
    lines: list[str] = []
    for sample in sorted(samples, key=lambda item: item.sample_id):
        if sample.sample_type is not SampleType.WORD:
            continue
        decision = decision_by_id.get(sample.sample_id)
        payload = {
            "schema_version": "1.0",
            "sample_id": sample.sample_id,
            "dataset_id": sample.dataset_id,
            "page_id": sample.page_id,
            "line_id": sample.line_id,
            "word_id": sample.word_id,
            "geometry": sample.bbox.model_dump(mode="json") if sample.bbox else None,
            "reading_order": sample.reading_order,
            "script": sample.script.value,
            "route": decision.model_dump(mode="json") if decision else None,
            "provenance": {
                "source_hash": sample.source_hash,
                "source_version": sample.source_version,
                "license": sample.license,
            },
        }
        lines.append(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))
    return path


def export_alto(
    decisions: list[RoutingDecision],
    samples: list[CanonicalSample],
    output_dir: Path,
) -> list[Path]:
    ElementTree.register_namespace("", ALTO_NAMESPACE)
    destination = output_dir / "alto"
    decision_by_id = {decision.sample_id: decision for decision in decisions}
    paths: list[Path] = []
    for page_id, page_samples in sorted(_by_page(samples).items()):
        page = next(
            (sample for sample in page_samples if sample.sample_type is SampleType.PAGE),
            None,
        )
        root = ElementTree.Element(f"{{{ALTO_NAMESPACE}}}alto")
        description = ElementTree.SubElement(root, f"{{{ALTO_NAMESPACE}}}Description")
        measurement = ElementTree.SubElement(description, f"{{{ALTO_NAMESPACE}}}MeasurementUnit")
        measurement.text = "pixel"
        layout = ElementTree.SubElement(root, f"{{{ALTO_NAMESPACE}}}Layout")
        page_element = ElementTree.SubElement(
            layout,
            f"{{{ALTO_NAMESPACE}}}Page",
            {
                "ID": _safe_name(page_id),
                "WIDTH": str(page.width if page and page.width else 0),
                "HEIGHT": str(page.height if page and page.height else 0),
            },
        )
        print_space = ElementTree.SubElement(page_element, f"{{{ALTO_NAMESPACE}}}PrintSpace")
        lines: dict[str, list[CanonicalSample]] = defaultdict(list)
        for sample in page_samples:
            if sample.sample_type is SampleType.WORD:
                lines[sample.line_id or "unassigned"].append(sample)
        for line_id, words in sorted(lines.items()):
            text_line = ElementTree.SubElement(
                print_space,
                f"{{{ALTO_NAMESPACE}}}TextLine",
                {"ID": _safe_name(line_id)},
            )
            for word in sorted(words, key=lambda item: item.reading_order or 0):
                bbox = word.bbox
                if bbox is None:
                    continue
                decision = decision_by_id.get(word.sample_id)
                prediction = decision.prediction if decision else None
                content = (
                    prediction.hypothesis_rescored or prediction.hypothesis_nfc
                    if prediction
                    else ""
                )
                attributes = {
                    "ID": _safe_name(word.sample_id),
                    "CONTENT": content,
                    "HPOS": str(round(bbox.xmin)),
                    "VPOS": str(round(bbox.ymin)),
                    "WIDTH": str(round(bbox.width)),
                    "HEIGHT": str(round(bbox.height)),
                    "WC": f"{decision.confidence if decision else 0.0:.6f}",
                }
                if decision and decision.action is RouteAction.ABSTAIN:
                    attributes["SUBS_TYPE"] = decision.outcome.value
                ElementTree.SubElement(text_line, f"{{{ALTO_NAMESPACE}}}String", attributes)
        payload = ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)
        path = destination / f"{_safe_name(page_id)}.xml"
        atomic_write_bytes(path, payload)
        paths.append(path)
    return paths


def export_hocr(
    decisions: list[RoutingDecision],
    samples: list[CanonicalSample],
    output_dir: Path,
) -> list[Path]:
    from html import escape

    decision_by_id = {decision.sample_id: decision for decision in decisions}
    paths: list[Path] = []
    for page_id, page_samples in sorted(_by_page(samples).items()):
        parts = [
            '<!doctype html><html><head><meta charset="utf-8"><title>IndicScribe hOCR</title></head><body>',
            f'<div class="ocr_page" id="{escape(_safe_name(page_id))}">',
        ]
        for sample in sorted(
            [item for item in page_samples if item.sample_type is SampleType.WORD],
            key=lambda item: (item.line_id or "", item.reading_order or 0),
        ):
            bbox = sample.bbox
            if bbox is None:
                continue
            decision = decision_by_id.get(sample.sample_id)
            prediction = decision.prediction if decision else None
            text = prediction.hypothesis_rescored or prediction.hypothesis_nfc if prediction else ""
            confidence = round((decision.confidence if decision else 0) * 100)
            title = (
                f"bbox {int(bbox.xmin)} {int(bbox.ymin)} {int(bbox.xmax)} {int(bbox.ymax)}; "
                f"x_wconf {confidence}; route {decision.outcome.value if decision else 'missing'}"
            )
            parts.append(
                f'<span class="ocrx_word" id="{escape(_safe_name(sample.sample_id))}" '
                f'title="{escape(title)}">{escape(text)}</span>'
            )
        parts.append("</div></body></html>")
        path = output_dir / "hocr" / f"{_safe_name(page_id)}.html"
        atomic_write_text(path, "\n".join(parts))
        paths.append(path)
    return paths


def export_searchable_pdf(
    decisions: list[RoutingDecision],
    samples: list[CanonicalSample],
    output_dir: Path,
) -> list[Path]:
    try:
        from reportlab.lib.utils import ImageReader
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.pdfgen.canvas import Canvas
    except ImportError as error:
        raise OptionalDependencyError(
            "Searchable PDF export requires: pip install 'indicscribe[pdf]'"
        ) from error
    decision_by_id = {decision.sample_id: decision for decision in decisions}
    assets = Path(__file__).parents[1] / "demo" / "assets"
    font_names = {
        "bengali": "IndicScribeBengali",
        "devanagari": "IndicScribeDevanagari",
    }
    for script, filename in {
        "bengali": "NotoSansBengali-Regular.ttf",
        "devanagari": "NotoSansDevanagari-Regular.ttf",
    }.items():
        font_path = assets / filename
        if font_path.is_file():
            pdfmetrics.registerFont(TTFont(font_names[script], font_path))
    paths: list[Path] = []
    for page_id, page_samples in sorted(_by_page(samples).items()):
        page = next(
            (sample for sample in page_samples if sample.sample_type is SampleType.PAGE),
            None,
        )
        if page is None or not page.width or not page.height:
            continue
        path = output_dir / "searchable_pdf" / f"{_safe_name(page_id)}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        canvas = Canvas(str(path), pagesize=(page.width, page.height))
        if page.path.suffix.lower() != ".pdf":
            canvas.drawImage(
                ImageReader(str(page.path)),
                0,
                0,
                width=page.width,
                height=page.height,
                preserveAspectRatio=False,
            )
        canvas.setFillAlpha(0)
        for sample in page_samples:
            if sample.sample_type is not SampleType.WORD or sample.bbox is None:
                continue
            decision = decision_by_id.get(sample.sample_id)
            if decision is None or decision.prediction is None:
                continue
            text = decision.prediction.hypothesis_rescored or decision.prediction.hypothesis_nfc
            font_name = font_names.get(sample.script.value, "Helvetica")
            canvas.setFont(font_name, max(4, sample.bbox.height * 0.7))
            canvas.drawString(sample.bbox.xmin, page.height - sample.bbox.ymax, text)
        canvas.save()
        paths.append(path)
    return paths


def export_all(
    decisions: list[RoutingDecision],
    samples: list[CanonicalSample],
    output_dir: Path,
    *,
    include_hocr: bool,
    include_searchable_pdf: bool,
) -> list[Path]:
    paths = export_text(decisions, samples, output_dir)
    paths.append(export_jsonl(decisions, samples, output_dir))
    paths.extend(export_alto(decisions, samples, output_dir))
    if include_hocr:
        paths.extend(export_hocr(decisions, samples, output_dir))
    if include_searchable_pdf:
        paths.extend(export_searchable_pdf(decisions, samples, output_dir))
    return paths


def _safe_name(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_" for character in value
    )
