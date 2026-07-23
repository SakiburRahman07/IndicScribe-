# SPDX-License-Identifier: Apache-2.0
"""Generate measured synthetic pages with Unicode ground truth and geometry."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from indicscribe.schemas import (
    CanonicalSample,
    DatasetCapability,
    RawImportRecord,
    SampleType,
    ScriptLabel,
    SplitName,
)
from indicscribe.utils import (
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)

DEMO_WARNING = "SYNTHETIC DEMO — NOT A SCIENTIFIC BENCHMARK"


@dataclass(frozen=True)
class DemoWord:
    text: str
    script: ScriptLabel
    known: bool = True


BENGALI = [
    "বাংলা",
    "লেখা",
    "কলম",
    "নদী",
    "আলো",
    "পথ",
    "নতুন",
    "অজানা",
]
DEVANAGARI = [
    "हिन्दी",
    "लेखन",
    "कलम",
    "नदी",
    "प्रकाश",
    "पथ",
    "नया",
    "अज्ञात",
]
LATIN = ["OCR", "text", "Latin", "sample"]


def _asset_path(name: str) -> Path:
    return Path(__file__).parent / "assets" / name


def _font(script: ScriptLabel, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = {
        ScriptLabel.BENGALI: ["NotoSansBengali-Regular.ttf"],
        ScriptLabel.DEVANAGARI: ["NotoSansDevanagari-Regular.ttf"],
        ScriptLabel.LATIN: ["NotoSans-Regular.ttf", "NotoSansBengali-Regular.ttf"],
        ScriptLabel.MIXED: ["NotoSansBengali-Regular.ttf"],
    }.get(script, ["NotoSans-Regular.ttf"])
    for name in candidates:
        path = _asset_path(name)
        if path.is_file():
            layout_engine = (
                ImageFont.Layout.RAQM if features.check("raqm") else ImageFont.Layout.BASIC
            )
            return ImageFont.truetype(
                str(path),
                size=size,
                layout_engine=layout_engine,
            )
    return ImageFont.load_default()


def _render_word(
    word: DemoWord,
    *,
    rng: np.random.Generator,
    font_size: int = 42,
) -> Image.Image:
    if word.script is ScriptLabel.UNKNOWN:
        return Image.new("L", (130, 58), 255)
    if word.script is ScriptLabel.OTHER:
        symbol_canvas = np.full((58, 130), 255, dtype=np.uint8)
        for _ in range(4):
            center = (int(rng.integers(15, 115)), int(rng.integers(12, 46)))
            radius = int(rng.integers(4, 11))
            cv2.circle(symbol_canvas, center, radius, 20, 2)
        return Image.fromarray(symbol_canvas)
    if word.script is ScriptLabel.MIXED:
        segments = [
            (BENGALI[0], ScriptLabel.BENGALI),
            ("+", ScriptLabel.LATIN),
            (DEVANAGARI[0], ScriptLabel.DEVANAGARI),
        ]
        rendered = [_render_text(text, script, font_size) for text, script in segments]
        width = sum(item.width for item in rendered) + 12
        mixed_canvas = Image.new(
            "L",
            (width, max(item.height for item in rendered) + 8),
            255,
        )
        x = 4
        for item in rendered:
            mixed_canvas.paste(item, (x, 4))
            x += item.width + 2
        return mixed_canvas
    return _render_text(word.text, word.script, font_size)


def _render_text(text: str, script: ScriptLabel, font_size: int) -> Image.Image:
    font = _font(script, font_size)
    temporary = Image.new("L", (800, 120), 255)
    draw = ImageDraw.Draw(temporary)
    box = draw.textbbox((0, 0), text, font=font, stroke_width=1)
    width = int(max(24, box[2] - box[0] + 16))
    height = int(max(40, box[3] - box[1] + 16))
    canvas = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8 - box[0], 8 - box[1]),
        text,
        fill=20,
        font=font,
        stroke_width=1,
        stroke_fill=20,
    )
    return canvas


def _partition(index: int) -> SplitName:
    # Pages sharing the same synthetic form pattern stay in one partition.
    # This intentionally lets the splitter report ratio deviations instead
    # of leaking near-duplicate layouts across logical roles.
    remainder = index % 6
    if remainder in {0, 1, 2}:
        return SplitName.TRAIN
    if remainder == 5:
        return SplitName.VALIDATION
    if remainder == 3:
        return SplitName.CALIBRATION
    return SplitName.TEST


def _words_for_page(index: int, split: SplitName) -> list[list[DemoWord]]:
    if index % 6 == 0:
        return [
            [
                DemoWord(BENGALI[index % 6], ScriptLabel.BENGALI),
                DemoWord(LATIN[index % 4], ScriptLabel.LATIN),
            ],
            [
                DemoWord(DEVANAGARI[index % 6], ScriptLabel.DEVANAGARI),
                DemoWord("", ScriptLabel.MIXED),
            ],
        ]
    if index % 6 == 1:
        return [
            [
                DemoWord(BENGALI[(index + 1) % 6], ScriptLabel.BENGALI),
                DemoWord(BENGALI[(index + 2) % 6], ScriptLabel.BENGALI),
            ],
            [
                DemoWord(DEVANAGARI[(index + 1) % 6], ScriptLabel.DEVANAGARI),
                DemoWord(DEVANAGARI[(index + 2) % 6], ScriptLabel.DEVANAGARI),
            ],
        ]
    if index % 6 == 2:
        return [
            [DemoWord("", ScriptLabel.OTHER), DemoWord("", ScriptLabel.UNKNOWN)],
            [
                DemoWord(BENGALI[index % 6], ScriptLabel.BENGALI),
                DemoWord(DEVANAGARI[index % 6], ScriptLabel.DEVANAGARI),
            ],
        ]
    if index % 6 == 3:
        return [
            [
                DemoWord(BENGALI[(index // 6 + 3) % len(BENGALI)], ScriptLabel.BENGALI),
                DemoWord("", ScriptLabel.MIXED),
            ],
            [
                DemoWord(DEVANAGARI[(index // 6 + 3) % len(DEVANAGARI)], ScriptLabel.DEVANAGARI),
                DemoWord("", ScriptLabel.UNKNOWN),
            ],
        ]
    if index % 6 == 4:
        return [
            [
                DemoWord(BENGALI[(index + 4) % 6], ScriptLabel.BENGALI),
                DemoWord(DEVANAGARI[(index + 4) % 6], ScriptLabel.DEVANAGARI),
            ],
            [
                DemoWord(BENGALI[(index + 5) % 6], ScriptLabel.BENGALI),
                DemoWord(DEVANAGARI[(index + 5) % 6], ScriptLabel.DEVANAGARI),
            ],
        ]
    words = [
        [
            DemoWord(BENGALI[0], ScriptLabel.BENGALI),
            DemoWord(DEVANAGARI[0], ScriptLabel.DEVANAGARI),
        ],
        [
            DemoWord(BENGALI[1], ScriptLabel.BENGALI),
            DemoWord(DEVANAGARI[1], ScriptLabel.DEVANAGARI),
        ],
    ]
    if split in {SplitName.CALIBRATION, SplitName.TEST}:
        words[1] = [
            DemoWord(BENGALI[6 + (index % 2)], ScriptLabel.BENGALI, known=False),
            DemoWord(DEVANAGARI[6 + (index % 2)], ScriptLabel.DEVANAGARI, known=False),
        ]
    return words


def _degrade_page(image: np.ndarray, index: int, rng: np.random.Generator) -> np.ndarray:
    result = image
    mode = index % 5
    if mode == 1:
        result = cv2.GaussianBlur(result, (3, 3), 0.8)
    elif mode == 2:
        noise = rng.normal(0, 5, result.shape)
        result = np.clip(result.astype(float) + noise, 0, 255).astype(np.uint8)
    elif mode == 3:
        result = np.clip(result.astype(float) * 0.72 + 55, 0, 255).astype(np.uint8)
    elif mode == 4:
        matrix = cv2.getRotationMatrix2D((result.shape[1] / 2, result.shape[0] / 2), 0.8, 1)
        result = cv2.warpAffine(result, matrix, (result.shape[1], result.shape[0]), borderValue=255)
    return result


def generate_demo_dataset(
    output_dir: Path,
    *,
    seed: int = 1729,
    page_count: int = 20,
) -> tuple[list[RawImportRecord], list[CanonicalSample], DatasetCapability]:
    """Generate a deterministic local corpus and lossless raw records."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    all_records: list[CanonicalSample] = []
    raw_payloads: list[dict[str, Any]] = []
    for page_index in range(page_count):
        split = _partition(page_index)
        page_id = f"synthetic:page:{page_index:03d}"
        writer_id = f"synthetic-writer-{page_index:03d}"
        canvas = Image.new("L", (900, 300), 255)
        x_margin, top = 45, 38
        line_height = 105
        line_words = _words_for_page(page_index, split)
        line_metadata: list[
            tuple[str, tuple[int, int, int, int], list[tuple[DemoWord, tuple[int, int, int, int]]]]
        ] = []
        for line_index, demo_words in enumerate(line_words):
            y = top + line_index * line_height
            x = x_margin
            rendered_words: list[tuple[DemoWord, tuple[int, int, int, int]]] = []
            line_top, line_bottom = 10_000, 0
            for word in demo_words:
                rendered = _render_word(word, rng=rng)
                if page_index % 4 == 1:
                    rendered = rendered.rotate(
                        0.6, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255
                    )
                canvas.paste(rendered, (x, y))
                bbox = (x, y, x + rendered.width, y + rendered.height)
                rendered_words.append((word, bbox))
                line_top, line_bottom = min(line_top, y), max(line_bottom, y + rendered.height)
                x += rendered.width + 38
            line_id = f"{page_id}:line:{line_index}"
            line_bbox = (x_margin, line_top, max(box[1][2] for box in rendered_words), line_bottom)
            line_metadata.append((line_id, line_bbox, rendered_words))
        page_array = _degrade_page(np.asarray(canvas), page_index, rng)
        page_path = output_dir / f"page_{page_index:03d}.png"
        if not cv2.imwrite(str(page_path), page_array):
            raise OSError(f"Could not write synthetic page: {page_path}")
        source_hash = sha256_file(page_path)
        page_record = CanonicalSample(
            sample_id=page_id,
            path=page_path,
            dataset_id="synthetic_demo",
            sample_type=SampleType.PAGE,
            script=ScriptLabel.MIXED,
            page_id=page_id,
            writer_id=writer_id,
            source_document_id=f"synthetic-document-{page_index:03d}",
            split=split,
            width=page_array.shape[1],
            height=page_array.shape[0],
            capture_type="synthetic_scanned_page",
            quality_label=["clean", "blur", "noise", "low_contrast", "skew"][page_index % 5],
            source_uri="generated://indicscribe-demo",
            source_version="1",
            source_hash=source_hash,
            annotation_version="1",
            license="generated synthetic fixture",
            consent_scope="synthetic",
            notes=DEMO_WARNING,
        )
        all_records.append(page_record)
        raw_payloads.append(page_record.model_dump(mode="json"))
        for line_index, (line_id, line_bbox, line_word_items) in enumerate(line_metadata):
            line_record = CanonicalSample(
                sample_id=line_id,
                path=page_path,
                dataset_id="synthetic_demo",
                sample_type=SampleType.LINE,
                script=ScriptLabel.MIXED,
                parent_id=page_id,
                page_id=page_id,
                line_id=line_id,
                writer_id=writer_id,
                source_document_id=page_record.source_document_id,
                split=split,
                bbox_xmin=line_bbox[0],
                bbox_ymin=line_bbox[1],
                bbox_xmax=line_bbox[2],
                bbox_ymax=line_bbox[3],
                reading_order=line_index,
                width=page_array.shape[1],
                height=page_array.shape[0],
                source_hash=source_hash,
                license=page_record.license,
                consent_scope="synthetic",
                notes=DEMO_WARNING,
            )
            all_records.append(line_record)
            raw_payloads.append(line_record.model_dump(mode="json"))
            for word_index, (word, bbox) in enumerate(line_word_items):
                word_id = f"{line_id}:word:{word_index}"
                record = CanonicalSample(
                    sample_id=word_id,
                    path=page_path,
                    dataset_id="synthetic_demo",
                    sample_type=SampleType.WORD,
                    script=word.script,
                    parent_id=line_id,
                    page_id=page_id,
                    line_id=line_id,
                    word_id=word_id,
                    writer_id=writer_id,
                    source_document_id=page_record.source_document_id,
                    split=split,
                    transcription_raw=word.text
                    if word.script
                    not in {ScriptLabel.OTHER, ScriptLabel.UNKNOWN, ScriptLabel.MIXED}
                    else None,
                    language={
                        ScriptLabel.BENGALI: "bn",
                        ScriptLabel.DEVANAGARI: "hi",
                        ScriptLabel.LATIN: "en",
                    }.get(word.script),
                    bbox_xmin=bbox[0],
                    bbox_ymin=bbox[1],
                    bbox_xmax=bbox[2],
                    bbox_ymax=bbox[3],
                    reading_order=word_index,
                    width=page_array.shape[1],
                    height=page_array.shape[0],
                    source_hash=source_hash,
                    license=page_record.license,
                    consent_scope="synthetic",
                    notes=f"{DEMO_WARNING}; template_known={word.known}",
                )
                all_records.append(record)
                raw_payloads.append(record.model_dump(mode="json"))
    raw_records = [
        RawImportRecord(
            raw_record_id=sha256_bytes(canonical_json_bytes(payload)),
            dataset_id="synthetic_demo",
            source_format="generated_json",
            source_file=Path(str(payload["path"])),
            row_locator=str(index),
            payload_json=json.dumps(payload, ensure_ascii=False, sort_keys=True),
            source_hash=str(payload["source_hash"]),
        )
        for index, payload in enumerate(raw_payloads)
    ]
    capability = DatasetCapability(
        dataset_id="synthetic_demo",
        version="1",
        official_source="generated://indicscribe-demo",
        license="generated synthetic fixture; bundled fonts retain SIL OFL 1.1",
        citation=None,
        granularities=[SampleType.PAGE, SampleType.LINE, SampleType.WORD],
        ground_truth_types=["geometry", "reading_order", "script", "transcription"],
        writer_identity_available=True,
        official_splits_available=True,
        redistribution_permitted=True,
        permitted_claims=["Software smoke testing only"],
        restrictions=[DEMO_WARNING],
    )
    return raw_records, all_records, capability
