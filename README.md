# IndicScribe

> A reproducible, script-aware pipeline for handwritten Bengali and Devanagari OCR

IndicScribe addresses a recurring research problem: end-to-end handwriting
systems often report one recognition number while hiding dataset leakage,
Unicode representation, layout failures, routing errors, and uncertainty.
Version 0.1.0 supports Bengali and Devanagari only. Other Indic scripts have a
plugin interface but are not claimed as implemented.

Its scientific focus is calibrated script routing and selective prediction,
writer/page-safe reproducibility, grapheme-aware evaluation, stage-level error
attribution, and controlled robustness. The bundled recognizers are transparent
reference backends rather than novelty or state-of-the-art claims.

**Research and assisted transcription only. IndicScribe is not a forensic,
legal, identity-verification, clinical, personality, gender, ethnicity, or
authorship system.**

## Major capabilities

- CSV, JSON, JSONL, Parquet, PAGE XML, ALTO XML, and folder ingestion.
- A canonical Parquet manifest with immutable raw-import provenance.
- Deterministic writer/document/page/duplicate-safe four-way partitions.
- Invertible OpenCV preprocessing and CPU line/word layout baselines.
- Pluggable script classifiers and recognizers, including compact PyTorch CNN
  and CRNN-CTC references.
- Calibration, multi-model routing, abstention, and risk–coverage analysis.
- Raw and NFC Unicode hypotheses with code-point and grapheme metrics.
- Text, JSONL, ALTO, hOCR, overlays, and optional searchable-PDF exports.
- Escaped self-contained reports, privacy-safe IDs, run hashes, and access ledgers.

## Five-minute local demo

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[report]"
.venv/bin/indicscribe doctor
.venv/bin/indicscribe demo --output outputs/demo
```

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[report]"
.\.venv\Scripts\indicscribe doctor
.\.venv\Scripts\indicscribe demo --output outputs\demo
```

Every synthetic summary is labeled:

> **SYNTHETIC DEMO — NOT A SCIENTIFIC BENCHMARK**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SakiburRahman07/IndicScribe-/blob/main/notebooks/IndicScribe_Colab.ipynb)

## Installation profiles

```bash
pip install -e .                 # data, preprocessing, metrics, CLI
pip install -e ".[report]"       # HTML report and figures
pip install -e ".[ml,report]"    # PyTorch CNN/CRNN training
pip install -e ".[pdf]"          # PDF input and searchable PDF
pip install -e ".[all]"          # all runtime features
pip install -e ".[dev,ml,report]" # contributor verification
```

Python 3.10 or newer is required. CPU inference is supported; CUDA is optional.

## CLI and Python API

Run `indicscribe --help` for the full stage list. A complete configured run is:

```bash
indicscribe run --config configs/demo.yaml
```

```python
from indicscribe import IndicScribeConfig, IndicScribePipeline

config = IndicScribeConfig.from_yaml("configs/demo.yaml")
result = IndicScribePipeline(config).run()
print(result.report_path)
```

For live aggregate progress in Python or a notebook, use
`IndicScribePipeline(config, console_progress=True)`. The CLI equivalent is
`indicscribe --verbose run --config <config>`.

## Canonical manifest

Every sample has `sample_id`, `path`, `dataset_id`, `sample_type`, and
`script`. Optional ancestry, writer/source grouping, transcription, geometry,
capture, provenance, license, consent, and sensitivity fields are validated.
`transcription_raw` is never overwritten; `transcription_nfc` is checked
against NFC. See [docs/data_schema.md](docs/data_schema.md).

## Dataset preparation

IndicScribe does not automatically download datasets. Review the current
official terms, obtain the data yourself, and pass explicit license acceptance
to the preparation script.

```bash
python scripts/prepare_banglawriting.py \
  --source /path/to/BanglaWriting --output data/banglawriting \
  --accept-license

python scripts/prepare_iiit_hw_dev.py \
  --source /path/to/IIIT-HW-Dev --output data/iiit_hw_dev \
  --accept-license
```

BanglaWriting is used only for supported page/word tasks under CC BY-NC 3.0.
IIIT-HW-Dev is treated strictly as word crops. BanglaLekha-Isolated is
auxiliary character data, never a full-OCR benchmark. Images are not
redistributed by this repository.

## Split integrity and Unicode evaluation

Preferred grouping is writer, then source document/form, then page. Derived
samples, hashes, and perceptual near duplicates are connected before
allocation. Missing writer IDs never prove writer independence. Paper mode
fails when required identities or provenance are unavailable.

Training, validation, calibration, and test are separate. Test samples are not
available to parameter fitting, early stopping, calibration, or threshold
selection. Both code-point and extended-grapheme metrics are saved, with
raw-versus-NFC results reported separately.

## Confidence and human review

Raw CTC scores are not treated as correctness probabilities. A calibrator maps
sequence, script, quality, and agreement features to an estimated correctness
event using the calibration partition. The router may select a script model,
compare compatible models, select a joint model, or abstain. Risk–coverage
curves quantify the automation/review trade-off.

## Outputs and reproduction

Runs use unique directories and save resolved configuration, manifests,
partitions, predictions, calibration, metrics, attribution, robustness,
efficiency, exports, report, and `run_manifest.json`. Completed stages may be
resumed only with matching input and configuration hashes.

```bash
make demo
make reproduce-quick
make reproduce-paper  # deliberately fails until required licensed data exist
```

Use a release tag or commit SHA for paper reproduction, not a moving branch.

## Privacy, ethics, and licenses

Reports are thumbnail-free by default. Qualitative galleries require an
explicit bounded opt-in. Writer/document IDs are HMAC-pseudonymized using
`INDICSCRIBE_ID_KEY`; otherwise a restricted run-local key is generated.
Sensitive transcriptions are excluded from report-facing tables and logs.

Code is Apache-2.0. Bundled Noto fonts remain SIL OFL 1.1. Datasets,
user-provided weights, and third-party models retain their own licenses and
are not relicensed by IndicScribe.

## Citation, contribution, and release

Use `CITATION.cff`, cite every dataset and model actually used, and follow
`CONTRIBUTING.md`. Release and Zenodo guidance is in
[docs/reproducibility.md](docs/reproducibility.md).

## Limitations and non-goals

The initial release does not claim every Indic script, state-of-the-art
accuracy, arbitrary-language cursive OCR, complex tables/forms/equations,
silent semantic correction, external OCR APIs, or identity/forensic
conclusions. Synthetic results test software behavior only. Paper readiness
requires genuine Bengali and Devanagari real-data evaluations with frozen
partitions and all stated quality gates.
