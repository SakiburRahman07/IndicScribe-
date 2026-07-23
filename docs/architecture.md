# Architecture

IndicScribe is a staged, evidence-producing OCR pipeline. The stable Python API
is `IndicScribeConfig`, `IndicScribePipeline`, `PipelineResult`, the schemas in
`indicscribe.schemas`, and the protocols in `indicscribe.plugins`.

```text
raw import -> validation -> protected split -> preprocessing/layout
           -> script model -> recognizers -> calibration/router
           -> inference -> evaluation/robustness -> exports/report
```

Each run has a UTC timestamp and a hash of the fully resolved configuration.
Stage manifests record configuration and input hashes. A stage is reusable only
when both match. Outputs are written through temporary files and atomic rename
where the format permits it. The source image is never modified.

## Data boundaries

The usage ledger is the single authority for partition access:

| Purpose | Permitted split |
|---|---|
| Parameter fitting | train |
| Early stopping and model selection | validation |
| Calibration and router thresholds | calibration |
| Final metrics | test |

Groups are union-find components spanning writer, document/form, page,
parent/child derivation, exact content hashes, and confirmed perceptual
duplicates. A component is never split to improve the target ratio. Official
test assignments may be locked.

## Optional capabilities

The base install is non-neural. `ml` enables PyTorch models, `pdf` enables PDF
input/searchable output, and `report` enables figures and HTML. Missing extras
raise an actionable installation message. The synthetic template models exist
only to exercise the complete software path and are rejected by paper profile.

## Trust boundaries

XML ingestion uses `defusedxml`; paths must resolve below configured data
roots; report templates autoescape; external text is not evaluated; the
software performs no automatic dataset or checkpoint download.

