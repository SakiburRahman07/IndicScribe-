# Data schema

The canonical unit is `CanonicalSample` (`schema_version: 1.0`). Required
fields are a unique `sample_id`, `path`, `dataset_id`, `sample_type`, and
`script`. The path is resolved and validated against configured roots.

Important optional fields:

- ancestry: `parent_id`, `source_document_id`, `form_id`, `page_id`;
- leakage protection: `writer_id`, `content_sha256`, `perceptual_hash`;
- truth: `transcription_raw`, `transcription_nfc`, `bbox`, `polygon`;
- provenance: `dataset_version`, `source_uri`, `license`, `consent`;
- safety: `sensitive`;
- partition: `split`, including train, validation, calibration, and test.

`sample_type` is one of page, line, word, or character. A child must have a
compatible parent type. Geometry is half-open pixel coordinates `(x, y, width,
height)`, positive in size and within known image dimensions. Polygons contain
at least three finite points.

Raw source records are preserved losslessly in `raw_import.parquet`.
`canonical_manifest.parquet` is normalized and validated. Dataset-level
capabilities and permitted claims live in `dataset_catalog.json`; absence of
ground truth is represented explicitly rather than inferred.

Transcription strings are decoded as UTF-8. The raw value is retained and NFC
is stored separately. NFKC is analysis-only and never silently replaces truth.

## Generic CSV example

```csv
sample_id,path,dataset_id,sample_type,script,transcription_raw,writer_id
w0001,/absolute/data/w0001.png,my_dataset,word,Bengali,বাংলা,writer-7
```

Paper mode rejects absent or unverifiable licensing, provenance, grouping, or
four-way split integrity.

