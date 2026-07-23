# IndicScribe: a reproducible, script-aware pipeline for Bengali and Devanagari handwritten OCR

## Summary

IndicScribe is an Apache-2.0 Python research package for ingestion, leakage-safe
partitioning, preprocessing, layout analysis, script-aware recognition,
calibration, selective routing, robustness analysis, export, and evidence-based
reporting. The package separates train, validation, calibration, and test
access and preserves Unicode and geometric provenance.

## Statement of need

Handwritten OCR experiments are difficult to reproduce when preprocessing,
writer grouping, Unicode normalization, routing, confidence calibration, and
layout errors are hidden behind a single recognition score. IndicScribe turns
these decisions into typed configuration and auditable artifacts. Bengali and
Devanagari present distinct scripts while sharing realistic mixed-document
routing challenges; both require grapheme-aware evaluation.

## Functionality

The software reads common tabular and document-layout formats, validates a
canonical manifest, builds protected group partitions, tracks invertible image
transforms, and exposes pluggable models. It includes compact PyTorch
references, transparent CPU layout baselines, calibration and abstention,
paired evaluation modes, deterministic degradations, privacy-safe reporting,
and standard OCR exports.

## Quality control

The repository includes deterministic unit and integration tests, static
analysis, multi-platform CI, wheel installation checks, and a network-free
synthetic demonstration. Synthetic output is labeled “SYNTHETIC DEMO — NOT A
SCIENTIFIC BENCHMARK.” Real BanglaWriting and IIIT-HW-Dev experiments are
configured but intentionally unreported until licensed data are supplied.

## Availability

Source code is released under Apache-2.0. Bundled Noto fonts are under SIL OFL
1.1. Dataset and checkpoint licenses remain independent.

