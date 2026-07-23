# Plugin API

Third-party implementations are selected by name and discovered from Python
entry points. Runtime-checkable protocols are published in
`indicscribe.plugins` for dataset adapters, layout and segmentation,
classification, recognition, calibration, rescoring, and export.

A plugin must expose metadata containing:

- stable plugin and semantic version;
- supported scripts and sample granularities;
- preprocessing contract and tokenizer assumptions;
- required Python packages and optional hardware;
- checkpoint identifier, source, hash, and license;
- training-data provenance and redistribution conditions.

Never load an incompatible checkpoint by guesswork. Recognizers must compare
saved tokenizer, blank/unknown token, image-height, normalization, and script
metadata with their runtime configuration. Plugin exceptions should name the
missing extra or incompatible field and must not fall back silently.

Dataset adapters are registered in the
`indicscribe.dataset_adapters` entry-point group:

```toml
[project.entry-points."indicscribe.dataset_adapters"]
my_dataset = "my_package.adapter:MyAdapter"
```

Plugins receive local paths; they must not download data as a side effect.

