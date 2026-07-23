# Command-line interface

Global information:

```bash
indicscribe --version
indicscribe doctor --json
```

Complete workflows:

```bash
indicscribe demo --output outputs/demo
indicscribe run --config configs/demo.yaml
indicscribe reproduce-paper --config configs/paper.yaml
```

Individual dependency-closed stages are `ingest`, `validate`, `split`,
`preprocess`, `train-script`, `train-recognizer`, `calibrate`, `infer`,
`evaluate`, `robustness`, and `report`, each accepting `--config`.

A configuration or data error exits nonzero and includes an actionable
message. `--verbose` enables stage logging on the console. Resume uses:

```bash
indicscribe run --config configs/demo.yaml --resume outputs/demo/<run>
```

Resume refuses a different resolved configuration or invalid stage hash.

