# Reproducibility

Every completed run contains a resolved configuration, software/platform
inventory, locale and hardware summary, seeds, command, dataset/license
metadata, content hashes, model metadata, split report, partition access
ledger, warnings, deviations, and hashes for material artifacts. The
`run_manifest.json` intentionally excludes its own hash.

Use an immutable release tag or commit SHA. Archive the run ZIP, source commit,
dataset inventories, accepted license text, and checkpoint hashes together.
Never archive the run-local `.id_key`.

To validate a run:

```bash
python scripts/validate_run.py --run outputs/demo/<run-directory>
```

The synthetic demonstration is deterministic for a fixed environment and seed,
but image and floating-point libraries can differ at the final bits across
platforms. Scientific comparisons must use the same frozen environment and
report any deviation.

Paper claims require:

1. verified local licensing and provenance;
2. leakage-safe writer/document/page groups;
3. train/validation/calibration/test separation;
4. frozen models and thresholds before test access;
5. declared primary grapheme CER and AURC endpoints;
6. per-sample predictions, confidence intervals, paired tests, and corrected
   multiple comparisons;
7. all unavailable or failed experiments reported, not filled in.

## Colab

`scripts/colab_bootstrap.sh` verifies the repository origin, refuses a dirty
tree and non-fast-forward update, accepts a branch/tag/SHA, installs only the
selected extras, runs diagnostics, and validates outputs. It never embeds
tokens or invokes destructive Git commands.

