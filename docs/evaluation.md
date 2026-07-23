# Evaluation protocol

The predeclared primary endpoints for paper configurations are NFC-normalized
extended-grapheme CER and area under the risk–coverage curve (AURC).
Code-point CER, WER, normalized edit distance, exact accuracy, insertions,
deletions, substitutions, layout IoU/reading order, routing accuracy,
calibration ECE/Brier/NLL, fixed-coverage risk, review load, latency,
throughput, memory, parameter count, and checkpoint size are secondary.

Modes isolate error sources:

| Mode | Crop | Routing | Post-processing |
|---|---|---|---|
| A | oracle | oracle | off |
| B | predicted | oracle | off |
| C | oracle | predicted | off |
| D | predicted | predicted | off |
| E | predicted | predicted | on |

All modes use the same test samples and frozen clean-data models. Differences
support stage attribution; the generated error taxonomy is explicitly
heuristic. Confidence intervals use group bootstrap. Paired comparisons use
saved per-sample outputs, effect sizes, and Holm correction.

Robustness applies deterministic severity 0–4 transforms and records the
transform, seed, parameters, and geometry. Degraded test images never update a
model or threshold.

