# Limitations

Version 0.1.0 is software-complete and synthetic-demo-verified, not an
empirically benchmarked OCR release. No real-data metric is reported because
licensed datasets and trained checkpoints are not included.

The OpenCV layout baseline targets ordinary text lines and words, not tables,
mathematics, complex forms, overlapping marginalia, or arbitrary scene text.
The compact CNN/CRNN are research references, not state-of-the-art claims.
Confidence calibration can fail under dataset shift. An abstention threshold
does not guarantee risk on an unseen population.

Bengali and Devanagari are the only implemented scripts. Latin, mixed, Other,
and Unknown labels support routing diagnostics, not a general Latin OCR claim.
Synthetic fonts do not approximate writer variability.

