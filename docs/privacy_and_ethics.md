# Privacy and ethics

IndicScribe is for research and assisted transcription. It is not designed for
forensic authorship, identity verification, personality inference, biometric
classification, clinical use, legal decisions, or surveillance.

Writer and document identifiers in report-facing artifacts are HMAC
pseudonyms. Provide `INDICSCRIBE_ID_KEY` through a secret manager for stable
cross-run aliases; otherwise a permission-restricted run-local key is created.
The key is excluded from the bundle. Raw identifiers and sensitive
transcriptions must not be logged. Gallery output is disabled by default and
requires an explicit, bounded opt-in.

Pseudonymization is not anonymization. Image content and handwriting may remain
identifying. Store source data, caches, checkpoints, and outputs under an
appropriate retention and access policy. Confirm consent and dataset terms
before processing. Remove or restrict a run when a data subject or licensor
requires it.

