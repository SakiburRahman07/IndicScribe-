# Security policy

## Supported version

Security fixes target the latest released `0.1.x` version.

## Reporting

Do not open a public issue for a vulnerability involving path traversal,
untrusted XML/HTML, private handwriting, credentials, or model deserialization.
Contact the repository owner privately through GitHub's security-advisory
feature after publication.

Reports should include affected version, reproduction steps, impact, and a
minimal non-sensitive fixture. Never attach real handwriting or credentials.

IndicScribe does not make external API calls during preprocessing, inference,
or reporting. Checkpoints remain trusted local inputs; do not load untrusted
pickle-based model files.
