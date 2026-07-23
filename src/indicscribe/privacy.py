# SPDX-License-Identifier: Apache-2.0
"""Privacy-preserving identifiers and safe report text."""

from __future__ import annotations

import hashlib
import hmac
import html
import os
import secrets
from contextlib import suppress
from pathlib import Path

from indicscribe.utils import atomic_write_bytes

KEY_ENVIRONMENT_VARIABLE = "INDICSCRIBE_ID_KEY"


def load_or_create_key(run_dir: Path) -> tuple[bytes, str | None]:
    """Load a stable HMAC key or create a restricted run-local key."""
    configured = os.environ.get(KEY_ENVIRONMENT_VARIABLE)
    if configured:
        return configured.encode("utf-8"), None
    key_path = run_dir / ".id_key"
    if key_path.exists():
        return key_path.read_bytes(), (
            "Using run-local pseudonymization key; preserve .id_key for stable pseudonyms."
        )
    key = secrets.token_bytes(32)
    atomic_write_bytes(key_path, key)
    with suppress(OSError):
        key_path.chmod(0o600)
    return key, (
        "INDICSCRIBE_ID_KEY was absent; created a run-local key. "
        "Preserve .id_key for stable pseudonyms."
    )


def pseudonymize(identifier: str, key: bytes, *, prefix: str = "id") -> str:
    """Return a compact stable HMAC pseudonym."""
    digest = hmac.new(key, identifier.encode("utf-8"), hashlib.sha256).hexdigest()[:16]
    return f"{prefix}_{digest}"


def escape_report_text(value: object) -> str:
    """Escape untrusted values before manual HTML construction."""
    return html.escape(str(value), quote=True)


def redact_transcription(text: str | None, sensitive: bool) -> str | None:
    """Remove sensitive transcription content from report-facing data."""
    if text is None:
        return None
    return "[REDACTED]" if sensitive else text
