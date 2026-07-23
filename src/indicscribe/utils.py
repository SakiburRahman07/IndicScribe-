# SPDX-License-Identifier: Apache-2.0
"""Small deterministic and atomic I/O utilities."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def canonical_json_bytes(value: Any) -> bytes:
    """Return stable UTF-8 JSON bytes for hashing and provenance."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    """Hash bytes with SHA-256."""
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Stream a file into a SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def hash_mapping(value: Mapping[str, Any]) -> str:
    """Hash a mapping after canonical JSON serialization."""
    return sha256_bytes(canonical_json_bytes(value))


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Atomically replace a file in its destination directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text."""
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, value: Any, *, indent: int = 2) -> None:
    """Atomically write stable UTF-8 JSON."""
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        indent=indent,
        default=str,
    )
    atomic_write_text(path, f"{payload}\n")


def ensure_within(path: Path, roots: Iterable[Path]) -> Path:
    """Resolve a path and require it to live under one configured root."""
    resolved = path.resolve()
    for root in roots:
        resolved_root = root.resolve()
        try:
            resolved.relative_to(resolved_root)
            return resolved
        except ValueError:
            continue
    roots_text = ", ".join(str(root.resolve()) for root in roots)
    raise ValueError(f"Path {resolved} is outside configured roots: {roots_text}")


def file_inventory(root: Path, *, exclude_names: set[str] | None = None) -> dict[str, str]:
    """Hash every regular file below a directory."""
    excluded = exclude_names or set()
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in excluded
    }
