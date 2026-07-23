# SPDX-License-Identifier: Apache-2.0
"""Run provenance, platform capture, and immutable artifact hashing."""

from __future__ import annotations

import importlib.metadata
import locale
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from indicscribe._version import __version__
from indicscribe.utils import atomic_write_json, file_inventory, sha256_file


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def project_git_commit(project_root: Path) -> str | None:
    """Return a commit only when project_root is itself the Git worktree."""
    try:
        top = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        if Path(top).resolve() != project_root.resolve():
            return None
        return subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def dependency_versions(names: list[str]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def platform_manifest() -> dict[str, Any]:
    """Collect portable software and hardware facts without external calls."""
    gpu: dict[str, Any] = {"available": False}
    try:
        import torch

        gpu = {
            "available": bool(torch.cuda.is_available()),
            "cuda": torch.version.cuda,
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "devices": [
                torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
            ]
            if torch.cuda.is_available()
            else [],
        }
    except ImportError:
        gpu["reason"] = "ml extra not installed"
    return {
        "project_version": __version__,
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "os": os.name,
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "locale": locale.getlocale(),
        "gpu": gpu,
        "dependencies": dependency_versions(
            [
                "numpy",
                "pandas",
                "pydantic",
                "Pillow",
                "opencv-python-headless",
                "scikit-learn",
                "pyarrow",
                "torch",
            ]
        ),
    }


def write_run_manifest(
    run_dir: Path,
    *,
    project_root: Path,
    command: list[str],
    start_time: str,
    end_time: str,
    config: dict[str, Any],
    config_hash: str,
    seed: int,
    deterministic: bool,
    datasets: list[dict[str, Any]],
    usage_ledger: list[dict[str, Any]],
    warnings: list[str],
    missing_experiments: list[str],
) -> Path:
    """Write final run provenance after hashing every other artifact."""
    inventory = file_inventory(run_dir, exclude_names={"run_manifest.json", ".id_key"})
    manifest = {
        "schema_version": "1.0",
        "status": "complete",
        "project_version": __version__,
        "git_commit": project_git_commit(project_root),
        "command": command,
        "start_time": start_time,
        "end_time": end_time,
        "environment": platform_manifest(),
        "seed": seed,
        "deterministic": deterministic,
        "resolved_configuration": config,
        "configuration_hash": config_hash,
        "datasets": datasets,
        "usage_ledger": usage_ledger,
        "artifact_hashes": inventory,
        "warnings": warnings,
        "missing_experiments": missing_experiments,
    }
    path = run_dir / "run_manifest.json"
    atomic_write_json(path, manifest)
    return path


def hash_if_present(path: Path | None) -> str | None:
    return sha256_file(path) if path is not None and path.is_file() else None
