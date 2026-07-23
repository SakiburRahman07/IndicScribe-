#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Fail if a completed run is missing its reproducibility contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REQUIRED = {
    "canonical_manifest.parquet",
    "dataset_catalog.json",
    "partition_access_ledger.json",
    "predictions.jsonl",
    "report.html",
    "report_summary.json",
    "run_manifest.json",
    "split_integrity.json",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path)
    parser.add_argument("--latest", type=Path)
    args = parser.parse_args()
    if bool(args.run) == bool(args.latest):
        raise SystemExit("Supply exactly one of --run or --latest.")
    if args.run:
        run = args.run.resolve()
    else:
        root = args.latest.resolve()
        candidates = sorted(
            path for path in root.rglob("*") if (path / "run_manifest.json").is_file()
        )
        if not candidates:
            raise SystemExit(f"No completed runs below {root}")
        run = candidates[-1]
    missing = sorted(name for name in REQUIRED if not (run / name).is_file())
    if missing:
        raise SystemExit(f"Run is incomplete; missing: {missing}")
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((run / "report_summary.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise SystemExit("Run manifest does not report status=complete.")
    warning = "SYNTHETIC DEMO — NOT A SCIENTIFIC BENCHMARK"
    if manifest.get("profile") == "demo" and warning not in json.dumps(summary, ensure_ascii=False):
        raise SystemExit("Synthetic warning is absent from report summary.")
    print(f"Validated complete run: {run}")


if __name__ == "__main__":
    main()
