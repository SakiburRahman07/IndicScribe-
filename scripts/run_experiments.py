#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Run an explicitly named, predeclared experiment configuration."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

EXPERIMENTS = {
    "demo": Path("configs/demo.yaml"),
    "routing": Path("configs/routing_experiment.yaml"),
    "robustness": Path("configs/robustness.yaml"),
    "ablation-no-calibration": Path("configs/ablation_no_calibration.yaml"),
    "ablation-no-abstention": Path("configs/ablation_no_abstention.yaml"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=sorted(EXPERIMENTS))
    args = parser.parse_args()
    command = [
        sys.executable,
        "-m",
        "indicscribe.cli",
        "run",
        "--config",
        str(EXPERIMENTS[args.experiment]),
    ]
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
