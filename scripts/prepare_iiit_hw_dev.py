#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Prepare a local IIIT-HW-Dev checkout without downloading or copying it."""

from __future__ import annotations

import argparse
from pathlib import Path

from _prepare_common import prepare


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accept-license", action="store_true")
    args = parser.parse_args()
    prepare(
        source=args.source,
        output=args.output,
        accept_license=args.accept_license,
        dataset_id="iiit_hw_dev",
        dataset_version="local",
        license_name="Official IIIT terms (verify at preparation time)",
        license_url="https://cvit.iiit.ac.in/research/projects/cvit-projects/indic-hw-data",
        citation="Dutta et al., IIIT-HW-Dev, 2018.",
        sample_type="word",
        script="devanagari",
        split_from_path=True,
    )


if __name__ == "__main__":
    main()
