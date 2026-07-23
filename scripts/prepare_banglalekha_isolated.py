#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Prepare local BanglaLekha-Isolated character data for auxiliary use."""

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
        dataset_id="banglalekha_isolated",
        dataset_version="local",
        license_name="Dataset-specific terms (verify at preparation time)",
        license_url="https://doi.org/10.1016/j.dib.2017.03.035",
        citation="Biswas et al., BanglaLekha-Isolated, Data in Brief 12 (2017).",
        sample_type="character",
        script="bengali",
    )


if __name__ == "__main__":
    main()
