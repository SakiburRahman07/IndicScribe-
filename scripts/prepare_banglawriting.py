#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Prepare a local BanglaWriting checkout without downloading or copying it."""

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
        dataset_id="banglawriting",
        dataset_version="mendeley-v1-local",
        license_name="CC BY-NC 3.0 (verify at preparation time)",
        license_url="https://data.mendeley.com/datasets/r43wkvdk4w/1",
        citation="BanglaWriting dataset, Mendeley Data, version 1.",
        sample_type="page",
        script="bengali",
        annotation_format="banglawriting_labelme",
    )


if __name__ == "__main__":
    main()
