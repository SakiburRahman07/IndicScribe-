# SPDX-License-Identifier: Apache-2.0
"""Layout analysis interfaces and CPU baseline."""

from indicscribe.layout.baseline import (
    OpenCVLayoutAnalyzer,
    OpenCVWordSegmenter,
    crop_region,
)

__all__ = ["OpenCVLayoutAnalyzer", "OpenCVWordSegmenter", "crop_region"]
