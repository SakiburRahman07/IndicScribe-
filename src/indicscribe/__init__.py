# SPDX-License-Identifier: Apache-2.0
"""Public IndicScribe API."""

from indicscribe._version import __version__
from indicscribe.config import IndicScribeConfig
from indicscribe.pipeline import IndicScribePipeline, PipelineResult

__all__ = ["IndicScribeConfig", "IndicScribePipeline", "PipelineResult", "__version__"]
