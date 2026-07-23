# SPDX-License-Identifier: Apache-2.0
"""Partition-access auditing for leakage prevention."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from indicscribe.exceptions import PartitionAccessError
from indicscribe.schemas import CanonicalSample, SplitName


@dataclass(frozen=True)
class UsageEvent:
    stage: str
    purpose: str
    allowed_splits: tuple[str, ...]
    observed_splits: tuple[str, ...]
    sample_count: int
    timestamp: str


class UsageLedger:
    """Require an explicit partition contract for each data access."""

    def __init__(self) -> None:
        self._events: list[UsageEvent] = []

    def require(
        self,
        records: list[CanonicalSample],
        *,
        stage: str,
        purpose: str,
        allowed: set[SplitName],
    ) -> list[CanonicalSample]:
        observed = {record.split for record in records}
        forbidden = observed - allowed
        if forbidden:
            names = ", ".join(sorted(item.value for item in forbidden))
            raise PartitionAccessError(
                f"Stage {stage!r} attempted {purpose} with forbidden partitions: {names}"
            )
        event = UsageEvent(
            stage=stage,
            purpose=purpose,
            allowed_splits=tuple(sorted(item.value for item in allowed)),
            observed_splits=tuple(sorted(item.value for item in observed)),
            sample_count=len(records),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self._events.append(event)
        return records

    def events(self) -> list[dict[str, object]]:
        return [asdict(event) for event in self._events]
