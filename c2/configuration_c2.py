"""Configuration used by C² compression and model integrations."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class C2Config:
    """Public C² parameters.

    The defaults correspond to the canonical Qwen2.5-VL profile used by the
    public evaluation scripts. ``target_coverage`` is the fraction of
    frame-level feature energy explained before anchor extraction stops.
    """

    retention_ratio: float = 0.05
    target_coverage: float = 0.95
    temporal_temperature: float = 0.07
    temporal_confidence_threshold: float = 0.8

    def __post_init__(self) -> None:
        if not math.isfinite(self.retention_ratio) or not (
            0.0 < self.retention_ratio <= 1.0
        ):
            raise ValueError(
                "retention_ratio must be finite and in (0, 1], "
                f"got {self.retention_ratio!r}"
            )
        if not math.isfinite(self.target_coverage) or not (
            0.0 <= self.target_coverage <= 1.0
        ):
            raise ValueError(
                "target_coverage must be finite and in [0, 1], "
                f"got {self.target_coverage!r}"
            )
        if (
            not math.isfinite(self.temporal_temperature)
            or self.temporal_temperature <= 0.0
        ):
            raise ValueError(
                "temporal_temperature must be finite and positive, "
                f"got {self.temporal_temperature!r}"
            )
        if not math.isfinite(self.temporal_confidence_threshold) or not (
            0.0 <= self.temporal_confidence_threshold <= 1.0
        ):
            raise ValueError(
                "temporal_confidence_threshold must be finite and in [0, 1], "
                f"got {self.temporal_confidence_threshold!r}"
            )

    @property
    def anchor_residual_threshold(self) -> float:
        """Return the residual-energy threshold used by anchor extraction."""

        return 1.0 - self.target_coverage
