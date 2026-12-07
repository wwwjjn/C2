"""Result types returned by C2 compression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeAlias

import torch


C2Diagnostics: TypeAlias = dict[str, Any]


@dataclass(frozen=True)
class C2Output:
    """Compressed features and their representative flattened input indices."""

    compressed_features: torch.Tensor
    representative_indices: torch.Tensor
    diagnostics: C2Diagnostics | None = None
