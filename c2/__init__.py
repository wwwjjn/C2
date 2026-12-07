"""C² video-token compression."""

from __future__ import annotations

from typing import Any

from .configuration_c2 import C2Config
from .core import compress_c2
from .result import C2Diagnostics, C2Output


def _config_targets(model: Any) -> list[Any]:
    targets = [model]
    inner_model = getattr(model, "model", None)
    if inner_model is not None:
        targets.append(inner_model)
        language_model = getattr(inner_model, "language_model", None)
        if language_model is not None:
            targets.append(language_model)
    return targets


def c2(
    model: Any,
    retention_ratio: float = 0.05,
    target_coverage: float = 0.95,
    temporal_temperature: float = 0.07,
    temporal_confidence_threshold: float = 0.8,
) -> Any:
    """Apply C² to a supported video-language model and return the model.

    C² currently supports Qwen2.5-VL, dense Qwen3-VL, LLaVA-OneVision, and
    LLaVA-Video. Compression is installed at the same vision-to-language
    boundary used by the model-specific inference path.
    """

    if hasattr(model, "_c2_patches"):
        raise RuntimeError("C² is already applied to this model.")

    config = C2Config(
        retention_ratio=retention_ratio,
        target_coverage=target_coverage,
        temporal_temperature=temporal_temperature,
        temporal_confidence_threshold=temporal_confidence_threshold,
    )
    targets = _config_targets(model)
    for target in targets:
        setattr(target, "c2_config", config)

    model_name = type(model).__name__
    try:
        if model_name == "Qwen2_5_VLForConditionalGeneration":
            from .modeling_qwen2_5_vl import install_qwen2_5_vl

            patches = install_qwen2_5_vl(model)
        elif model_name == "Qwen3VLForConditionalGeneration":
            from .modeling_qwen3_vl import install_qwen3_vl

            patches = install_qwen3_vl(model)
        elif model_name in {"LlavaQwenForCausalLM", "LlavaLlamaForCausalLM"}:
            from .llava_arch import install_llava_next

            patches = install_llava_next(model)
        else:
            raise NotImplementedError(
                f"C² is not supported for {type(model).__module__}."
                f"{type(model).__qualname__}."
            )
    except Exception:
        for target in targets:
            if getattr(target, "c2_config", None) is config:
                delattr(target, "c2_config")
        raise

    setattr(model, "_c2_patches", patches)
    return model


__all__ = [
    "C2Config",
    "C2Diagnostics",
    "C2Output",
    "c2",
    "compress_c2",
]
