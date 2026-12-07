"""Shared helpers for model-specific C2 forward implementations."""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Any, Callable

import torch

from .configuration_c2 import C2Config
from .core import compress_c2


@dataclass
class MethodPatch:
    """One instance method replaced by a C2 runtime installer."""

    target: Any
    attribute: str
    had_instance_attribute: bool
    previous_instance_value: Any

    def restore(self) -> None:
        """Restore the exact instance state that preceded installation."""

        if self.had_instance_attribute:
            setattr(self.target, self.attribute, self.previous_instance_value)
        else:
            delattr(self.target, self.attribute)


def locate_inner_model(
    model: Any,
    *,
    outer_class_name: str,
    inner_class_name: str,
) -> Any:
    """Return the dense multimodal model contained in a supported model."""

    class_name = type(model).__name__
    if class_name == inner_class_name:
        return model
    if class_name != outer_class_name:
        raise TypeError(
            f"expected {outer_class_name} or {inner_class_name}, got "
            f"{type(model).__module__}.{type(model).__qualname__}"
        )
    inner = getattr(model, "model", None)
    if inner is None or type(inner).__name__ != inner_class_name:
        raise TypeError(
            f"{outer_class_name}.model must be {inner_class_name}, got "
            f"{type(inner).__module__}.{type(inner).__qualname__}"
        )
    return inner


def actual_forward_attribute(module: Any) -> str:
    """Return the forward implementation used below an Accelerate hook."""

    if callable(getattr(module, "_old_forward", None)):
        return "_old_forward"
    return "forward"


def install_forward(
    target: Any,
    forward: Callable[..., Any],
) -> MethodPatch:
    """Install a model-specific forward below any Accelerate hook."""

    attribute = actual_forward_attribute(target)
    original = getattr(target, attribute, None)
    if not callable(original):
        raise TypeError(
            f"{type(target).__module__}.{type(target).__qualname__}.{attribute} "
            "must be callable"
        )
    instance_vars = vars(target)
    patch = MethodPatch(
        target=target,
        attribute=attribute,
        had_instance_attribute=attribute in instance_vars,
        previous_instance_value=instance_vars.get(attribute),
    )
    setattr(target, attribute, types.MethodType(forward, target))
    return patch


def compress_video_block(
    *,
    model: Any,
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    video_embeds: torch.Tensor,
    video_grid_thw: torch.Tensor,
    position_ids: Any,
    attention_mask: Any,
    cache_position: Any,
    drop_vision_boundaries: bool,
    visual_pos_masks: Any = None,
    deepstack_video_embeds: Any = None,
) -> dict[str, Any]:
    """Run C2 and repack a Qwen video prefill before the language model."""

    if not isinstance(getattr(model, "c2_config", None), C2Config):
        raise TypeError(
            f"{type(model).__qualname__}.c2_config must be a C2Config"
        )
    if (
        not torch.is_tensor(input_ids)
        or input_ids.ndim != 2
        or input_ids.shape[0] != 1
    ):
        raise ValueError("C2 currently requires Qwen input_ids shaped [1, sequence]")
    if inputs_embeds.ndim != 3 or inputs_embeds.shape[0] != 1:
        raise ValueError(
            "C2 currently requires Qwen inputs_embeds shaped [1, sequence, hidden]"
        )
    frame_count = single_video_frame_count(video_grid_thw)
    video_token_id = getattr(model.config, "video_token_id", None)
    if video_token_id is None:
        raise TypeError("Qwen config must define video_token_id")
    video_positions = torch.where(input_ids[0] == int(video_token_id))[0]
    visual_count = int(video_positions.numel())
    if visual_count == 0:
        raise ValueError("the Qwen video prefill contains no video tokens")
    if video_embeds.ndim != 2 or video_embeds.shape[0] != visual_count:
        raise ValueError(
            "Qwen video embeddings and video placeholder tokens must have "
            f"the same length, got {tuple(video_embeds.shape)} and {visual_count}"
        )
    if visual_count % frame_count:
        raise ValueError(
            f"{visual_count} video tokens cannot be divided across "
            f"{frame_count} frames"
        )

    video_features = video_embeds.reshape(
        frame_count, visual_count // frame_count, -1
    )
    output = compress_c2(video_features, model.c2_config)
    representative_indices = output.representative_indices.to(
        device=video_positions.device,
        dtype=torch.long,
    )
    compressed = output.compressed_features.to(
        device=inputs_embeds.device,
        dtype=inputs_embeds.dtype,
    )
    if compressed.shape != (
        representative_indices.numel(),
        inputs_embeds.shape[-1],
    ):
        raise RuntimeError(
            "C2 returned an invalid compressed feature shape "
            f"{tuple(compressed.shape)}"
        )

    selected_video_positions = video_positions.index_select(
        0, representative_indices
    )
    sequence_length = int(inputs_embeds.shape[1])
    keep_mask = torch.ones(
        sequence_length, dtype=torch.bool, device=input_ids.device
    )
    keep_mask[video_positions] = False
    keep_mask[selected_video_positions] = True
    if drop_vision_boundaries:
        for name in ("vision_start_token_id", "vision_end_token_id"):
            token_id = getattr(model.config, name, None)
            if token_id is not None:
                keep_mask[input_ids[0] == int(token_id)] = False
    keep_indices = torch.where(keep_mask)[0]

    repacked_embeds = inputs_embeds.clone()
    repacked_embeds[
        0, selected_video_positions.to(repacked_embeds.device)
    ] = compressed
    repacked_embeds = repacked_embeds.index_select(
        1, keep_indices.to(repacked_embeds.device)
    )
    replacements: dict[str, Any] = {
        "inputs_embeds": repacked_embeds,
        "position_ids": select_sequence(
            position_ids, keep_indices, sequence_length
        ),
        "attention_mask": select_sequence(
            attention_mask, keep_indices, sequence_length
        ),
        "cache_position": select_sequence(
            cache_position, keep_indices, sequence_length
        ),
    }
    if deepstack_video_embeds is not None or visual_pos_masks is not None:
        if visual_pos_masks is None:
            raise TypeError("Qwen3-VL must provide visual_pos_masks")
        replacements["visual_pos_masks"] = select_sequence(
            visual_pos_masks, keep_indices, sequence_length
        )
        replacements["deepstack_visual_embeds"] = select_deepstack(
            deepstack_video_embeds,
            representative_indices,
            visual_count,
        )
    return replacements


def single_video_frame_count(video_grid_thw: Any) -> int:
    """Validate one Qwen video grid and return its temporal length."""

    if (
        not torch.is_tensor(video_grid_thw)
        or video_grid_thw.ndim != 2
        or tuple(video_grid_thw.shape) != (1, 3)
    ):
        shape = (
            tuple(video_grid_thw.shape)
            if torch.is_tensor(video_grid_thw)
            else type(video_grid_thw).__qualname__
        )
        raise ValueError(
            "C2 requires video_grid_thw with shape [1, 3], got "
            f"{shape}"
        )
    frame_count = int(video_grid_thw[0, 0].item())
    if frame_count <= 0:
        raise ValueError(
            f"video_grid_thw contains invalid frame count {frame_count}"
        )
    return frame_count


def select_deepstack(
    deepstack_visual_embeds: Any,
    representative_indices: torch.Tensor,
    visual_count: int,
) -> list[torch.Tensor]:
    """Apply C2 representative indices to every Qwen3 DeepStack stream."""

    if not isinstance(deepstack_visual_embeds, (list, tuple)):
        raise TypeError("Qwen3-VL deepstack embeddings must be a list or tuple")
    selected: list[torch.Tensor] = []
    for stream in deepstack_visual_embeds:
        if (
            not torch.is_tensor(stream)
            or stream.ndim != 2
            or stream.shape[0] != visual_count
        ):
            shape = (
                tuple(stream.shape)
                if torch.is_tensor(stream)
                else type(stream).__qualname__
            )
            raise ValueError(
                "each Qwen3-VL DeepStack stream must have shape "
                f"[{visual_count}, hidden], got {shape}"
            )
        selected.append(
            stream.index_select(
                0, representative_indices.to(stream.device)
            )
        )
    return selected


def select_sequence(
    value: Any,
    indices: torch.Tensor,
    original_length: int,
) -> Any:
    """Select one shortened sequence from supported Qwen tensor containers."""

    if value is None:
        return None
    if isinstance(value, dict):
        return {
            key: select_sequence(item, indices, original_length)
            for key, item in value.items()
        }
    if not torch.is_tensor(value):
        raise TypeError(
            "C2 cannot repack a non-tensor sequence argument of type "
            f"{type(value).__qualname__}"
        )
    if value.ndim == 0 or value.shape[-1] != original_length:
        return value
    selected = indices.to(value.device)
    if value.ndim >= 4 and value.shape[-2] == original_length:
        value = value.index_select(-2, selected)
    return value.index_select(-1, selected)


def is_compiling() -> bool:
    """Return whether PyTorch is tracing or compiling the current forward."""

    compiler = getattr(torch, "compiler", None)
    if compiler is None:
        return False
    check = getattr(compiler, "is_compiling", None)
    return bool(check()) if callable(check) else False
