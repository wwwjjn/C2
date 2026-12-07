"""C² runtime integration for LLaVA-OneVision and LLaVA-Video."""

from __future__ import annotations

import math
import types
from typing import Any

import torch

from .configuration_c2 import C2Config
from .core import compress_c2
from .modeling_utils import MethodPatch


_SUPPORTED_MODEL_CLASSES = {
    "LlavaLlamaForCausalLM",
    "LlavaQwenForCausalLM",
}


def install_llava_next(model: Any) -> tuple[MethodPatch]:
    """Install C² at LLaVA's pooled vision-feature boundary.

    The integration is inference-only and supports one video in a batch. It
    compresses projected, spatially pooled frame features before LLaVA adds
    frame/grid newline tokens and before the visual features are inserted into
    the language-model sequence.
    """

    target = _find_llava_model(model)
    config = _find_c2_config(model, target)
    original = getattr(target, "prepare_inputs_labels_for_multimodal", None)
    if not callable(original):
        raise TypeError(
            f"{type(target).__module__}.{type(target).__qualname__}."
            "prepare_inputs_labels_for_multimodal must be callable"
        )

    def wrapped(
        this,
        input_ids,
        position_ids,
        attention_mask,
        past_key_values,
        labels,
        images,
        modalities=["image"],
        image_sizes=None,
    ):
        if (
            images is None
            or not torch.is_tensor(input_ids)
            or input_ids.ndim != 2
            or input_ids.shape[1] <= 1
            or this.get_vision_tower() is None
        ):
            return original(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                images,
                modalities,
                image_sizes,
            )

        modality_list = (
            [modalities] if isinstance(modalities, str) else list(modalities)
        )
        if "video" not in modality_list:
            return original(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                images,
                modalities,
                image_sizes,
            )
        return _prepare_video_inputs(
            config,
            this,
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            labels=labels,
            images=images,
            modalities=modality_list,
        )

    instance_vars = vars(target)
    patch = MethodPatch(
        target=target,
        attribute="prepare_inputs_labels_for_multimodal",
        had_instance_attribute=(
            "prepare_inputs_labels_for_multimodal" in instance_vars
        ),
        previous_instance_value=instance_vars.get(
            "prepare_inputs_labels_for_multimodal"
        ),
    )
    setattr(
        target,
        "prepare_inputs_labels_for_multimodal",
        types.MethodType(wrapped, target),
    )
    return (patch,)


def _find_llava_model(model: Any) -> Any:
    candidates: list[Any] = [model]
    module = getattr(model, "module", None)
    if module is not None:
        candidates.append(module)

    for candidate in tuple(candidates):
        old_forward = getattr(candidate, "_old_forward", None)
        owner = getattr(old_forward, "__self__", None)
        if owner is not None:
            candidates.append(owner)

    for candidate in candidates:
        if (
            type(candidate).__name__ in _SUPPORTED_MODEL_CLASSES
            and callable(
                getattr(
                    candidate,
                    "prepare_inputs_labels_for_multimodal",
                    None,
                )
            )
        ):
            return candidate

    qualified_name = f"{type(model).__module__}.{type(model).__qualname__}"
    raise TypeError(
        "install_llava_next requires a dense LLaVA-OneVision or LLaVA-Video "
        f"causal LM, got {qualified_name}."
    )


def _find_c2_config(model: Any, target: Any) -> C2Config:
    for candidate in (
        model,
        target,
        getattr(target, "model", None),
    ):
        config = getattr(candidate, "c2_config", None)
        if config is not None:
            if not isinstance(config, C2Config):
                raise TypeError(
                    "c2_config must be a C2Config, got "
                    f"{type(config).__qualname__}."
                )
            return config
    raise TypeError(
        f"{type(target).__qualname__}.c2_config must be a C2Config"
    )


def _prepare_video_inputs(
    config: C2Config,
    model: Any,
    *,
    input_ids: torch.Tensor,
    position_ids: Any,
    attention_mask: Any,
    past_key_values: Any,
    labels: Any,
    images: Any,
    modalities: list[str],
) -> tuple[Any, ...]:
    if input_ids.shape[0] != 1:
        raise ValueError(
            "C² LLaVA integration currently supports batch_size=1."
        )
    if modalities != ["video"]:
        raise ValueError(
            "C² LLaVA integration requires exactly one video modality and "
            "does not support mixed image/video requests."
        )
    if getattr(model.config, "add_faster_video", False):
        raise ValueError(
            "LLaVA add_faster_video is outside the C² runtime contract."
        )

    video = _single_video_tensor(images)
    encoded_features = model.encode_images(video)
    if isinstance(encoded_features, (tuple, list)):
        encoded_features = encoded_features[0]
    if (
        not torch.is_tensor(encoded_features)
        or encoded_features.ndim != 3
        or encoded_features.shape[0] != video.shape[0]
    ):
        shape = (
            tuple(encoded_features.shape)
            if torch.is_tensor(encoded_features)
            else type(encoded_features).__qualname__
        )
        raise ValueError(
            "LLaVA encode_images must return [frames, tokens, hidden] "
            f"features for a video, got {shape}."
        )

    pooled_features = model.get_2dPool(encoded_features)
    if not torch.is_tensor(pooled_features) or pooled_features.ndim != 3:
        shape = (
            tuple(pooled_features.shape)
            if torch.is_tensor(pooled_features)
            else type(pooled_features).__qualname__
        )
        raise ValueError(
            "LLaVA spatial pooling must return [frames, tokens, hidden] "
            f"features, got {shape}."
        )

    output = compress_c2(pooled_features, config)
    compressed, representative_indices = _ordered_output(
        output,
        pooled_features,
    )
    visual_features = _format_visual_features(
        model,
        compressed,
        representative_indices,
        num_frames=pooled_features.shape[0],
        tokens_per_frame=pooled_features.shape[1],
    )
    return _insert_visual_features(
        model,
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        labels=labels,
        visual_features=visual_features,
    )


def _single_video_tensor(images: Any) -> torch.Tensor:
    if isinstance(images, list):
        if len(images) != 1 or not torch.is_tensor(images[0]):
            raise ValueError(
                "C² LLaVA integration requires a one-element video tensor "
                "list."
            )
        video = images[0]
    elif torch.is_tensor(images) and images.ndim == 5:
        if images.shape[0] != 1:
            raise ValueError(
                "C² LLaVA integration requires one video, not a video batch."
            )
        video = images[0]
    elif torch.is_tensor(images):
        video = images
    else:
        raise ValueError(
            "C² LLaVA integration requires video frames in a tensor."
        )

    if video.ndim == 3:
        video = video.unsqueeze(0)
    if video.ndim != 4 or video.shape[0] <= 0:
        shape = tuple(video.shape)
        raise ValueError(
            "A LLaVA video must have shape [frames, channels, height, width], "
            f"got {shape}."
        )
    return video


def _ordered_output(
    output: Any,
    pooled_features: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    compressed = output.compressed_features
    representative_indices = output.representative_indices
    if not torch.is_tensor(compressed) or compressed.ndim != 2:
        raise RuntimeError(
            "compress_c2 must return [tokens, hidden] compressed features."
        )
    if (
        not torch.is_tensor(representative_indices)
        or representative_indices.ndim != 1
        or representative_indices.numel() != compressed.shape[0]
    ):
        raise RuntimeError(
            "compress_c2 must return one representative index per feature."
        )
    if compressed.shape[-1] != pooled_features.shape[-1]:
        raise RuntimeError(
            "compress_c2 changed the LLaVA visual hidden dimension."
        )

    input_token_count = pooled_features.shape[0] * pooled_features.shape[1]
    representative_indices = representative_indices.to(
        device=pooled_features.device,
        dtype=torch.long,
    )
    if representative_indices.numel() == 0:
        raise RuntimeError(
            "compress_c2 returned no LLaVA visual token."
        )
    invalid = (representative_indices < 0) | (
        representative_indices >= input_token_count
    )
    if bool(invalid.any()):
        raise RuntimeError(
            "compress_c2 returned a representative index outside the pooled "
            "LLaVA visual-token range."
        )
    if (
        torch.unique(representative_indices).numel()
        != representative_indices.numel()
    ):
        raise RuntimeError(
            "compress_c2 returned duplicate LLaVA representative indices."
        )

    order = torch.argsort(representative_indices)
    representative_indices = representative_indices.index_select(0, order)
    compressed = compressed.index_select(0, order.to(compressed.device))
    compressed = compressed.to(
        device=pooled_features.device,
        dtype=pooled_features.dtype,
    )
    return compressed, representative_indices


def _format_visual_features(
    model: Any,
    compressed: torch.Tensor,
    representative_indices: torch.Tensor,
    *,
    num_frames: int,
    tokens_per_frame: int,
) -> torch.Tensor:
    patch_merge_type = getattr(model.config, "mm_patch_merge_type", "flat")
    if patch_merge_type == "flat":
        return compressed
    if not patch_merge_type.startswith("spatial"):
        raise ValueError(
            f"Unsupported LLaVA mm_patch_merge_type {patch_merge_type!r}."
        )

    newline_position = getattr(
        model.config,
        "mm_newline_position",
        "one_token",
    )
    if newline_position == "no_token":
        return compressed
    if newline_position == "one_token":
        if "unpad" not in patch_merge_type:
            return compressed
        return torch.cat((compressed, _newline_token(model, compressed)), dim=0)

    frame_indices = torch.div(
        representative_indices,
        tokens_per_frame,
        rounding_mode="floor",
    )
    formatted: list[torch.Tensor] = []
    if newline_position == "frame":
        newline = _newline_token(model, compressed)
        for frame_index in range(num_frames):
            formatted.append(compressed[frame_indices == frame_index])
            formatted.append(newline)
    elif newline_position == "grid":
        grid_size = math.isqrt(tokens_per_frame)
        if grid_size * grid_size != tokens_per_frame:
            raise ValueError(
                "LLaVA grid newlines require a square pooled visual-token "
                f"grid, got {tokens_per_frame} tokens per frame."
            )
        row_indices = torch.div(
            representative_indices % tokens_per_frame,
            grid_size,
            rounding_mode="floor",
        )
        newline = _newline_token(model, compressed)
        for frame_index in range(num_frames):
            for row_index in range(grid_size):
                mask = (frame_indices == frame_index) & (
                    row_indices == row_index
                )
                if bool(mask.any()):
                    formatted.append(compressed[mask])
                    formatted.append(newline)
    else:
        raise ValueError(
            f"Unsupported LLaVA mm_newline_position {newline_position!r}."
        )
    return torch.cat(formatted, dim=0)


def _newline_token(model: Any, reference: torch.Tensor) -> torch.Tensor:
    newline = getattr(model.get_model(), "image_newline", None)
    if not torch.is_tensor(newline) or newline.ndim != 1:
        raise TypeError(
            "LLaVA spatial newline formatting requires image_newline."
        )
    return newline.to(
        device=reference.device,
        dtype=reference.dtype,
    ).unsqueeze(0)


def _insert_visual_features(
    model: Any,
    *,
    input_ids: torch.Tensor,
    position_ids: Any,
    attention_mask: Any,
    past_key_values: Any,
    labels: Any,
    visual_features: torch.Tensor,
) -> tuple[Any, ...]:
    if (
        getattr(model.config, "tune_mm_mlp_adapter", False)
        and getattr(model.config, "mm_use_im_start_end", False)
    ):
        raise NotImplementedError(
            "C² LLaVA runtime does not support mm_use_im_start_end adapter "
            "tuning."
        )
    if attention_mask is not None and (
        not torch.is_tensor(attention_mask)
        or attention_mask.shape != input_ids.shape
    ):
        raise ValueError(
            "LLaVA attention_mask must match input_ids."
        )
    if labels is not None and (
        not torch.is_tensor(labels) or labels.shape != input_ids.shape
    ):
        raise ValueError("LLaVA labels must match input_ids.")

    from llava.constants import IMAGE_TOKEN_INDEX, IGNORE_INDEX

    valid_mask = (
        torch.ones_like(input_ids, dtype=torch.bool)
        if attention_mask is None
        else attention_mask.bool()
    )
    valid_ids = input_ids[0, valid_mask[0]]
    placeholder_positions = torch.where(valid_ids == IMAGE_TOKEN_INDEX)[0]
    if placeholder_positions.numel() != 1:
        raise ValueError(
            "C² LLaVA integration requires exactly one image-token "
            f"placeholder, found {placeholder_positions.numel()}."
        )
    placeholder = int(placeholder_positions[0].item())

    if labels is None:
        valid_labels = torch.full_like(valid_ids, IGNORE_INDEX)
    else:
        valid_labels = labels[0, valid_mask[0]]

    embed_tokens = model.get_model().embed_tokens
    prefix = embed_tokens(valid_ids[:placeholder])
    suffix = embed_tokens(valid_ids[placeholder + 1 :])
    visual_features = visual_features.to(
        device=prefix.device,
        dtype=prefix.dtype,
    )
    if visual_features.shape[-1] != prefix.shape[-1]:
        raise RuntimeError(
            "C² visual features do not match the LLaVA token embedding "
            "dimension."
        )
    inputs_embeds = torch.cat((prefix, visual_features, suffix), dim=0)

    visual_labels = torch.full(
        (visual_features.shape[0],),
        IGNORE_INDEX,
        dtype=valid_labels.dtype,
        device=valid_labels.device,
    )
    output_labels = torch.cat(
        (
            valid_labels[:placeholder],
            visual_labels,
            valid_labels[placeholder + 1 :],
        ),
        dim=0,
    )

    max_length = getattr(model.config, "tokenizer_model_max_length", None)
    if max_length is not None:
        inputs_embeds = inputs_embeds[:max_length]
        output_labels = output_labels[:max_length]

    sequence_length = inputs_embeds.shape[0]
    new_position_ids = torch.arange(
        sequence_length,
        dtype=(
            position_ids.dtype
            if torch.is_tensor(position_ids)
            else torch.long
        ),
        device=input_ids.device,
    ).unsqueeze(0)
    new_attention_mask = torch.ones(
        (1, sequence_length),
        dtype=(
            attention_mask.dtype
            if torch.is_tensor(attention_mask)
            else torch.bool
        ),
        device=input_ids.device,
    )

    return (
        None,
        None if position_ids is None else new_position_ids,
        None if attention_mask is None else new_attention_mask,
        past_key_values,
        inputs_embeds.unsqueeze(0),
        None if labels is None else output_labels.unsqueeze(0),
    )


__all__ = ["install_llava_next"]
