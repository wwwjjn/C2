"""C2 forward implementation for dense Qwen3-VL models."""

from __future__ import annotations

from typing import Any

import torch

from .modeling_utils import (
    MethodPatch,
    compress_video_block,
    install_forward,
    is_compiling,
    locate_inner_model,
)


_OUTER_CLASS = "Qwen3VLForConditionalGeneration"
_INNER_CLASS = "Qwen3VLModel"


def qwen3_vl_forward(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    pixel_values=None,
    pixel_values_videos=None,
    image_grid_thw=None,
    video_grid_thw=None,
    cache_position=None,
    **kwargs,
):
    """Run the stock Qwen3-VL forward with C2 before the language model."""

    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError(
            "you must specify exactly one of input_ids or inputs_embeds"
        )
    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(input_ids)
    if pixel_values is not None and pixel_values_videos is not None:
        raise ValueError(
            "C2 supports one video per prompt and does not support a mixed "
            "image/video prefill"
        )

    image_mask = None
    video_mask = None
    if pixel_values is not None:
        image_embeds, deepstack_image_embeds = self.get_image_features(
            pixel_values, image_grid_thw
        )
        image_embeds = torch.cat(image_embeds, dim=0).to(
            inputs_embeds.device, inputs_embeds.dtype
        )
        image_mask, _ = self.get_placeholder_mask(
            input_ids,
            inputs_embeds=inputs_embeds,
            image_features=image_embeds,
        )
        inputs_embeds = inputs_embeds.masked_scatter(
            image_mask, image_embeds
        )

    video_embeds = None
    deepstack_video_embeds = None
    if pixel_values_videos is not None:
        video_embeds, deepstack_video_embeds = self.get_video_features(
            pixel_values_videos, video_grid_thw
        )
        video_embeds = torch.cat(video_embeds, dim=0).to(
            inputs_embeds.device, inputs_embeds.dtype
        )
        _, video_mask = self.get_placeholder_mask(
            input_ids,
            inputs_embeds=inputs_embeds,
            video_features=video_embeds,
        )
        inputs_embeds = inputs_embeds.masked_scatter(
            video_mask, video_embeds
        )

    visual_pos_masks = None
    deepstack_visual_embeds = None
    if image_mask is not None:
        image_mask = image_mask[..., 0]
        visual_pos_masks = image_mask
        deepstack_visual_embeds = deepstack_image_embeds
    elif video_mask is not None:
        video_mask = video_mask[..., 0]
        visual_pos_masks = video_mask
        deepstack_visual_embeds = deepstack_video_embeds

    if position_ids is None:
        attention_for_rope = (
            attention_mask
            if not isinstance(attention_mask, dict)
            else attention_mask["full_attention"]
        )
        if attention_for_rope is not None and attention_for_rope.ndim == 4:
            attention_for_rope = torch.diagonal(
                attention_for_rope[:, 0], dim1=1, dim2=2
            )
            if attention_for_rope.dtype.is_floating_point:
                attention_for_rope = (
                    attention_for_rope
                    / torch.finfo(attention_for_rope.dtype).min
                )
                attention_for_rope = (1.0 - attention_for_rope).int()

        prefill_compiled = is_compiling() and (
            (input_ids is not None and input_ids.shape[1] != 1)
            or inputs_embeds.shape[1] != 1
        )
        prefill_eager = not is_compiling() and (
            (cache_position is not None and cache_position[0] == 0)
            or (
                past_key_values is None
                or past_key_values.get_seq_length() == 0
            )
        )
        if prefill_compiled or prefill_eager or self.rope_deltas is None:
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw,
                video_grid_thw,
                attention_mask=attention_for_rope,
            )
            self.rope_deltas = rope_deltas
        else:
            batch_size, sequence_length, _ = inputs_embeds.shape
            delta = (
                (cache_position[0] + self.rope_deltas).to(
                    inputs_embeds.device
                )
                if cache_position is not None
                else 0
            )
            position_ids = torch.arange(
                sequence_length, device=inputs_embeds.device
            )
            position_ids = position_ids.view(1, -1).expand(
                batch_size, -1
            )
            if cache_position is not None:
                delta = delta.repeat_interleave(
                    batch_size // delta.shape[0], dim=0
                )
            position_ids = position_ids.add(delta)
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

    if video_embeds is not None and position_ids.shape[-1] > 1:
        repacked = compress_video_block(
            model=self,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            video_embeds=video_embeds,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache_position=cache_position,
            drop_vision_boundaries=True,
            visual_pos_masks=visual_pos_masks,
            deepstack_video_embeds=deepstack_visual_embeds,
        )
        inputs_embeds = repacked["inputs_embeds"]
        position_ids = repacked["position_ids"]
        attention_mask = repacked["attention_mask"]
        cache_position = repacked["cache_position"]
        visual_pos_masks = repacked["visual_pos_masks"]
        deepstack_visual_embeds = repacked[
            "deepstack_visual_embeds"
        ]

    outputs = self.language_model(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        cache_position=cache_position,
        visual_pos_masks=visual_pos_masks,
        deepstack_visual_embeds=deepstack_visual_embeds,
        **kwargs,
    )
    return _output_class()(
        last_hidden_state=outputs.last_hidden_state,
        past_key_values=outputs.past_key_values,
        rope_deltas=self.rope_deltas,
    )


def install_qwen3_vl(model: Any) -> tuple[MethodPatch]:
    """Install the C2-aware Qwen3-VL forward implementation."""

    inner = locate_inner_model(
        model,
        outer_class_name=_OUTER_CLASS,
        inner_class_name=_INNER_CLASS,
    )
    return (install_forward(inner, qwen3_vl_forward),)


def _output_class():
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLModelOutputWithPast,
    )

    return Qwen3VLModelOutputWithPast


__all__ = ["install_qwen3_vl", "qwen3_vl_forward"]
