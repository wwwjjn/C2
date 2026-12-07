"""C2 forward implementation for dense Qwen2.5-VL models."""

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


_OUTER_CLASS = "Qwen2_5_VLForConditionalGeneration"
_INNER_CLASS = "Qwen2_5_VLModel"


def qwen2_5_vl_forward(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    use_cache=None,
    output_attentions=None,
    output_hidden_states=None,
    return_dict=None,
    pixel_values=None,
    pixel_values_videos=None,
    image_grid_thw=None,
    video_grid_thw=None,
    rope_deltas=None,
    cache_position=None,
    second_per_grid_ts=None,
    **kwargs,
):
    """Run the stock Qwen2.5-VL forward with C2 before the language model."""

    output_attentions = (
        output_attentions
        if output_attentions is not None
        else self.config.output_attentions
    )
    output_hidden_states = (
        output_hidden_states
        if output_hidden_states is not None
        else self.config.output_hidden_states
    )
    return_dict = (
        return_dict if return_dict is not None else self.config.use_return_dict
    )
    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(input_ids)

    if pixel_values is not None and pixel_values_videos is not None:
        raise ValueError(
            "C2 supports one video per prompt and does not support a mixed "
            "image/video prefill"
        )
    if pixel_values is not None:
        image_embeds = self.get_image_features(pixel_values, image_grid_thw)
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
    if pixel_values_videos is not None:
        if input_ids is None:
            raise ValueError("C2 requires input_ids during a video prefill")
        video_embeds = self.get_video_features(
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

    if position_ids is None:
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
                second_per_grid_ts=second_per_grid_ts,
                attention_mask=attention_mask,
            )
            self.rope_deltas = rope_deltas
        else:
            batch_size, sequence_length, _ = inputs_embeds.shape
            position_ids = torch.arange(
                sequence_length, device=inputs_embeds.device
            )
            position_ids = position_ids.view(1, 1, -1).expand(
                3, batch_size, -1
            )
            if cache_position is not None:
                delta = (cache_position[0] + self.rope_deltas).to(
                    inputs_embeds.device
                )
            else:
                delta = torch.zeros(
                    (batch_size, sequence_length),
                    device=inputs_embeds.device,
                )
            delta = delta.repeat_interleave(
                batch_size // delta.shape[0], dim=1
            )
            position_ids = position_ids + delta.to(position_ids.device)

    if (
        video_embeds is not None
        and position_ids.shape[-1] > 1
    ):
        repacked = compress_video_block(
            model=self,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            video_embeds=video_embeds,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache_position=cache_position,
            drop_vision_boundaries=False,
        )
        inputs_embeds = repacked["inputs_embeds"]
        position_ids = repacked["position_ids"]
        attention_mask = repacked["attention_mask"]
        cache_position = repacked["cache_position"]

    outputs = self.language_model(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=True,
        cache_position=cache_position,
        **kwargs,
    )
    output = _output_class()(
        last_hidden_state=outputs.last_hidden_state,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        rope_deltas=self.rope_deltas,
    )
    return output if return_dict else output.to_tuple()


def install_qwen2_5_vl(model: Any) -> tuple[MethodPatch]:
    """Install the C2-aware Qwen2.5-VL forward implementation."""

    inner = locate_inner_model(
        model,
        outer_class_name=_OUTER_CLASS,
        inner_class_name=_INNER_CLASS,
    )
    return (install_forward(inner, qwen2_5_vl_forward),)


def _output_class():
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VLModelOutputWithPast,
    )

    return Qwen2_5_VLModelOutputWithPast


__all__ = ["install_qwen2_5_vl", "qwen2_5_vl_forward"]
