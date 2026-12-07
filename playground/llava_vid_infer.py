"""Run C² inference with LLaVA-Video on one local video."""

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from decord import VideoReader, cpu
from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import get_model_name_from_path, tokenizer_image_token
from llava.model.builder import load_pretrained_model
from transformers.hf_argparser import HfArgumentParser


@dataclass
class InferenceArguments:
    video_path: str = field(metadata={"help": "Path to a local video file."})
    question: str = "What is happening in this video?"
    model_path: str = "lmms-lab/LLaVA-Video-7B-Qwen2"
    num_frames: int = 64
    max_new_tokens: int = 512
    attention: str = "flash_attention_2"
    enable_c2: bool = False
    retention_ratio: float = 0.05
    target_coverage: float = 0.95
    temporal_temperature: float = 0.07
    temporal_confidence_threshold: float = 0.8


def load_video(video_path: str, num_frames: int) -> np.ndarray:
    reader = VideoReader(video_path, ctx=cpu(0))
    indices = np.linspace(
        0,
        len(reader) - 1,
        num_frames,
        dtype=int,
    )
    return reader.get_batch(indices.tolist()).asnumpy()


def load_model(arguments: InferenceArguments):
    model_name = get_model_name_from_path(arguments.model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        arguments.model_path,
        None,
        model_name,
        device_map="auto",
        attn_implementation=arguments.attention,
        overwrite_config={
            "mm_spatial_pool_mode": "average",
            "mm_newline_position": "frame",
        },
        multimodal=True,
    )
    model.eval()
    if arguments.enable_c2:
        from c2 import c2

        model = c2(
            model,
            retention_ratio=arguments.retention_ratio,
            target_coverage=arguments.target_coverage,
            temporal_temperature=arguments.temporal_temperature,
            temporal_confidence_threshold=(
                arguments.temporal_confidence_threshold
            ),
        )
    return tokenizer, model, image_processor


@torch.inference_mode()
def run_inference(arguments: InferenceArguments) -> str:
    tokenizer, model, image_processor = load_model(arguments)
    video_frames = load_video(arguments.video_path, arguments.num_frames)
    frames = image_processor.preprocess(
        video_frames,
        return_tensors="pt",
    )["pixel_values"].to(device=model.device, dtype=torch.float16)

    conversation = copy.deepcopy(conv_templates["qwen_1_5"])
    conversation.append_message(
        conversation.roles[0],
        f"{DEFAULT_IMAGE_TOKEN}\n{arguments.question}",
    )
    conversation.append_message(conversation.roles[1], None)
    input_ids = tokenizer_image_token(
        conversation.get_prompt(),
        tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    ).unsqueeze(0).to(model.device)
    image_sizes = [
        (frame.shape[1], frame.shape[0]) for frame in video_frames
    ]
    output_ids = model.generate(
        input_ids,
        images=[frames],
        image_sizes=image_sizes,
        modalities=["video"],
        do_sample=False,
        max_new_tokens=arguments.max_new_tokens,
    )
    return tokenizer.batch_decode(
        output_ids,
        skip_special_tokens=True,
    )[0]


def main() -> None:
    parser = HfArgumentParser(InferenceArguments)
    (arguments,) = parser.parse_args_into_dataclasses()
    print(run_inference(arguments))


if __name__ == "__main__":
    main()
