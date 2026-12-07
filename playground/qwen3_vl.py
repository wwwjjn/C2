"""Run C² inference with dense Qwen3-VL on one local video."""

from dataclasses import dataclass, field

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.hf_argparser import HfArgumentParser


@dataclass
class InferenceArguments:
    video_path: str = field(metadata={"help": "Path to a local video file."})
    question: str = "What is happening in this video?"
    model_path: str = "Qwen/Qwen3-VL-8B-Instruct"
    num_frames: int = 32
    max_new_tokens: int = 512
    attention: str = "flash_attention_2"
    enable_c2: bool = False
    retention_ratio: float = 0.05
    target_coverage: float = 0.95
    temporal_temperature: float = 0.07
    temporal_confidence_threshold: float = 0.8


def load_model(arguments: InferenceArguments):
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        arguments.model_path,
        dtype="auto",
        device_map="auto",
        attn_implementation=arguments.attention,
    ).eval()
    processor = AutoProcessor.from_pretrained(arguments.model_path)
    return model, processor


@torch.inference_mode()
def run_inference(arguments: InferenceArguments) -> str:
    model, processor = load_model(arguments)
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

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": arguments.video_path,
                    "nframes": arguments.num_frames,
                },
                {"type": "text", "text": arguments.question},
            ],
        },
    ]
    images, videos, video_kwargs = process_vision_info(
        messages,
        return_video_kwargs=True,
        image_patch_size=16,
        return_video_metadata=True,
    )
    video_metadata = None
    if videos is not None:
        videos, video_metadata = map(list, zip(*videos))
    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(
        text=prompt,
        images=images,
        videos=videos,
        video_metadata=video_metadata,
        padding=True,
        return_tensors="pt",
        **video_kwargs,
    ).to(model.device)
    generated_ids = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=arguments.max_new_tokens,
    )
    generated_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    return processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]


def main() -> None:
    parser = HfArgumentParser(InferenceArguments)
    (arguments,) = parser.parse_args_into_dataclasses()
    print(run_inference(arguments))


if __name__ == "__main__":
    main()
