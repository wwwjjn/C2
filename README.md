# C²: Content-Aware Token Compression for Efficient Video LLMs (AAAI 2027)

<div align="center">
  <a href="https://wwwjjn.github.io/Portfolio-joonsik/">Joonsik Nam</a><sup>1</sup>,
  Hyunbin Kim<sup>1</sup>,
  <a href="https://hyunwoo137.github.io/">Hyunwoo Yu</a><sup>1</sup>,
  <a href="https://www.pnu-cvsp.com/members/kyeongbo-kong/">Kyeongbo Kong</a><sup>2†</sup>,
  <a href="https://vids.sogang.ac.kr/?cat=13">Suk-Ju Kang</a><sup>1†</sup>
  <br>
  <sup>1</sup>Sogang University &nbsp;&nbsp; <sup>2</sup>Pusan National University &nbsp;&nbsp; <sup>†</sup>Corresponding authors
</div>

<div align="center">
  <a href="https://arxiv.org/abs/2612.26061"><img src="https://img.shields.io/badge/arXiv-2612.26061-b31b1b.svg" alt="arXiv"></a>
  &nbsp;
  <a href="https://wwwjjn.github.io/C2-project-page/"><img src="https://img.shields.io/badge/Project-Page-2E8B57.svg" alt="Project page"></a>
  &nbsp;
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</div>

This is the official implementation of **C²: Content-Aware Token Compression
for Efficient Video LLMs** (AAAI 2027).

C² is a training-free, plug-and-play visual-token compression method for
video large language models. Wrap a supported model once with `c2()`, then
run inference normally.

## 🔖 Table of Contents

1. [News](#-news)
2. [Highlights](#-highlights)
3. [Motivation](#-motivation)
4. [Method](#-method)
5. [Supported Models](#-supported-models)
6. [Installation](#-installation)
7. [Quickstart](#-quickstart)
8. [Evaluation](#-evaluation)
9. [Repository Layout](#-repository-layout)
10. [Acknowledgement](#-acknowledgement)
11. [License](#-license)
12. [Citation](#-citation)

## 🔥 News

- [2026.12.07] C² code is released, with single-video inference examples and
  LMMs-Eval integrations for four video LLM families.
- [2026.12.01] C² is accepted to AAAI 2027.

## ✨ Highlights

![C² overview](assets/intro.png)

1. **Training-free and plug-and-play.** C² compresses visual tokens at
   inference time without fine-tuning the video LLM.
2. **Content-aware spatiotemporal compression.** C² combines adaptive
   frame-level anchoring, temporal correspondence, and global
   coverage-diversity selection.
3. **Exact budget matching.** The final selection stage matches the configured
   frame-aware visual-token budget.
4. **Ready-to-run integrations.** The repository supports Qwen2.5-VL, dense
   Qwen3-VL, LLaVA-OneVision, LLaVA-Video, and LMMs-Eval.

## 💡 Motivation

Video content follows temporal structures that are not confined to fixed
spatial locations or frame boundaries. Independent frame-level compression
can therefore fragment persistent visual evidence or retain redundant
observations. C² builds content-aware representatives first, links them
across adjacent frames, and allocates the final token budget among the
resulting temporal structures.

## 🌈 Method

![C² method](assets/method.png)

C² compresses frame-major visual features in three stages:

1. **Content-aware anchor extraction** selects per-frame representatives using
   pivoted feature coverage until the target coverage is met.
2. **Content-specific temporal merging** uses mutual-confidence
   correspondences to link redundant anchors across adjacent frames and merge
   each temporal structure.
3. **Global coverage-diversity selection** allocates the requested token
   budget among the merged candidates using their represented evidence and
   feature diversity.

## 🤖 Supported Models

| Model family | Single-video inference | Evaluation launcher |
| --- | --- | --- |
| Qwen2.5-VL | [`playground/qwen2_5_vl.py`](./playground/qwen2_5_vl.py) | [`scripts/qwen2_5_vl.sh`](./scripts/qwen2_5_vl.sh) |
| dense Qwen3-VL | [`playground/qwen3_vl.py`](./playground/qwen3_vl.py) | [`scripts/qwen3_vl.sh`](./scripts/qwen3_vl.sh) |
| LLaVA-OneVision | [`playground/llava_ov_infer.py`](./playground/llava_ov_infer.py) | [`scripts/llava_ov.sh`](./scripts/llava_ov.sh) |
| LLaVA-Video | [`playground/llava_vid_infer.py`](./playground/llava_vid_infer.py) | [`scripts/llava_vid.sh`](./scripts/llava_vid.sh) |

> [!NOTE]
> The current integration is inference-only and supports batch size 1 with
> one video per prompt. Mixed image/video prompts are not supported. When
> using Accelerate directly, call `c2()` before `Accelerator.prepare()` or
> `Accelerator.prepare_model()`.

## 📦 Installation

C² uses [uv](https://docs.astral.sh/uv/) for package management and targets
PyTorch 2.6.0 with the CUDA 12.4 wheel index.

1. Clone this repository:

   ```bash
   git clone https://github.com/wwwjjn/C2.git
   cd C2
   ```

2. Install the inference environment:

   ```bash
   uv sync --extra flash-attn
   ```

The launchers and playground examples use `flash_attention_2` by default. If
FlashAttention cannot be installed on the target system, install the base
environment instead:

```bash
uv sync
```

Then set `ATTN_IMPLEMENTATION="sdpa"` in an evaluation launcher or pass
`--attention sdpa` to a playground example.

### Hugging Face cache

The evaluation launchers use `HF_HOME` when it is set and
`~/.cache/huggingface` otherwise. Set `HF_HOME` (and, when needed,
`HF_DATASETS_CACHE`) before launching to use another location.

### Tests

The unit tests compare the Triton kernels with the PyTorch reference loops.
They run on CPU through the Triton interpreter:

```bash
uv run --extra test pytest tests
```

## 🚀 Quickstart

Wrap a supported model after loading it:

```python
from c2 import c2

model = c2(
    model,
    retention_ratio=0.05,
    target_coverage=0.95,
    temporal_temperature=0.07,
    temporal_confidence_threshold=0.8,
)
```

Single-video examples are provided in `playground/`, together with a
[Video-MME](https://github.com/MME-Benchmarks/Video-MME) example clip:

```bash
uv run python playground/qwen2_5_vl.py \
    --video-path assets/5wLv3pCqZ9o.mp4 \
    --question "Describe how the miniature bottle artwork is made." \
    --num-frames 32 \
    --enable-c2
```

The same interface is available for the other supported model families
through the playground files and evaluation launchers listed in the
[Supported Models](#-supported-models) table.

## 📊 Evaluation

All benchmark launchers use the bundled
[LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) integration. Each
launcher has a `USER CONFIGURATION` block at the top. Edit that block before
running an evaluation:

```bash
# scripts/qwen2_5_vl.sh
CUDA_VISIBLE_DEVICES="0,1"
NUM_PROCESSES="2"

PRETRAINED="Qwen/Qwen2.5-VL-7B-Instruct"
TASKS="videomme,mvbench"
MAX_NUM_FRAMES="32"
ATTN_IMPLEMENTATION="flash_attention_2"
RETENTION_RATIO="0.05"
TARGET_COVERAGE="0.95"
```

Then run the launcher:

```bash
bash scripts/qwen2_5_vl.sh
```

LLaVA launchers use `MAX_FRAMES_NUM` instead of `MAX_NUM_FRAMES`. Results are
written under the configured `OUTPUT_PATH`. Additional LMMs-Eval arguments can
be appended to the command, for example
`bash scripts/qwen2_5_vl.sh --limit 10`.

### Efficiency

End-to-end efficiency on Qwen2.5-VL-7B with 64 frames and 5% visual-token
retention (first 100 Video-MME samples, mean of 3 timed runs after 1 warm-up).
Latency is in milliseconds and peak GPU memory in GB. Compression spans the
vision-encoder exit to the language-model entry.

| Method | TFLOPs | Vision encoding | Compression | LLM forward | TTFT | Peak memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 66.1 | 601.8 | 0.0 | 874.1 | 1483.4 | 19.5 |
| HoliTom | 3.0 | 618.7 | 58.4 | 70.4 | 751.5 | 24.8 |
| FlashVID | 3.5 | 618.7 | 61.1 | 67.2 | 751.0 | 24.7 |
| UniComp | 3.5 | 612.3 | 136.5 | 66.1 | 819.5 | 20.4 |
| C² (Ours) | 3.5 | 601.8 | 92.5 | 65.5 | 764.1 | 19.5 |
| **C² (Ours, Triton)** | 3.5 | 601.8 | **15.1** | 65.5 | **686.7** | 19.5 |

C² (Ours) is the paper setting with PyTorch loops. In C² (Ours, Triton), the
two greedy loops (per-frame anchor extraction and global coverage-diversity
selection) run as Triton kernels, one launch per loop, with the same selected
tokens. This is the default on CUDA; set `C2_DISABLE_TRITON=1` to use the
PyTorch loops instead.

## 📁 Repository Layout

```text
assets/      README figures and the Video-MME example clip
c2/          C² algorithm and model-specific runtime integrations
llava/       minimal LLaVA-NeXT runtime for the supported LLaVA models
lmms-eval/   C²-enabled LMMs-Eval source tree
playground/  single-video inference examples
scripts/     installation and benchmark launchers
tests/       unit tests for the selection loops and Triton kernels
```

Model weights, datasets, generated outputs, caches, and virtual environments
are not distributed with this repository.

## 👏 Acknowledgement

This project is built on
[FlashVID](https://github.com/Fanziyang-v/FlashVID),
[LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT),
[LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval),
[Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), and
[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL). We thank the authors for
their open-source contributions.

## 📄 License

C² is released under the [MIT License](./LICENSE). Third-party components
remain subject to their original licenses; see [NOTICE](./NOTICE) for source
attribution.

## 📜 Citation

```bibtex
@misc{nam2026c2contentawaretokencompression,
      title={$C^2$: Content-Aware Token Compression for Efficient Video LLMs},
      author={Joonsik Nam and Hyunbin Kim and Hyunwoo Yu and Kyeongbo Kong and Suk-Ju Kang},
      year={2026},
      eprint={2612.26061},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.26061},
}
```
