#!/usr/bin/env bash
set -euo pipefail

C2_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$C2_ROOT/scripts/hf_cache_env.sh"

# =============================================================================
# USER CONFIGURATION
# Edit the values below, then run: bash scripts/llava_vid.sh
# =============================================================================

# Hardware
CUDA_VISIBLE_DEVICES="0"  # Use commas for multiple GPUs, for example: "0,1"
NUM_PROCESSES="1"         # Set to the GPU count for data-parallel evaluation
MAIN_PROCESS_PORT="29500" # Change when running multiple launchers

# Model and evaluation
PRETRAINED="lmms-lab/LLaVA-Video-7B-Qwen2"
TASKS="videomme,mvbench,longvideobench_val_v,mlvu_test"
MAX_FRAMES_NUM="64"
ATTN_IMPLEMENTATION="flash_attention_2"  # flash_attention_2, sdpa, or eager
OUTPUT_PATH="$C2_ROOT/outputs/llava_video"

# C² compression
RETENTION_RATIO="0.05"
# Explained frame-feature energy; residual threshold is 1 - this value.
TARGET_COVERAGE="0.95"
TEMPORAL_TEMPERATURE="0.07"
TEMPORAL_CONFIDENCE_THRESHOLD="0.8"

# =============================================================================
# LAUNCH COMMAND
# No changes are normally needed below this line.
# =============================================================================

export CUDA_VISIBLE_DEVICES

MODEL_ARGS="pretrained=$PRETRAINED"
MODEL_ARGS+=",device_map=auto"
MODEL_ARGS+=",attn_implementation=$ATTN_IMPLEMENTATION"
MODEL_ARGS+=",max_frames_num=$MAX_FRAMES_NUM"
MODEL_ARGS+=",conv_template=qwen_1_5"
MODEL_ARGS+=",force_sample=true"
MODEL_ARGS+=",add_time_instruction=false"
MODEL_ARGS+=",mm_spatial_pool_mode=average"
MODEL_ARGS+=",mm_newline_position=frame"
MODEL_ARGS+=",enable_c2=true"
MODEL_ARGS+=",retention_ratio=$RETENTION_RATIO"
MODEL_ARGS+=",target_coverage=$TARGET_COVERAGE"
MODEL_ARGS+=",temporal_temperature=$TEMPORAL_TEMPERATURE"
MODEL_ARGS+=",temporal_confidence_threshold=$TEMPORAL_CONFIDENCE_THRESHOLD"

if [[ -v PYTHONPATH ]]; then
    if [[ -n "$PYTHONPATH" ]]; then
        export PYTHONPATH="$C2_ROOT/lmms-eval:$PYTHONPATH"
    else
        export PYTHONPATH="$C2_ROOT/lmms-eval"
    fi
else
    export PYTHONPATH="$C2_ROOT/lmms-eval"
fi

echo "Starting C² evaluation"
echo "  Model:       $PRETRAINED"
echo "  GPUs:        $CUDA_VISIBLE_DEVICES"
echo "  Processes:   $NUM_PROCESSES"
echo "  Frames:      $MAX_FRAMES_NUM"
echo "  Tasks:       $TASKS"
echo "  Retention:   $RETENTION_RATIO"
echo "  Coverage:    $TARGET_COVERAGE"
echo "  Output:      $OUTPUT_PATH"

exec uv run --project "$C2_ROOT" python -m accelerate.commands.launch \
    --main_process_port "$MAIN_PROCESS_PORT" \
    --num_processes "$NUM_PROCESSES" \
    -m lmms_eval \
    --force_simple \
    --model llava_vid \
    --model_args "$MODEL_ARGS" \
    --tasks "$TASKS" \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix c2_llava_video \
    --output_path "$OUTPUT_PATH" \
    "$@"
