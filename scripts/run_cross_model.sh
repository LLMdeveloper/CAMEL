#!/bin/bash
# Run cross-model generalization experiments
# Usage: bash scripts/run_cross_model.sh

echo "======================================"
echo "Running cross-model experiments"
echo "======================================"

# Define model paths (modify according to your local paths)
MODEL_PATHS=(
    "/root/autodl-tmp/my-models/LLM-Research/Meta-Llama-3-8B-Instruct"
    "/root/autodl-tmp/my-models/LLM-Research/Mistral-7B-v0.3"
    "/root/autodl-tmp/my-models/Qwen/Qwen2.5-7B-Instruct"
    "/root/autodl-tmp/my-models/Gemma/gemma-2-9b-it"
)

# Optional: use short names for display
MODEL_NAMES=(
    "LLaMA-3-8B"
    "Mistral-7B"
    "Qwen2.5-7B"
    "Gemma-2-9B"
)

DATA_PATH="./data/emerald_data_final.csv"
OUTPUT_BASE="./outputs/cross_model"

echo "Data: $DATA_PATH"
echo "Output base: $OUTPUT_BASE"
echo "======================================"

for i in "${!MODEL_PATHS[@]}"; do
    MODEL_PATH="${MODEL_PATHS[$i]}"
    MODEL_NAME="${MODEL_NAMES[$i]}"
    OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_NAME}"

    echo ""
    echo "======================================"
    echo "Running cross-model: $MODEL_NAME"
    echo "Model path: $MODEL_PATH"
    echo "Output: $OUTPUT_DIR"
    echo "======================================"

    python cross_model.py \
        --model_path "$MODEL_PATH" \
        --data_path "$DATA_PATH" \
        --output_dir "$OUTPUT_DIR" \
        --seed 42 \
        --epochs 5

    if [ $? -ne 0 ]; then
        echo "Error: Cross-model experiment for $MODEL_NAME failed!"
        exit 1
    fi
    echo ">>> Completed: $MODEL_NAME"
done

echo ""
echo "======================================"
echo "All cross-model experiments completed!"
echo "Results saved to: $OUTPUT_BASE"
echo "======================================"