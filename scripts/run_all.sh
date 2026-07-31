#!/bin/bash
# Run all CAMEL fine-tuning experiments
# Usage: bash scripts/run_all.sh

echo "======================================"
echo "Running all CAMEL experiments"
echo "======================================"

# Define all experiment names (matching EXPERIMENT_CONFIGS keys)
EXPERIMENTS=(
    "baseline"
    "all"
    "substitution"
    "deletion"
    "negation"
    "all_aux"
    "substitution_aux"
    "deletion_aux"
    "negation_aux"
)

# Optional: override config file
CONFIG_PATH="config.yaml"
DATA_PATH="./data/emerald_data_final.csv"
OUTPUT_DIR="./outputs"

echo "Config: $CONFIG_PATH"
echo "Data: $DATA_PATH"
echo "Output: $OUTPUT_DIR"
echo "======================================"

for exp in "${EXPERIMENTS[@]}"; do
    echo ""
    echo ">>> Running: $exp"
    python train.py \
        --config "$CONFIG_PATH" \
        --experiment "$exp" \
        --data_path "$DATA_PATH" \
        --output_dir "$OUTPUT_DIR"

    if [ $? -ne 0 ]; then
        echo "Error: Experiment $exp failed!"
        exit 1
    fi
    echo ">>> Completed: $exp"
done

echo ""
echo "======================================"
echo "All experiments completed successfully!"
echo "Results saved to: $OUTPUT_DIR"
echo "======================================"