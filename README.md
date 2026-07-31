# CAMEL: Counterfactual-Augmented Multi-task Learning for Greenwashing Detection

Official implementation of the CAMEL framework for detecting greenwashing in corporate sustainability claims using counterfactual data augmentation and strategy-aware multi-task learning.

## 📊 Key Results

- **Best F1**: 0.7576 on LLaMA-3-8B (42.1% relative improvement over baseline)
- **Best AUC**: 0.8916 on LLaMA-3-8B
- **Cross-model**: 34.9% average relative improvement across 4 architectures
- **Cross-domain**: Significant gains in challenging domains (F1 < 0.7); diminished in saturated domains (F1 > 0.9)

## 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/yourusername/camel-greenwashing.git
cd camel-greenwashing

# Install dependencies
pip install -r requirements.txt

# Prepare your data (see Data section below)
# Run a single experiment
python train.py --experiment negation_aux

# Run all experiments
python train.py --experiment all
```

## 📁 Project Structure

```
CAMEL/
├── config.yaml              # Hyperparameter configuration
├── train.py                 # Main training entry point
├── baseline.py              # Zero-shot and few-shot baselines
├── cross_model.py           # Cross-model generalization experiments
├── config.py                # Config loader & experiment definitions
├── dataset.py               # Data loading & dataset class
├── model_builder.py         # Model building (quantization, LoRA, heads)
├── trainer.py               # Core training loop
├── utils.py                 # Utility functions (seed, logger)
├── data/                    # Data directory
│   └── emerald_data_final.csv
├── outputs/                 # Experiment outputs
├── scripts/
│   ├── run_all.sh           # Run all fine-tuning experiments
│   └── run_cross_model.sh   # Run cross-model experiments
├── requirements.txt
└── README.md
```

## 📦 Installation

### Requirements

- Python 3.9+
- CUDA-capable GPU with at least 16GB VRAM (for 8B models)
- NVIDIA drivers compatible with CUDA 11.8+

### Dependencies

```bash
pip install -r requirements.txt
```

Contents of `requirements.txt`:
```
torch>=2.0.0
transformers>=4.36.0
peft>=0.7.0
bitsandbytes>=0.41.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
tqdm>=4.65.0
pyyaml>=6.0
```

## 💾 Data

### Format

Place your dataset CSV at `./data/emerald_data_final.csv` with the following columns:

| Column                | Description                                                  |
| --------------------- | ------------------------------------------------------------ |
| `unique_id`           | Unique identifier for each original claim                    |
| `counterfactual_text` | The claim text (original or augmented)                       |
| `gold_label`          | Ground truth: `"greenwashing"` or `"not_greenwashing"`       |
| `is_counterfactual`   | 1 if augmented, 0 if original                                |
| `strategy`            | `"original"`, `"substitution"`, `"deletion"`, or `"negation"` |

### Data Splitting

The dataset is split by `unique_id` to prevent data leakage, ensuring that all variants of the same original claim stay within the same split. Default split ratio is 70% training, 30% testing.

## 🏃 Running Experiments

### 1. Fine-tuning Experiments

Available experiment names (defined in `config.py`):

| Experiment         | Description                             |
| ------------------ | --------------------------------------- |
| `baseline`         | No augmentation, no auxiliary task      |
| `all`              | All three strategies, no auxiliary task |
| `substitution`     | Substitution strategy only              |
| `deletion`         | Deletion strategy only                  |
| `negation`         | Negation strategy only                  |
| `all_aux`          | All strategies with auxiliary task      |
| `substitution_aux` | Substitution with auxiliary task        |
| `deletion_aux`     | Deletion with auxiliary task            |
| `negation_aux`     | Negation with auxiliary task (CAMEL)    |

```bash
# Single experiment
python train.py --experiment negation_aux

# All experiments
python train.py --experiment all

# With custom config
python train.py --experiment negation_aux --config custom_config.yaml

# With custom data path
python train.py --experiment all --data_path ./data/my_dataset.csv
```

### 2. Zero-shot / Few-shot Baselines

```bash
python baseline.py \
    --model_path /path/to/llama-3-8b \
    --data_path ./data/emerald_data_final.csv \
    --output_dir ./outputs/baseline \
    --n_shots 8
```

### 3. Cross-model Generalization

Test the method across different base model architectures:

```bash
python cross_model.py \
    --model_path /path/to/model \
    --data_path ./data/emerald_data_final.csv \
    --output_dir ./outputs/cross_model
```

### 4. Run All Experiments via Shell Scripts

```bash
# Make scripts executable
chmod +x scripts/*.sh

# Run all fine-tuning experiments
bash scripts/run_all.sh

# Run cross-model experiments (edit model paths first)
bash scripts/run_cross_model.sh
```

## ⚙️ Configuration

Edit `config.yaml` to adjust hyperparameters:

```yaml
model:
  name: "meta-llama/Meta-Llama-3-8B-Instruct"
  load_in_4bit: true
  bnb_4bit_quant_type: "nf4"

lora:
  r: 16
  alpha: 32
  dropout: 0.1
  target_modules:
    - "q_proj"
    - "v_proj"
    - "k_proj"
    - "o_proj"
    - "gate_proj"
    - "up_proj"
    - "down_proj"

training:
  batch_size: 4
  gradient_accumulation_steps: 4
  epochs: 5
  learning_rate: 2.0e-4
  max_length: 512
  warmup_ratio: 0.1
  aux_loss_weight: 0.2
  seed: 42

data:
  path: "./data/emerald_data_final.csv"
  test_size: 0.3
```

## 📊 Outputs

Each experiment produces:

```
outputs/
└── exp_{experiment_name}/
    ├── train_log.txt      # Training log
    ├── history.json       # Per-epoch metrics
    └── results.json       # Final test results
```

### results.json Example

```json
{
  "exp": "negation_aux",
  "accuracy": 0.8280,
  "f1": 0.7576,
  "precision": 0.7692,
  "recall": 0.7463,
  "auc": 0.8916
}
```

## 🔬 Reproducing Paper Results

To reproduce all results reported in the paper:

```bash
# 1. Run all fine-tuning experiments (Table 3, Figure 4b)
bash scripts/run_all.sh

# 2. Run few-shot baselines (Figure 4a)
python baseline.py --model_path /path/to/llama-3-8b --data_path ./data/emerald_data_final.csv

# 3. Run λ sensitivity (Table 4, Figure 5)
# Edit aux_loss_weight in config.yaml to 0.01, 0.05, 0.1, 0.2, 0.5
for lambda in 0.01 0.05 0.1 0.2 0.5; do
    sed -i "s/aux_loss_weight: .*/aux_loss_weight: $lambda/" config.yaml
    python train.py --experiment negation_aux
    python train.py --experiment substitution_aux
    python train.py --experiment deletion_aux
    python train.py --experiment all_aux
done

# 4. Run LoRA rank sensitivity (Table 5, Figure 6)
# Edit lora.r in config.yaml to 4, 8, 16, 32
for r in 4 8 16 32; do
    sed -i "s/lora:.*r: .*/lora:\n  r: $r/" config.yaml
    python train.py --experiment negation_aux
done

# 5. Run cross-model experiments (Table 7, Figure 7)
# Edit MODEL_PATHS in scripts/run_cross_model.sh first
bash scripts/run_cross_model.sh

# 6. Run cross-domain experiments (Table 8, Figure 8)
# Use the generalized deception dataset
python train.py --experiment all --data_path ./data/Generalized_Deception/phishing.csv
python train.py --experiment all --data_path ./data/Generalized_Deception/political.csv
python train.py --experiment all --data_path ./data/Generalized_Deception/reviews.csv
```

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@article{camel2026,
  title={CAMEL: Counterfactual-Augmented Multi-task Learning for Greenwashing Detection},
  author={[Authors]},
  journal={[Journal Name]},
  year={2026}
}
```

## 📄 License

[MIT / Apache 2.0 / Specify your license]

## 🙏 Acknowledgments

This work builds upon:
- **EmeraldData** benchmark dataset (Kaoukis et al., 2026)
- **LLaMA-3-8B** (Meta AI)
- **Mistral-7B** (Mistral AI)
- **Qwen2.5-7B** (Alibaba)
- **Gemma-2-9B** (Google)
- **LoRA** (Hu et al., 2022)
- **BitsAndBytes** (Dettmers et al., 2024)

## ⚠️ Troubleshooting

### Out of Memory (OOM)

Reduce memory usage by:
- Lowering `batch_size` in config
- Enabling gradient checkpointing (add `model.gradient_checkpointing_enable()` after loading model)
- Using a smaller model

### Model Not Found

Ensure the model path is correct and you have access to the model. For Hugging Face models:

```python
# Use the Hugging Face hub ID instead of local path
model:
  name: "meta-llama/Meta-Llama-3-8B-Instruct"
```

### BitsAndBytes Issues

If you encounter BitsAndBytes installation issues:

```bash
# Install from source
pip install git+https://github.com/TimDettmers/bitsandbytes.git

# Or use older version
pip install bitsandbytes==0.41.0
```
