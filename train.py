# -*- coding: utf-8 -*-
#!/usr/bin/env python
"""Main training script for CAMEL experiments."""

import argparse
import sys

from config import load_config, EXPERIMENT_CONFIGS
from dataset import load_and_split_data
from trainer import run_experiment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--experiment", type=str, default="negation_aux",
                        choices=list(EXPERIMENT_CONFIGS.keys()) + ["all"])
    parser.add_argument("--data_path", type=str, default="./data/emerald_data_final.csv")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    args = parser.parse_args()

    config = load_config(args.config)

    print(f"Loading data from {args.data_path}...")
    train_df, test_df = load_and_split_data(
        args.data_path,
        test_size=config["data"]["test_size"],
        seed=config["training"]["seed"],
    )
    print(f"Train: {len(train_df)}, Test: {len(test_df)}")

    if args.experiment == "all":
        experiments = list(EXPERIMENT_CONFIGS.items())
    else:
        experiments = [(args.experiment, EXPERIMENT_CONFIGS[args.experiment])]

    all_results = {}
    for exp_name, exp_config in experiments:
        print(f"\n{'='*60}\nRunning: {exp_name}\n{'='*60}")
        result = run_experiment(
            exp_name=exp_name,
            exp_config=exp_config,
            train_df=train_df,
            test_df=test_df,
            output_base=args.output_dir,
            model_path=config["model"]["name"],
            lora_r=config["lora"]["r"],
            lora_alpha=config["lora"]["alpha"],
            lora_dropout=config["lora"]["dropout"],
            batch_size=config["training"]["batch_size"],
            grad_accum_steps=config["training"]["gradient_accumulation_steps"],
            epochs=config["training"]["epochs"],
            learning_rate=config["training"]["learning_rate"],
            max_length=config["training"]["max_length"],
            aux_loss_weight=config["training"]["aux_loss_weight"],
            seed=config["training"]["seed"],
            warmup_ratio=config["training"]["warmup_ratio"],
        )
        all_results[exp_name] = result

    print("\n" + "=" * 60)
    print("Summary:")
    for name, res in all_results.items():
        print(f"{name:20s} F1: {res['f1']:.4f}  AUC: {res['auc']:.4f}")


if __name__ == "__main__":
    main()