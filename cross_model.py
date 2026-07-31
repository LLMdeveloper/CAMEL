# -*- coding: utf-8 -*-
#!/usr/bin/env python
"""Cross-model generalization experiments."""

import os
import json
import argparse

import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch.nn as nn

from utils import set_seed
from dataset import load_and_split_data, GreenwashingDataset, collate_fn
from model_builder import get_logits


def run_cross_model(model_path, data_path, output_dir, seed=42, epochs=5):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    train_df, test_df = load_and_split_data(data_path, test_size=0.3, seed=seed)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    configs = [
        ("baseline", False, False, None),
        ("all", True, False, None),
        ("substitution", True, False, "substitution"),
        ("deletion", True, False, "deletion"),
        ("negation", True, False, "negation"),
        ("all_aux", True, True, None),
        ("substitution_aux", True, True, "substitution"),
        ("deletion_aux", True, True, "deletion"),
        ("negation_aux", True, True, "negation"),
    ]

    results = {}

    for exp_name, use_cf, use_aux, strategy in configs:
        print(f"\n{exp_name} on {model_path.split('/')[-1]}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        train_dataset = GreenwashingDataset(train_df, tokenizer, 512, include_cf=use_cf, strategy_filter=strategy)
        test_dataset = GreenwashingDataset(test_df, tokenizer, 512, include_cf=False)

        def collate_wrapper(batch):
            return collate_fn(batch, tokenizer, 512)

        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=collate_wrapper)
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=4, shuffle=False, collate_fn=collate_wrapper)

        bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                                        bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=bnb_config,
                                                     device_map="auto", trust_remote_code=True, use_cache=False)
        model = prepare_model_for_kbit_training(model)

        hidden_size = model.config.hidden_size
        classifier = nn.Linear(hidden_size, 2, bias=True).to(device)
        nn.init.xavier_uniform_(classifier.weight)
        nn.init.zeros_(classifier.bias)

        strategy_classifier = nn.Linear(hidden_size, 4, bias=True).to(device)
        nn.init.xavier_uniform_(strategy_classifier.weight)
        nn.init.zeros_(strategy_classifier.bias)

        lora_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.1,
                                 target_modules=["q_proj", "v_proj", "k_proj", "o_proj",
                                                 "gate_proj", "up_proj", "down_proj"],
                                 bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, lora_config)

        optimizer = torch.optim.AdamW(
            list(model.parameters()) + list(classifier.parameters()) + list(strategy_classifier.parameters()),
            lr=2e-4
        )

        for epoch in range(1, epochs + 1):
            model.train()
            classifier.train()
            strategy_classifier.train()
            optimizer.zero_grad()
            step = 0

            for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                strategy_labels = batch["strategy_labels"].to(device)

                main_logits, strategy_logits = get_logits(model, classifier, strategy_classifier,
                                                          input_ids, attention_mask)

                loss_main = F.cross_entropy(main_logits, labels)
                loss_aux = F.cross_entropy(strategy_logits, strategy_labels) if use_aux else torch.tensor(0.0, device=device)
                loss = (loss_main + 0.2 * loss_aux) / 4
                loss.backward()

                step += 1
                if step % 4 == 0:
                    optimizer.step()
                    optimizer.zero_grad()

        model.eval()
        classifier.eval()
        preds, trues, probs = [], [], []

        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].cpu().numpy()

                main_logits, _ = get_logits(model, classifier, strategy_classifier, input_ids, attention_mask)
                probs_batch = torch.softmax(main_logits, dim=1)[:, 1].cpu().numpy()
                preds_batch = torch.argmax(main_logits, dim=1).cpu().numpy()

                preds.extend(preds_batch)
                trues.extend(labels)
                probs.extend(probs_batch)

        results[exp_name] = {
            "accuracy": accuracy_score(trues, preds),
            "f1": f1_score(trues, preds, average="binary"),
            "precision": precision_score(trues, preds, zero_division=0),
            "recall": recall_score(trues, preds, zero_division=0),
            "auc": roc_auc_score(trues, probs) if len(set(trues)) > 1 else 0.0,
        }
        print(f"{exp_name}: F1={results[exp_name]['f1']:.4f}")

        del model, classifier, strategy_classifier
        torch.cuda.empty_cache()

    with open(os.path.join(output_dir, "cross_model_results.json"), "w") as f:
        json.dump(results, f, indent=4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, default="./data/emerald_data_final.csv")
    parser.add_argument("--output_dir", type=str, default="./outputs/cross_model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    run_cross_model(args.model_path, args.data_path, args.output_dir, args.seed, args.epochs)


if __name__ == "__main__":
    main()