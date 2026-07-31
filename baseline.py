# -*- coding: utf-8 -*-
#!/usr/bin/env python
"""Zero-shot and few-shot baselines."""

import os
import json
import argparse

import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch.nn.functional as F

from utils import set_seed
from dataset import load_and_split_data


def format_zero_shot(claim):
    return f"""You are an expert in ESG analysis.
Given a corporate sustainability claim, determine whether it constitutes "greenwashing".
Answer only "Yes" or "No".

Claim: {claim}
Answer:"""


def format_few_shot(claim, examples):
    example_text = ""
    for idx, (text, label) in enumerate(examples, 1):
        label_str = "Yes" if label == 1 else "No"
        example_text += f"Example {idx}:\nClaim: {text}\nAnswer: {label_str}\n\n"

    return f"""You are an expert in ESG analysis.
Given a corporate sustainability claim, determine whether it constitutes "greenwashing".
Answer only "Yes" or "No".

{example_text}Now, classify the following claim:
Claim: {claim}
Answer:"""


def get_few_shot_examples(data_path, n=8, seed=42):
    df = pd.read_csv(data_path)
    if "new_label" not in df.columns:
        df["new_label"] = (df["gold_label"] == "greenwashing").astype(int)

    orig_df = df[df["is_counterfactual"] == 0]
    uid_label_map = orig_df.groupby("unique_id")["gold_label"].first().map(
        lambda x: 1 if x == "greenwashing" else 0
    ).to_dict()

    import random
    random.seed(seed)
    uids = list(uid_label_map.keys())
    labels = [uid_label_map[uid] for uid in uids]

    from sklearn.model_selection import train_test_split
    train_uids, _, _, _ = train_test_split(uids, labels, test_size=0.3, random_state=seed, stratify=labels)
    train_orig = orig_df[orig_df["unique_id"].isin(train_uids)]

    pos = train_orig[train_orig["new_label"] == 1]
    neg = train_orig[train_orig["new_label"] == 0]
    n_pos = min(n // 2, len(pos))
    n_neg = min(n - n_pos, len(neg))

    if n_pos == 0 or n_neg == 0:
        sampled = train_orig.sample(n=n, random_state=seed)
    else:
        sampled = pd.concat([pos.sample(n=n_pos, random_state=seed), neg.sample(n=n_neg, random_state=seed)], ignore_index=True)

    return list(zip(sampled["counterfactual_text"].tolist(), sampled["new_label"].tolist()))


def predict_with_llama(prompt, model, tokenizer, max_new_tokens=10):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    device = model.device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_logits=True,
        )

    generated_ids = outputs.sequences[0][inputs["input_ids"].shape[1]:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip().lower()

    if "yes" in generated_text and "no" not in generated_text:
        pred_label = 1
    elif "no" in generated_text and "yes" not in generated_text:
        pred_label = 0
    else:
        pred_label = 0

    logits = outputs.logits[0][0]
    probs = F.softmax(logits, dim=-1)
    yes_id = tokenizer.convert_tokens_to_ids("yes")
    no_id = tokenizer.convert_tokens_to_ids("no")

    prob_yes = probs[yes_id].item() if yes_id is not None else 0.5
    prob_no = probs[no_id].item() if no_id is not None else 0.5
    prob_positive = prob_yes / (prob_yes + prob_no) if prob_yes + prob_no > 0 else 0.5

    return pred_label, prob_positive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, default="./data/emerald_data_final.csv")
    parser.add_argument("--output_dir", type=str, default="./outputs/baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_shots", type=int, default=8)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    _, test_df = load_and_split_data(args.data_path, test_size=0.3, seed=args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, device_map="auto", torch_dtype=torch.bfloat16
    )
    model.eval()

    examples = get_few_shot_examples(args.data_path, n=args.n_shots, seed=args.seed)

    zs_preds, zs_probs, fs_preds, fs_probs, trues = [], [], [], [], []

    for _, row in tqdm(test_df.iterrows(), total=len(test_df)):
        claim = row["counterfactual_text"]
        label = int(row["new_label"])
        trues.append(label)

        pred_zs, prob_zs = predict_with_llama(format_zero_shot(claim), model, tokenizer)
        zs_preds.append(pred_zs)
        zs_probs.append(prob_zs)

        pred_fs, prob_fs = predict_with_llama(format_few_shot(claim, examples), model, tokenizer)
        fs_preds.append(pred_fs)
        fs_probs.append(prob_fs)

    def evaluate(preds, probs, labels):
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds, average="binary"),
            "precision": precision_score(labels, preds, zero_division=0),
            "recall": recall_score(labels, preds, zero_division=0),
            "auc": roc_auc_score(labels, probs) if len(set(labels)) > 1 else 0.0,
        }

    results = {"zero_shot": evaluate(zs_preds, zs_probs, trues),
               f"few_shot_{args.n_shots}": evaluate(fs_preds, fs_probs, trues)}

    with open(os.path.join(args.output_dir, "baseline_results.json"), "w") as f:
        json.dump(results, f, indent=4)

    print(f"Zero-shot F1: {results['zero_shot']['f1']:.4f}")
    print(f"Few-shot F1: {results[f'few_shot_{args.n_shots}']['f1']:.4f}")
    print(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()