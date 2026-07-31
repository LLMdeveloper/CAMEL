# -*- coding: utf-8 -*-
"""Data loading, dataset class, and collate function."""

import pandas as pd
import torch
from sklearn.model_selection import train_test_split

STRATEGY_TO_LABEL = {"original": 0, "substitution": 1, "deletion": 2, "negation": 3}


def load_and_split_data(data_path: str, test_size: float = 0.3, seed: int = 42):
    df = pd.read_csv(data_path)
    if "new_label" not in df.columns:
        df["new_label"] = (df["gold_label"] == "greenwashing").astype(int)

    uid_label_map = df.groupby("unique_id")["new_label"].first().to_dict()
    uids = list(uid_label_map.keys())
    labels = [uid_label_map[uid] for uid in uids]

    train_uids, test_uids, _, _ = train_test_split(
        uids, labels, test_size=test_size, random_state=seed, stratify=labels
    )

    def assign_split(uid):
        return "train" if uid in train_uids else "test"

    df["split"] = df["unique_id"].apply(assign_split)
    train_df = df[df["split"] == "train"].drop(columns=["split"])
    test_df = df[df["split"] == "test"].drop(columns=["split"])
    test_orig_df = test_df[test_df["is_counterfactual"] == 0].reset_index(drop=True)

    return train_df, test_orig_df


def format_instruction(claim: str) -> str:
    return (
        "### Instruction:\n"
        "Evaluate the following corporate sustainability claim for factual accuracy and authenticity.\n\n"
        f"### Claim:\n{claim}\n\n"
        "### Response:\n"
    )


class GreenwashingDataset(torch.utils.data.Dataset):
    def __init__(self, df, tokenizer, max_length, include_cf=True, strategy_filter=None):
        self.df = df.reset_index(drop=True)

        if not include_cf:
            self.df = self.df[self.df["is_counterfactual"] == 0].reset_index(drop=True)
        elif strategy_filter is not None:
            self.df = self.df[
                (self.df["is_counterfactual"] == 0) | (self.df["strategy"] == strategy_filter)
            ].reset_index(drop=True)

        self.samples = []
        for _, row in self.df.iterrows():
            self.samples.append({
                "text": format_instruction(row["counterfactual_text"]),
                "label": int(row["new_label"]),
                "unique_id": row["unique_id"],
                "is_cf": row["is_counterfactual"],
                "strategy": row.get("strategy", "original"),
                "strategy_label": STRATEGY_TO_LABEL.get(row.get("strategy", "original"), 0),
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch, tokenizer, max_length):
    texts = [item["text"] for item in batch]
    labels = [item["label"] for item in batch]
    strategy_labels = [item["strategy_label"] for item in batch]

    tokenized = tokenizer(texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    return {
        "input_ids": tokenized["input_ids"],
        "attention_mask": tokenized["attention_mask"],
        "labels": torch.tensor(labels, dtype=torch.long),
        "strategy_labels": torch.tensor(strategy_labels, dtype=torch.long),
    }