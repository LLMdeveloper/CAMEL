# -*- coding: utf-8 -*-
"""Core training loop."""

import os
import json
import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from transformers import get_linear_schedule_with_warmup

from utils import set_seed, setup_logger
from dataset import GreenwashingDataset, collate_fn
from model_builder import build_model, build_tokenizer, get_logits


def run_experiment(
    exp_name,
    exp_config,
    train_df,
    test_df,
    output_base,
    model_path,
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.1,
    batch_size=4,
    grad_accum_steps=4,
    epochs=5,
    learning_rate=2e-4,
    max_length=512,
    aux_loss_weight=0.2,
    seed=42,
    warmup_ratio=0.1,
):
    set_seed(seed)

    output_dir = os.path.join(output_base, f"exp_{exp_name}")
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logger(exp_name, output_dir)

    logger.info(f"{'='*50}")
    logger.info(f"Experiment: {exp_name}")
    logger.info(f"{'='*50}")

    tokenizer = build_tokenizer(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = GreenwashingDataset(
        train_df, tokenizer, max_length,
        include_cf=exp_config["use_cf"],
        strategy_filter=exp_config.get("strategy_filter"),
    )
    test_dataset = GreenwashingDataset(
        test_df, tokenizer, max_length, include_cf=False
    )

    def collate_wrapper(batch):
        return collate_fn(batch, tokenizer, max_length)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_wrapper
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_wrapper
    )

    model, classifier, strategy_classifier = build_model(
        model_path, lora_r, lora_alpha, lora_dropout
    )

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(classifier.parameters()) + list(strategy_classifier.parameters()),
        lr=learning_rate,
    )

    total_steps = len(train_loader) * epochs
    warmup_steps = int(warmup_ratio * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    use_aux = exp_config.get("use_aux", False)
    history = {"epoch": [], "train_loss": [], "test_f1": []}

    for epoch in range(1, epochs + 1):
        model.train()
        classifier.train()
        strategy_classifier.train()

        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        optimizer.zero_grad()
        step = 0

        for batch in progress_bar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            strategy_labels = batch["strategy_labels"].to(device)

            main_logits, strategy_logits = get_logits(
                model, classifier, strategy_classifier, input_ids, attention_mask
            )

            loss_main = F.cross_entropy(main_logits, labels)
            loss_aux = F.cross_entropy(strategy_logits, strategy_labels) if use_aux else torch.tensor(0.0, device=device)

            loss = (loss_main + aux_loss_weight * loss_aux) / grad_accum_steps
            loss.backward()

            step += 1
            if step % grad_accum_steps == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            total_loss += loss.item() * grad_accum_steps
            progress_bar.set_postfix({"loss": loss.item() * grad_accum_steps})

        avg_loss = total_loss / len(train_loader)
        logger.info(f"Epoch {epoch} Train Loss: {avg_loss:.4f}")

        # Evaluation
        model.eval()
        classifier.eval()
        preds, trues, probs = [], [], []

        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].cpu().numpy()

                main_logits, _ = get_logits(
                    model, classifier, strategy_classifier, input_ids, attention_mask
                )
                probs_batch = torch.softmax(main_logits, dim=1)[:, 1].cpu().numpy()
                preds_batch = torch.argmax(main_logits, dim=1).cpu().numpy()

                preds.extend(preds_batch)
                trues.extend(labels)
                probs.extend(probs_batch)

        test_f1 = f1_score(trues, preds, average="binary")
        test_acc = accuracy_score(trues, preds)
        test_auc = roc_auc_score(trues, probs) if len(set(trues)) > 1 else 0.0

        logger.info(f"Epoch {epoch} Test - Acc: {test_acc:.4f}, F1: {test_f1:.4f}, AUC: {test_auc:.4f}")

        history["epoch"].append(epoch)
        history["train_loss"].append(avg_loss)
        history["test_f1"].append(test_f1)

        with open(os.path.join(output_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=4)

    # Final evaluation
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

    results = {
        "exp": exp_name,
        "accuracy": accuracy_score(trues, preds),
        "f1": f1_score(trues, preds, average="binary"),
        "precision": precision_score(trues, preds, zero_division=0),
        "recall": recall_score(trues, preds, zero_division=0),
        "auc": roc_auc_score(trues, probs) if len(set(trues)) > 1 else 0.0,
    }

    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=4)

    logger.info(f"Final - F1: {results['f1']:.4f}, AUC: {results['auc']:.4f}")
    logger.info(f"Experiment {exp_name} completed.")

    del model, classifier, strategy_classifier
    torch.cuda.empty_cache()

    return results