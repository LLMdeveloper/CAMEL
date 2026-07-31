# -*- coding: utf-8 -*-
"""Model building with quantization, LoRA, and classification heads."""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def build_tokenizer(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def build_model(model_path: str, lora_r=16, lora_alpha=32, lora_dropout=0.1, target_modules=None):
    if target_modules is None:
        target_modules = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        use_cache=False,
    )
    model = prepare_model_for_kbit_training(model)

    hidden_size = model.config.hidden_size

    classifier = nn.Linear(hidden_size, 2, bias=True).to(device)
    nn.init.xavier_uniform_(classifier.weight)
    nn.init.zeros_(classifier.bias)

    strategy_classifier = nn.Linear(hidden_size, 4, bias=True).to(device)
    nn.init.xavier_uniform_(strategy_classifier.weight)
    nn.init.zeros_(strategy_classifier.bias)

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, classifier, strategy_classifier


def get_logits(model, classifier, strategy_classifier, input_ids, attention_mask):
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
    hidden = outputs.hidden_states[-1]
    seq_lengths = attention_mask.sum(dim=1) - 1
    last_hidden = hidden[torch.arange(hidden.size(0)), seq_lengths]
    return classifier(last_hidden), strategy_classifier(last_hidden)