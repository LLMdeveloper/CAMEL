# -*- coding: utf-8 -*-
"""Configuration loading and experiment definitions."""

import yaml


def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# Experiment configurations matching the paper
EXPERIMENT_CONFIGS = {
    "baseline": {"use_cf": False, "use_aux": False, "strategy_filter": None},
    "all": {"use_cf": True, "use_aux": False, "strategy_filter": None},
    "substitution": {"use_cf": True, "use_aux": False, "strategy_filter": "substitution"},
    "deletion": {"use_cf": True, "use_aux": False, "strategy_filter": "deletion"},
    "negation": {"use_cf": True, "use_aux": False, "strategy_filter": "negation"},
    "all_aux": {"use_cf": True, "use_aux": True, "strategy_filter": None},
    "substitution_aux": {"use_cf": True, "use_aux": True, "strategy_filter": "substitution"},
    "deletion_aux": {"use_cf": True, "use_aux": True, "strategy_filter": "deletion"},
    "negation_aux": {"use_cf": True, "use_aux": True, "strategy_filter": "negation"},
}