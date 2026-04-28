"""Main entry point for the SAITS MTS data imputation pipeline."""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import yaml

from src.data_loader import (
    introduce_missingness,
    load_dataset,
    normalize,
    prepare_pypots_data,
    prepare_pypots_val_data,
    split_dataset,
)
from src.evaluation import evaluate
from src.imputer import SAITSImputer


def load_config(config_path: str) -> dict:
    """Load a YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run(config_path: str = "config.yaml") -> dict:
    """Execute the full imputation pipeline.

    Parameters
    ----------
    config_path:
        Path to the YAML configuration file.

    Returns
    -------
    dict
        Evaluation metrics (MAE, RMSE, MRE) on the test set.
    """
    cfg = load_config(config_path)

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    print(f"[1/5] Loading dataset from '{data_cfg['input_path']}' …")
    data = load_dataset(data_cfg["input_path"])
    print(f"      Dataset shape: {data.shape}")

    # ------------------------------------------------------------------
    # 2. Split into train / val / test
    # ------------------------------------------------------------------
    print("[2/5] Splitting dataset …")
    train, val, test = split_dataset(
        data,
        random_seed=data_cfg.get("random_seed", 42),
    )
    print(f"      Train: {train.shape}  Val: {val.shape}  Test: {test.shape}")

    # ------------------------------------------------------------------
    # 3. Introduce missingness
    # ------------------------------------------------------------------
    print("[3/5] Introducing artificial missingness …")
    missing_rate = data_cfg.get("missing_rate", 0.1)
    random_seed = data_cfg.get("random_seed", 42)

    train_missing, _ = introduce_missingness(train, missing_rate, random_seed)
    val_missing, _ = introduce_missingness(val, missing_rate, random_seed)
    test_missing, test_indicating_mask = introduce_missingness(
        test, missing_rate, random_seed
    )

    # ------------------------------------------------------------------
    # 4. Normalize
    # ------------------------------------------------------------------
    print("[4/5] Normalizing data …")
    # Normalize all splits (with and without missingness) using a scaler
    # fitted on the training split.  Passing the ground-truth arrays as extra
    # arguments ensures they share the same scale for evaluation.
    train_norm, val_norm, test_norm, val_gt_norm, test_gt_norm = normalize(
        train_missing,
        val_missing,
        test_missing,
        val,     # ground-truth validation (complete)
        test,    # ground-truth test (complete)
    )

    # ------------------------------------------------------------------
    # 5. Train and impute
    # ------------------------------------------------------------------
    print("[5/5] Training SAITS model …")
    imputer = SAITSImputer(
        n_steps=model_cfg["n_steps"],
        n_features=model_cfg["n_features"],
        n_layers=model_cfg.get("n_layers", 2),
        d_model=model_cfg.get("d_model", 256),
        n_heads=model_cfg.get("n_heads", 4),
        d_k=model_cfg.get("d_k", 64),
        d_v=model_cfg.get("d_v", 64),
        d_ffn=model_cfg.get("d_ffn", 128),
        dropout=model_cfg.get("dropout", 0.1),
        attn_dropout=model_cfg.get("attn_dropout", 0.0),
        batch_size=train_cfg.get("batch_size", 32),
        epochs=train_cfg.get("epochs", 100),
        learning_rate=train_cfg.get("learning_rate", 1e-3),
        device=train_cfg.get("device", "cpu"),
        saving_path=train_cfg.get("saving_path", "results/saits_model"),
        model_path=train_cfg.get("model_path", ""),
    )

    imputer.fit(
        train_set=prepare_pypots_data(train_norm),
        val_set=prepare_pypots_val_data(val_norm, val_gt_norm),
    )

    print("      Running imputation on test set …")
    imputed = imputer.impute(prepare_pypots_data(test_norm))

    # ------------------------------------------------------------------
    # Evaluate
    # ------------------------------------------------------------------
    metrics = evaluate(imputed, test_gt_norm, test_indicating_mask)
    print("\n=== Evaluation Results ===")
    for name, value in metrics.items():
        print(f"  {name}: {value:.6f}")

    return metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="SAITS MTS Data Imputation Pipeline"
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to the YAML configuration file (default: config.yaml)",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    run(args.config)
