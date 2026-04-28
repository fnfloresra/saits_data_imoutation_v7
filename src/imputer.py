"""SAITS imputation wrapper around the PyPOTS framework."""

from __future__ import annotations

import os
import numpy as np
from typing import Optional

from pypots.imputation import SAITS
from pypots.optim import Adam


class SAITSImputer:
    """Thin wrapper around :class:`pypots.imputation.SAITS`.

    This class handles model creation, training, and imputation while keeping
    a clean interface for the rest of the pipeline.

    Parameters
    ----------
    n_steps:
        Number of time steps in each sample window.
    n_features:
        Number of features (variables) per time step.
    n_layers:
        Number of transformer encoder layers in SAITS.
    d_model:
        Dimensionality of the model embedding.
    n_heads:
        Number of multi-head attention heads.
    d_k:
        Dimensionality of the attention key vectors.
    d_v:
        Dimensionality of the attention value vectors.
    d_ffn:
        Dimensionality of the position-wise feed-forward layer.
    dropout:
        Dropout probability applied inside the encoder.
    attn_dropout:
        Dropout probability applied to attention weights.
    batch_size:
        Mini-batch size for training and inference.
    epochs:
        Number of training epochs.
    learning_rate:
        Learning rate for the Adam optimiser.
    device:
        Device string, e.g. ``"cpu"`` or ``"cuda"``.
    saving_path:
        Directory where model checkpoints are saved during training.
    model_path:
        Path to a pre-trained model file.  When provided the model is loaded
        from this path instead of being re-trained.
    """

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        n_layers: int = 2,
        d_model: int = 256,
        n_heads: int = 4,
        d_k: int = 64,
        d_v: int = 64,
        d_ffn: int = 128,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        batch_size: int = 32,
        epochs: int = 100,
        learning_rate: float = 1e-3,
        device: str = "cpu",
        saving_path: str = "results/saits_model",
        model_path: str = "",
    ) -> None:
        self.n_steps = n_steps
        self.n_features = n_features
        self.saving_path = saving_path
        self.model_path = model_path

        os.makedirs(saving_path, exist_ok=True)

        self.model = SAITS(
            n_steps=n_steps,
            n_features=n_features,
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            d_k=d_k,
            d_v=d_v,
            d_ffn=d_ffn,
            dropout=dropout,
            attn_dropout=attn_dropout,
            batch_size=batch_size,
            epochs=epochs,
            optimizer=Adam(lr=learning_rate),
            device=device,
            saving_path=saving_path,
        )

        if model_path and os.path.isfile(model_path):
            self.load(model_path)

    def fit(self, train_set: dict, val_set: Optional[dict] = None) -> "SAITSImputer":
        """Train SAITS on *train_set*.

        Parameters
        ----------
        train_set:
            Dictionary with key ``"X"`` containing an array of shape
            ``(n_samples, n_steps, n_features)`` with NaN for missing values.
        val_set:
            Optional validation set in the same format.

        Returns
        -------
        self
        """
        self.model.fit(train_set=train_set, val_set=val_set)
        return self

    def impute(self, test_set: dict) -> np.ndarray:
        """Impute missing values in *test_set*.

        Parameters
        ----------
        test_set:
            Dictionary with key ``"X"`` containing an array of shape
            ``(n_samples, n_steps, n_features)`` with NaN for missing values.

        Returns
        -------
        np.ndarray
            Imputed array of shape ``(n_samples, n_steps, n_features)``.
        """
        result = self.model.predict(test_set)
        return result["imputation"]

    def save(self, path: str) -> None:
        """Save model weights to *path*."""
        self.model.save(path)

    def load(self, path: str) -> None:
        """Load model weights from *path*."""
        self.model.load(path)
