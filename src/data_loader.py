"""Data loading and preprocessing utilities for MTS imputation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Union


def load_dataset(path: str) -> np.ndarray:
    """Load a dataset from a .npy or .csv file.

    Parameters
    ----------
    path:
        Path to the file.  Supported formats:
        * ``.npy`` – 3-D array of shape ``(n_samples, n_steps, n_features)``
        * ``.csv`` – 2-D table that will be reshaped to
          ``(1, n_rows, n_columns)``

    Returns
    -------
    np.ndarray
        Array of shape ``(n_samples, n_steps, n_features)``.
    """
    if path.endswith(".npy"):
        data = np.load(path, allow_pickle=False)
    elif path.endswith(".csv"):
        df = pd.read_csv(path)
        data = df.values[np.newaxis, ...]  # (1, n_steps, n_features)
    else:
        raise ValueError(f"Unsupported file format: {path}")

    if data.ndim != 3:
        raise ValueError(
            f"Expected 3-D array (n_samples, n_steps, n_features), got shape {data.shape}"
        )
    return data.astype(np.float32)


def introduce_missingness(
    data: np.ndarray,
    missing_rate: float = 0.1,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly mask a fraction of observed values.

    Parameters
    ----------
    data:
        Complete dataset of shape ``(n_samples, n_steps, n_features)``.
    missing_rate:
        Fraction of values to mask (0.0 – 1.0).
    random_seed:
        Seed for reproducibility.

    Returns
    -------
    data_with_missing : np.ndarray
        Dataset with masked values replaced by ``np.nan``.
    indicating_mask : np.ndarray
        Boolean mask where ``True`` marks the artificially missing positions.
    """
    if not 0.0 < missing_rate < 1.0:
        raise ValueError(f"missing_rate must be in (0, 1), got {missing_rate}")

    rng = np.random.default_rng(random_seed)
    indicating_mask = rng.random(data.shape) < missing_rate

    data_with_missing = data.copy()
    data_with_missing[indicating_mask] = np.nan
    return data_with_missing, indicating_mask


def normalize(
    train: np.ndarray,
    *extra_arrays: np.ndarray,
) -> Tuple[np.ndarray, ...]:
    """Standardize splits using statistics from the training set.

    Parameters
    ----------
    train:
        Training array of shape ``(n_samples, n_steps, n_features)``.
        The scaler is fitted on non-NaN rows of this array.
    *extra_arrays:
        Additional arrays of the same shape (e.g. val, test, ground-truth
        variants) that will be transformed with the fitted scaler.

    Returns
    -------
    Tuple of normalized arrays in the same order as the inputs.
    """
    n_features = train.shape[-1]
    scaler = StandardScaler()

    # Fit on non-NaN training values
    train_flat = train.reshape(-1, n_features)
    # Use only observed values for fitting
    mask = ~np.isnan(train_flat).any(axis=1)
    scaler.fit(train_flat[mask])

    def _transform(arr: np.ndarray) -> np.ndarray:
        flat = arr.reshape(-1, n_features)
        obs_mask = ~np.isnan(flat).any(axis=1)
        result = flat.copy()
        result[obs_mask] = scaler.transform(flat[obs_mask])
        return result.reshape(arr.shape)

    return tuple(_transform(a) for a in (train, *extra_arrays))


def split_dataset(
    data: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Randomly split samples into train / validation / test sets.

    Parameters
    ----------
    data:
        Array of shape ``(n_samples, n_steps, n_features)``.
    train_ratio, val_ratio:
        Fractions for train and validation splits.  The remainder goes to
        the test set.
    random_seed:
        Seed for reproducibility.

    Returns
    -------
    train, val, test : np.ndarray
    """
    rng = np.random.default_rng(random_seed)
    n = data.shape[0]
    indices = rng.permutation(n)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    return data[train_idx], data[val_idx], data[test_idx]


def prepare_pypots_data(
    data_with_missing: np.ndarray,
) -> dict:
    """Convert an array with NaN values to the PyPOTS dataset format.

    Parameters
    ----------
    data_with_missing:
        Array of shape ``(n_samples, n_steps, n_features)`` where missing
        values are encoded as ``np.nan``.

    Returns
    -------
    dict
        Dictionary with key ``"X"`` as expected by PyPOTS models.
    """
    return {"X": data_with_missing}


def prepare_pypots_val_data(
    data_with_missing: np.ndarray,
    data_original: np.ndarray,
) -> dict:
    """Convert arrays to the PyPOTS validation dataset format.

    PyPOTS validation sets require both the incomplete data (``"X"``) and the
    original ground-truth data (``"X_ori"``) so that the validation metric can
    be computed over the artificially masked positions.

    Parameters
    ----------
    data_with_missing:
        Array of shape ``(n_samples, n_steps, n_features)`` with NaN values.
    data_original:
        Complete array of the same shape (ground truth).

    Returns
    -------
    dict
        Dictionary with keys ``"X"`` and ``"X_ori"``.
    """
    return {"X": data_with_missing, "X_ori": data_original}
