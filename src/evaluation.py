"""Evaluation metrics for MTS imputation."""

from __future__ import annotations

import numpy as np


def mean_absolute_error(
    predictions: np.ndarray,
    targets: np.ndarray,
    indicating_mask: np.ndarray,
) -> float:
    """Mean Absolute Error over masked (imputed) positions.

    Parameters
    ----------
    predictions:
        Imputed array of shape ``(n_samples, n_steps, n_features)``.
    targets:
        Ground-truth array of the same shape.
    indicating_mask:
        Boolean mask of the same shape; ``True`` marks positions that were
        artificially removed and should be evaluated.

    Returns
    -------
    float
        MAE value.
    """
    return float(np.mean(np.abs(predictions[indicating_mask] - targets[indicating_mask])))


def root_mean_squared_error(
    predictions: np.ndarray,
    targets: np.ndarray,
    indicating_mask: np.ndarray,
) -> float:
    """Root Mean Squared Error over masked positions.

    Parameters
    ----------
    predictions:
        Imputed array of shape ``(n_samples, n_steps, n_features)``.
    targets:
        Ground-truth array of the same shape.
    indicating_mask:
        Boolean mask; ``True`` marks artificially missing positions.

    Returns
    -------
    float
        RMSE value.
    """
    return float(
        np.sqrt(np.mean((predictions[indicating_mask] - targets[indicating_mask]) ** 2))
    )


def mean_relative_error(
    predictions: np.ndarray,
    targets: np.ndarray,
    indicating_mask: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """Mean Relative Error over masked positions.

    Parameters
    ----------
    predictions:
        Imputed array of shape ``(n_samples, n_steps, n_features)``.
    targets:
        Ground-truth array of the same shape.
    indicating_mask:
        Boolean mask; ``True`` marks artificially missing positions.
    eps:
        Small constant to avoid division by zero.

    Returns
    -------
    float
        MRE value.
    """
    t = targets[indicating_mask]
    p = predictions[indicating_mask]
    return float(np.mean(np.abs(p - t) / (np.abs(t) + eps)))


def evaluate(
    predictions: np.ndarray,
    targets: np.ndarray,
    indicating_mask: np.ndarray,
) -> dict:
    """Compute MAE, RMSE and MRE in a single call.

    Parameters
    ----------
    predictions:
        Imputed array of shape ``(n_samples, n_steps, n_features)``.
    targets:
        Ground-truth array of the same shape.
    indicating_mask:
        Boolean mask; ``True`` marks artificially missing positions.

    Returns
    -------
    dict
        Dictionary with keys ``"MAE"``, ``"RMSE"``, and ``"MRE"``.
    """
    return {
        "MAE": mean_absolute_error(predictions, targets, indicating_mask),
        "RMSE": root_mean_squared_error(predictions, targets, indicating_mask),
        "MRE": mean_relative_error(predictions, targets, indicating_mask),
    }
