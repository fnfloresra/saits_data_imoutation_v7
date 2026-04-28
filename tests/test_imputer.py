"""Unit tests for the MTS imputation pipeline.

These tests exercise the data loader, evaluation metrics and the imputer
wrapper without requiring real training data or GPU resources.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data_loader import (
    introduce_missingness,
    normalize,
    prepare_pypots_data,
    prepare_pypots_val_data,
    split_dataset,
)
from src.evaluation import evaluate, mean_absolute_error, mean_relative_error, root_mean_squared_error


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_data() -> np.ndarray:
    """Small synthetic MTS dataset: 100 samples × 24 steps × 6 features."""
    rng = np.random.default_rng(0)
    return rng.standard_normal((100, 24, 6)).astype(np.float32)


# ---------------------------------------------------------------------------
# data_loader tests
# ---------------------------------------------------------------------------

class TestIntroduceMissingness:
    def test_shape_preserved(self, sample_data):
        result, mask = introduce_missingness(sample_data, missing_rate=0.1)
        assert result.shape == sample_data.shape
        assert mask.shape == sample_data.shape

    def test_nan_placed_where_masked(self, sample_data):
        result, mask = introduce_missingness(sample_data, missing_rate=0.1)
        assert np.all(np.isnan(result[mask]))

    def test_observed_values_unchanged(self, sample_data):
        result, mask = introduce_missingness(sample_data, missing_rate=0.1)
        assert np.allclose(result[~mask], sample_data[~mask])

    def test_missing_rate_approximated(self, sample_data):
        rate = 0.2
        _, mask = introduce_missingness(sample_data, missing_rate=rate, random_seed=7)
        actual_rate = mask.mean()
        assert abs(actual_rate - rate) < 0.05

    def test_invalid_rate_raises(self, sample_data):
        with pytest.raises(ValueError):
            introduce_missingness(sample_data, missing_rate=0.0)
        with pytest.raises(ValueError):
            introduce_missingness(sample_data, missing_rate=1.0)

    def test_reproducibility(self, sample_data):
        _, mask1 = introduce_missingness(sample_data, random_seed=42)
        _, mask2 = introduce_missingness(sample_data, random_seed=42)
        assert np.array_equal(mask1, mask2)


class TestSplitDataset:
    def test_sizes(self, sample_data):
        train, val, test = split_dataset(sample_data, train_ratio=0.7, val_ratio=0.1)
        assert train.shape[0] == 70
        assert val.shape[0] == 10
        assert test.shape[0] == 20

    def test_no_overlap(self, sample_data):
        train, val, test = split_dataset(sample_data)
        assert train.shape[0] + val.shape[0] + test.shape[0] == sample_data.shape[0]

    def test_feature_dims_preserved(self, sample_data):
        train, val, test = split_dataset(sample_data)
        for split in (train, val, test):
            assert split.shape[1:] == sample_data.shape[1:]


class TestNormalize:
    def test_output_count_train_only(self, sample_data):
        result = normalize(sample_data)
        assert len(result) == 1

    def test_output_count_all_splits(self, sample_data):
        train, val, test = split_dataset(sample_data)
        result = normalize(train, val, test)
        assert len(result) == 3

    def test_shape_preserved(self, sample_data):
        (norm,) = normalize(sample_data)
        assert norm.shape == sample_data.shape

    def test_normalization_with_nans(self, sample_data):
        data_missing, _ = introduce_missingness(sample_data, missing_rate=0.1)
        (norm,) = normalize(data_missing)
        assert norm.shape == data_missing.shape

    def test_extra_arrays_same_scale(self, sample_data):
        """Ground-truth arrays passed as extras share the same scaler."""
        train, val, test = split_dataset(sample_data)
        train_m, _ = introduce_missingness(train, missing_rate=0.1)
        val_m, _ = introduce_missingness(val, missing_rate=0.1)
        train_n, val_n, val_gt_n = normalize(train_m, val_m, val)
        assert train_n.shape == train.shape
        assert val_n.shape == val.shape
        assert val_gt_n.shape == val.shape


class TestPreparePypOTSData:
    def test_returns_dict_with_x_key(self, sample_data):
        dataset = prepare_pypots_data(sample_data)
        assert isinstance(dataset, dict)
        assert "X" in dataset

    def test_x_value_is_input(self, sample_data):
        dataset = prepare_pypots_data(sample_data)
        assert np.array_equal(dataset["X"], sample_data)


class TestPreparePypOTSValData:
    def test_returns_dict_with_x_and_x_ori_keys(self, sample_data):
        data_missing, _ = introduce_missingness(sample_data, missing_rate=0.1)
        dataset = prepare_pypots_val_data(data_missing, sample_data)
        assert isinstance(dataset, dict)
        assert "X" in dataset
        assert "X_ori" in dataset

    def test_x_and_x_ori_values(self, sample_data):
        data_missing, _ = introduce_missingness(sample_data, missing_rate=0.1)
        dataset = prepare_pypots_val_data(data_missing, sample_data)
        assert np.array_equal(dataset["X"], data_missing, equal_nan=True)
        assert np.array_equal(dataset["X_ori"], sample_data, equal_nan=True)


# ---------------------------------------------------------------------------
# evaluation tests
# ---------------------------------------------------------------------------

class TestMetrics:
    @pytest.fixture
    def perfect_prediction(self):
        rng = np.random.default_rng(1)
        targets = rng.standard_normal((10, 24, 6)).astype(np.float32)
        mask = rng.random((10, 24, 6)) < 0.2
        return targets.copy(), targets, mask

    @pytest.fixture
    def imperfect_prediction(self):
        rng = np.random.default_rng(2)
        targets = rng.standard_normal((10, 24, 6)).astype(np.float32)
        predictions = targets + rng.standard_normal((10, 24, 6)).astype(np.float32) * 0.5
        mask = rng.random((10, 24, 6)) < 0.2
        return predictions, targets, mask

    def test_mae_perfect(self, perfect_prediction):
        preds, targets, mask = perfect_prediction
        assert mean_absolute_error(preds, targets, mask) == pytest.approx(0.0, abs=1e-6)

    def test_rmse_perfect(self, perfect_prediction):
        preds, targets, mask = perfect_prediction
        assert root_mean_squared_error(preds, targets, mask) == pytest.approx(0.0, abs=1e-6)

    def test_mre_perfect(self, perfect_prediction):
        preds, targets, mask = perfect_prediction
        assert mean_relative_error(preds, targets, mask) == pytest.approx(0.0, abs=1e-6)

    def test_mae_positive(self, imperfect_prediction):
        preds, targets, mask = imperfect_prediction
        assert mean_absolute_error(preds, targets, mask) > 0.0

    def test_rmse_positive(self, imperfect_prediction):
        preds, targets, mask = imperfect_prediction
        assert root_mean_squared_error(preds, targets, mask) > 0.0

    def test_mre_positive(self, imperfect_prediction):
        preds, targets, mask = imperfect_prediction
        assert mean_relative_error(preds, targets, mask) > 0.0

    def test_evaluate_returns_all_keys(self, imperfect_prediction):
        preds, targets, mask = imperfect_prediction
        metrics = evaluate(preds, targets, mask)
        assert set(metrics.keys()) == {"MAE", "RMSE", "MRE"}

    def test_rmse_ge_mae(self, imperfect_prediction):
        """RMSE ≥ MAE always holds."""
        preds, targets, mask = imperfect_prediction
        mae = mean_absolute_error(preds, targets, mask)
        rmse = root_mean_squared_error(preds, targets, mask)
        assert rmse >= mae - 1e-6
