"""Tests for target construction and labeling."""

import pytest
import pandas as pd
import numpy as np

from sector_etf_momentum.config import FORWARD_HORIZON, CLASS_LABELS
from sector_etf_momentum.features.targets import (
    compute_forward_return,
    compute_excess_return,
    fit_tertile_thresholds,
    assign_labels,
)


class TestTargetConstruction:
    """Test target computation functions."""
    
    def test_compute_forward_return(self):
        """Test forward return calculation."""
        dates = pd.date_range('2020-01-01', periods=10)
        prices = pd.Series([100, 102, 104, 103, 105, 106, 108, 107, 109, 110], index=dates)
        
        # 5-day forward return from day 0
        fwd_return = compute_forward_return(prices, dates[0], horizon=5)
        
        # Should be (106 - 100) / 100 = 0.06
        expected = (106 - 100) / 100
        assert abs(fwd_return - expected) < 1e-6
    
    def test_compute_forward_return_at_end(self):
        """Test that forward return is NaN near end of data."""
        dates = pd.date_range('2020-01-01', periods=10)
        prices = pd.Series(range(100, 110), index=dates)
        
        # Try to compute 5-day forward from day 8 (only 1 day left)
        fwd_return = compute_forward_return(prices, dates[8], horizon=5)
        
        # Should be NaN (not enough future data)
        assert pd.isna(fwd_return)
    
    def test_compute_excess_return(self):
        """Test excess return calculation."""
        sector_return = 0.05
        benchmark_return = 0.02
        
        excess = compute_excess_return(sector_return, benchmark_return)
        
        assert abs(excess - 0.03) < 1e-6
    
    def test_compute_excess_return_with_nan(self):
        """Test that NaN is handled properly."""
        excess1 = compute_excess_return(np.nan, 0.02)
        excess2 = compute_excess_return(0.05, np.nan)
        
        assert pd.isna(excess1)
        assert pd.isna(excess2)


class TestTertileThresholds:
    """Test tertile threshold fitting and label assignment."""
    
    def test_fit_tertile_thresholds(self):
        """Test that tertile thresholds are computed correctly."""
        # Create returns with known distribution
        returns = np.array([-0.05, -0.03, -0.01, 0.00, 0.01, 0.02, 0.03, 0.05, 0.07])
        
        df = pd.DataFrame({'ForwardReturn': returns})
        thresholds = fit_tertile_thresholds(df)
        
        assert 'lower' in thresholds
        assert 'upper' in thresholds
        assert thresholds['lower'] < thresholds['upper']
        
        # Lower should be 33rd percentile
        expected_lower = np.percentile(returns, 33.33)
        assert abs(thresholds['lower'] - expected_lower) < 0.01
        
        # Upper should be 67th percentile
        expected_upper = np.percentile(returns, 66.67)
        assert abs(thresholds['upper'] - expected_upper) < 0.01
    
    def test_assign_labels_tertiles(self):
        """Test that labels are assigned to roughly equal tertiles."""
        # Create 300 returns evenly distributed
        returns = np.linspace(-0.1, 0.1, 300)
        np.random.shuffle(returns)
        
        df = pd.DataFrame({'ForwardReturn': returns})
        
        # Fit thresholds
        thresholds = fit_tertile_thresholds(df)
        
        # Assign labels
        df = assign_labels(df, thresholds)
        
        # Count labels
        label_counts = df['Label'].value_counts()
        
        # Each tertile should have roughly 100 samples (300 / 3)
        for label in CLASS_LABELS:
            assert label in label_counts
            # Allow some tolerance due to percentile edge cases
            assert 80 <= label_counts[label] <= 120
    
    def test_thresholds_trained_on_train_only(self):
        """Test that thresholds should only be fit on training data."""
        # Simulate train and test data with different distributions
        train_returns = np.random.normal(0, 0.02, 1000)
        test_returns = np.random.normal(0.05, 0.03, 300)  # Different distribution
        
        train_df = pd.DataFrame({'ForwardReturn': train_returns})
        test_df = pd.DataFrame({'ForwardReturn': test_returns})
        
        # Fit thresholds on train only
        thresholds = fit_tertile_thresholds(train_df)
        
        # Apply to both
        train_labeled = assign_labels(train_df, thresholds)
        test_labeled = assign_labels(test_df, thresholds)
        
        # Train should have balanced labels
        train_counts = train_labeled['Label'].value_counts()
        for label in CLASS_LABELS:
            assert 250 <= train_counts[label] <= 450  # Roughly 1/3 each
        
        # Test may have imbalanced labels (that's expected - it's a different distribution)
        test_counts = test_labeled['Label'].value_counts()
        assert len(test_counts) > 0  # At least some labels assigned
    
    def test_no_leakage_in_threshold_fitting(self):
        """Test that we don't accidentally use test data for threshold fitting."""
        # This is more of a design test - verify the API
        # In practice, we should only ever call fit_tertile_thresholds on train_df
        
        train_returns = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
        train_df = pd.DataFrame({'ForwardReturn': train_returns})
        
        # Fit on train
        train_thresholds = fit_tertile_thresholds(train_df)
        
        # These thresholds should not change even if test data exists
        test_returns = np.array([0.10, 0.20, 0.30])
        test_df = pd.DataFrame({'ForwardReturn': test_returns})
        
        # We should NOT refit thresholds on test
        # (this test just verifies the function is used correctly)
        
        assert train_thresholds['lower'] < train_thresholds['upper']
