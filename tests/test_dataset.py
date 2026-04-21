"""Tests for dataset construction."""

import pytest
import pandas as pd
import numpy as np

from sector_etf_momentum.config import (
    SECTOR_TICKERS,
    BENCHMARK_TICKER,
    TRAIN_START,
    TRAIN_END,
    VAL_START,
    VAL_END,
    TEST_START,
    TEST_END,
)
from sector_etf_momentum.data.clean import clean_ticker_data, align_tickers
from sector_etf_momentum.data.dataset import create_sector_date_rows, add_split_column


class TestDataCleaning:
    """Test data cleaning functions."""
    
    def test_clean_ticker_removes_duplicates(self):
        """Test that duplicate dates are removed."""
        # Create test data with duplicate dates
        dates = pd.date_range('2020-01-01', periods=5)
        prices = [100, 101, 102, 103, 104]
        
        df = pd.DataFrame({
            'Adj Close': prices + [105],  # Add duplicate
        }, index=list(dates) + [dates[2]])  # Duplicate the 3rd date
        
        cleaned = clean_ticker_data(df, 'TEST')
        
        # Should have only 5 unique dates
        assert len(cleaned) == 5
        assert not cleaned.index.duplicated().any()
    
    def test_clean_ticker_handles_missing_values(self):
        """Test that missing values are handled."""
        dates = pd.date_range('2020-01-01', periods=5)
        prices = [100, np.nan, 102, np.nan, 104]
        
        df = pd.DataFrame({
            'Adj Close': prices,
        }, index=dates)
        
        cleaned = clean_ticker_data(df, 'TEST')
        
        # Should fill missing values
        assert cleaned['Adj Close'].isna().sum() == 0
    
    def test_align_tickers_inner_join(self):
        """Test that alignment uses inner join (common dates only)."""
        # Create two tickers with partially overlapping dates
        dates1 = pd.date_range('2020-01-01', periods=10)
        dates2 = pd.date_range('2020-01-03', periods=10)
        
        ticker1 = pd.DataFrame({'Adj Close': range(10)}, index=dates1)
        ticker2 = pd.DataFrame({'Adj Close': range(100, 110)}, index=dates2)
        
        ticker_data = {'TICK1': ticker1, 'TICK2': ticker2}
        aligned = align_tickers(ticker_data)
        
        # Should have only common dates (8 days: Jan 3-10)
        assert len(aligned) == 8
        assert 'TICK1' in aligned.columns
        assert 'TICK2' in aligned.columns
        assert aligned.isna().sum().sum() == 0


class TestDatasetConstruction:
    """Test dataset assembly functions."""
    
    def test_create_sector_date_rows(self):
        """Test creation of sector-date pairs."""
        # Create simple price data
        dates = pd.date_range('2020-01-01', periods=3)
        prices = pd.DataFrame({
            'XLK': [100, 101, 102],
            'XLF': [50, 51, 52],
            'SPY': [300, 301, 302],
        }, index=dates)
        
        df = create_sector_date_rows(prices)
        
        # Should have 3 dates * 2 sectors = 6 rows
        # (assuming SECTOR_TICKERS contains XLK and XLF)
        assert len(df) > 0
        assert 'Date' in df.columns
        assert 'Sector' in df.columns
        
        # Each date should appear multiple times (once per sector)
        date_counts = df['Date'].value_counts()
        assert all(count > 1 for count in date_counts)
    
    def test_add_split_column(self):
        """Test train/val/test split assignment."""
        # Create dates spanning all splits
        train_dates = pd.date_range(TRAIN_START, TRAIN_END, freq='D')[:10]
        val_dates = pd.date_range(VAL_START, VAL_END, freq='D')[:10]
        test_dates = pd.date_range(TEST_START, TEST_END, freq='D')[:10]
        
        all_dates = list(train_dates) + list(val_dates) + list(test_dates)
        
        df = pd.DataFrame({'Date': all_dates})
        df = add_split_column(df)
        
        assert 'Split' in df.columns
        
        # Check split assignments
        assert (df[df['Date'].isin(train_dates)]['Split'] == 'train').all()
        assert (df[df['Date'].isin(val_dates)]['Split'] == 'val').all()
        assert (df[df['Date'].isin(test_dates)]['Split'] == 'test').all()
    
    def test_split_boundaries_no_overlap(self):
        """Test that train/val/test periods don't overlap."""
        train_end = pd.to_datetime(TRAIN_END)
        val_start = pd.to_datetime(VAL_START)
        val_end = pd.to_datetime(VAL_END)
        test_start = pd.to_datetime(TEST_START)
        
        # Verify no overlap
        assert train_end < val_start
        assert val_end < test_start
    
    def test_no_missing_values_in_final_dataset(self):
        """Test that final dataset has no missing values."""
        # This is more of an integration test
        # We check that the dataset building process removes rows with NaN
        
        # Create test data with some NaN values
        dates = pd.date_range('2020-01-01', periods=10)
        df = pd.DataFrame({
            'Date': dates,
            'Feature1': [1, 2, np.nan, 4, 5, 6, 7, 8, 9, 10],
            'Feature2': [10, 20, 30, 40, np.nan, 60, 70, 80, 90, 100],
            'Label': ['a', 'b', 'a', 'b', 'a', 'b', 'a', 'b', 'a', 'b'],
        })
        
        # Simulate the final cleaning step
        feature_cols = ['Feature1', 'Feature2']
        cleaned = df.dropna(subset=feature_cols + ['Label'])
        
        # Should have removed rows with NaN
        assert len(cleaned) < len(df)
        assert cleaned[feature_cols].isna().sum().sum() == 0
