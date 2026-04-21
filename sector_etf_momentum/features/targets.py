"""Target construction module for computing forward returns and labels.

This module computes forward-looking targets and assigns tertile-based
labels using thresholds fit on training data only.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple

from sector_etf_momentum.config import (
    FORWARD_HORIZON,
    BENCHMARK_TICKER,
    CLASS_LABELS,
    NUM_CLASSES,
)
from sector_etf_momentum.utils.logging_utils import get_logger

logger = get_logger(__name__)


def compute_forward_return(
    prices: pd.Series,
    date: pd.Timestamp,
    horizon: int = FORWARD_HORIZON,
) -> float:
    """Compute forward return from a given date.
    
    Args:
        prices: Price series with DatetimeIndex
        date: Starting date
        horizon: Number of days forward
        
    Returns:
        Forward return (percent change), or NaN if not available
    """
    # Find the position of the current date
    if date not in prices.index:
        return np.nan
    
    current_idx = prices.index.get_loc(date)
    
    # Calculate the target index (horizon days forward)
    target_idx = current_idx + horizon
    
    # Check if target index is valid
    if target_idx >= len(prices):
        return np.nan
    
    current_price = prices.iloc[current_idx]
    future_price = prices.iloc[target_idx]
    
    # Compute percent change
    return (future_price - current_price) / current_price


def compute_excess_return(
    sector_return: float,
    benchmark_return: float,
) -> float:
    """Compute excess return (sector vs benchmark).
    
    Args:
        sector_return: Sector forward return
        benchmark_return: Benchmark forward return
        
    Returns:
        Excess return (sector - benchmark)
    """
    if pd.isna(sector_return) or pd.isna(benchmark_return):
        return np.nan
    return sector_return - benchmark_return


def compute_targets(
    df: pd.DataFrame,
    prices: pd.DataFrame,
    horizon: int = FORWARD_HORIZON,
) -> pd.DataFrame:
    """Compute forward returns and excess returns for all rows.
    
    Args:
        df: DataFrame with Date and Sector columns
        prices: Wide price DataFrame with Date index
        horizon: Forward prediction horizon (trading days)
        
    Returns:
        DataFrame with added target columns
    """
    logger.info(f"Computing {horizon}-day forward targets")
    
    df = df.copy()
    
    # Compute sector forward returns
    forward_returns = []
    for _, row in df.iterrows():
        date = row['Date']
        sector = row['Sector']
        fwd_return = compute_forward_return(prices[sector], date, horizon)
        forward_returns.append(fwd_return)
    
    df['SectorForwardReturn'] = forward_returns
    
    # Compute benchmark forward returns
    benchmark_forward = []
    for _, row in df.iterrows():
        date = row['Date']
        fwd_return = compute_forward_return(prices[BENCHMARK_TICKER], date, horizon)
        benchmark_forward.append(fwd_return)
    
    df['BenchmarkForwardReturn'] = benchmark_forward
    
    # Compute excess returns
    df['ForwardReturn'] = df.apply(
        lambda row: compute_excess_return(
            row['SectorForwardReturn'],
            row['BenchmarkForwardReturn']
        ),
        axis=1
    )
    
    # Log target summary
    n_valid = df['ForwardReturn'].notna().sum()
    n_total = len(df)
    logger.info(f"Computed forward targets: {n_valid}/{n_total} valid")
    
    if n_valid < n_total:
        logger.warning(f"{n_total - n_valid} rows missing forward targets (near end of data)")
    
    return df


def fit_tertile_thresholds(train_df: pd.DataFrame) -> Dict[str, float]:
    """Fit tertile thresholds on training data.
    
    Uses the 33rd and 67th percentiles of excess returns to define
    three classes: underperform, neutral, outperform.
    
    Args:
        train_df: Training data with ForwardReturn column
        
    Returns:
        Dictionary with 'lower' and 'upper' threshold values
    """
    logger.info("Fitting tertile thresholds on training data")
    
    # Get valid forward returns
    valid_returns = train_df['ForwardReturn'].dropna()
    
    if len(valid_returns) == 0:
        raise ValueError("No valid forward returns in training data")
    
    # Compute tertile boundaries
    lower_threshold = valid_returns.quantile(1/3)
    upper_threshold = valid_returns.quantile(2/3)
    
    thresholds = {
        'lower': lower_threshold,
        'upper': upper_threshold,
    }
    
    logger.info(f"Tertile thresholds:")
    logger.info(f"  Lower (33rd percentile): {lower_threshold:.6f}")
    logger.info(f"  Upper (67th percentile): {upper_threshold:.6f}")
    
    # Validate
    assert lower_threshold < upper_threshold, "Invalid threshold ordering"
    
    return thresholds


def assign_labels(
    df: pd.DataFrame,
    thresholds: Dict[str, float],
) -> pd.DataFrame:
    """Assign class labels based on tertile thresholds.
    
    Args:
        df: DataFrame with ForwardReturn column
        thresholds: Dictionary with 'lower' and 'upper' thresholds
        
    Returns:
        DataFrame with added Label column
    """
    logger.info("Assigning class labels")
    
    df = df.copy()
    
    lower = thresholds['lower']
    upper = thresholds['upper']
    
    # Assign labels
    conditions = [
        df['ForwardReturn'] < lower,
        (df['ForwardReturn'] >= lower) & (df['ForwardReturn'] < upper),
        df['ForwardReturn'] >= upper,
    ]
    
    df['Label'] = np.select(
        conditions,
        CLASS_LABELS,
        default=np.nan
    )
    
    # Log label distribution
    label_counts = df['Label'].value_counts()
    logger.info(f"Label distribution:")
    for label in CLASS_LABELS:
        count = label_counts.get(label, 0)
        pct = 100 * count / len(df) if len(df) > 0 else 0
        logger.info(f"  {label}: {count} ({pct:.1f}%)")
    
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Get list of feature column names (excluding metadata and targets).
    
    Args:
        df: DataFrame with all columns
        
    Returns:
        List of feature column names
    """
    exclude_cols = [
        'Date', 'Sector', 'Split',
        'SectorForwardReturn', 'BenchmarkForwardReturn', 'ForwardReturn',
        'Label'
    ]
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    return feature_cols
