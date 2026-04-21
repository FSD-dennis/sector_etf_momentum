"""Feature engineering module for computing rolling momentum and volatility features.

This module computes leakage-safe rolling features using only information
available at prediction time.
"""

import pandas as pd
import numpy as np
from typing import Optional

from sector_etf_momentum.config import (
    SHORT_WINDOW,
    LONG_WINDOW,
    BENCHMARK_TICKER,
)
from sector_etf_momentum.utils.logging_utils import get_logger

logger = get_logger(__name__)


def compute_returns(prices: pd.Series, window: int) -> pd.Series:
    """Compute rolling returns.
    
    Args:
        prices: Price series
        window: Rolling window size
        
    Returns:
        Rolling return series (percent change over window)
    """
    # Use pct_change with window-1 periods to get return over the window
    # Example: for 20-day return, compare today's price to price 20 days ago
    return prices.pct_change(periods=window)


def compute_volatility(prices: pd.Series, window: int) -> pd.Series:
    """Compute rolling volatility (standard deviation of returns).
    
    Args:
        prices: Price series
        window: Rolling window size
        
    Returns:
        Rolling volatility series
    """
    # First compute daily returns
    daily_returns = prices.pct_change()
    
    # Then compute rolling standard deviation
    return daily_returns.rolling(window=window).std()


def compute_sector_features(
    df: pd.DataFrame,
    prices: pd.DataFrame,
    sector: str,
    short_window: int = SHORT_WINDOW,
    long_window: int = LONG_WINDOW,
) -> pd.DataFrame:
    """Compute features for a specific sector.
    
    Args:
        df: DataFrame with Date and Sector columns
        prices: Wide price DataFrame with Date index
        sector: Sector ticker symbol
        short_window: Window for momentum (returns)
        long_window: Window for volatility
        
    Returns:
        DataFrame with added feature columns
    """
    sector_mask = df['Sector'] == sector
    dates = df.loc[sector_mask, 'Date'].values
    
    # Get sector prices
    sector_prices = prices[sector]
    
    # Compute sector features
    sector_return = compute_returns(sector_prices, short_window)
    sector_vol = compute_volatility(sector_prices, long_window)
    
    # Map to dates
    df.loc[sector_mask, f'Sector_{short_window}d_Return'] = [
        sector_return.get(date, np.nan) for date in dates
    ]
    df.loc[sector_mask, f'Sector_{long_window}d_Volatility'] = [
        sector_vol.get(date, np.nan) for date in dates
    ]
    
    return df


def compute_benchmark_features(
    df: pd.DataFrame,
    prices: pd.DataFrame,
    benchmark: str = BENCHMARK_TICKER,
    short_window: int = SHORT_WINDOW,
    long_window: int = LONG_WINDOW,
) -> pd.DataFrame:
    """Compute benchmark (SPY) features.
    
    These features are the same for all sectors on a given date.
    
    Args:
        df: DataFrame with Date column
        prices: Wide price DataFrame with Date index
        benchmark: Benchmark ticker symbol
        short_window: Window for momentum (returns)
        long_window: Window for volatility
        
    Returns:
        DataFrame with added benchmark feature columns
    """
    # Get benchmark prices
    benchmark_prices = prices[benchmark]
    
    # Compute benchmark features
    benchmark_return = compute_returns(benchmark_prices, short_window)
    benchmark_vol = compute_volatility(benchmark_prices, long_window)
    
    # Map to dates
    df[f'Benchmark_{short_window}d_Return'] = df['Date'].map(benchmark_return)
    df[f'Benchmark_{long_window}d_Volatility'] = df['Date'].map(benchmark_vol)
    
    return df


def compute_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute relative features (sector vs benchmark).
    
    Args:
        df: DataFrame with sector and benchmark features
        
    Returns:
        DataFrame with added relative feature columns
    """
    # Relative return (spread)
    df['Relative_Return'] = (
        df[f'Sector_{SHORT_WINDOW}d_Return'] - 
        df[f'Benchmark_{SHORT_WINDOW}d_Return']
    )
    
    # Relative volatility
    df['Relative_Volatility'] = (
        df[f'Sector_{LONG_WINDOW}d_Volatility'] - 
        df[f'Benchmark_{LONG_WINDOW}d_Volatility']
    )
    
    return df


def compute_all_features(
    df: pd.DataFrame,
    prices: pd.DataFrame,
    short_window: int = SHORT_WINDOW,
    long_window: int = LONG_WINDOW,
) -> pd.DataFrame:
    """Compute all features for the dataset.
    
    Args:
        df: DataFrame with Date and Sector columns
        prices: Wide price DataFrame with Date index
        short_window: Window for momentum (returns)
        long_window: Window for volatility
        
    Returns:
        DataFrame with all feature columns added
    """
    logger.info(f"Computing features (short={short_window}d, long={long_window}d)")
    
    df = df.copy()
    
    # Compute benchmark features (same for all sectors on each date)
    df = compute_benchmark_features(df, prices, short_window=short_window, long_window=long_window)
    
    # Compute sector-specific features
    sectors = df['Sector'].unique()
    for sector in sectors:
        df = compute_sector_features(df, prices, sector, short_window=short_window, long_window=long_window)
    
    # Compute relative features
    df = compute_relative_features(df)
    
    # Log feature summary
    feature_cols = [col for col in df.columns if col not in ['Date', 'Sector']]
    logger.info(f"Computed {len(feature_cols)} features: {feature_cols}")
    
    # Log missing value counts
    missing_counts = df[feature_cols].isna().sum()
    if missing_counts.sum() > 0:
        logger.info(f"Missing values per feature:\n{missing_counts[missing_counts > 0]}")
    
    return df
