#!/usr/bin/env python3
"""Download ETF price data from Yahoo Finance.

This script downloads adjusted close prices for all sector ETFs and SPY,
cleans the data, and saves an aligned price dataset.
"""

import sys
from pathlib import Path

# Add src to path to allow imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from sector_etf_momentum.data.fetch import download_all_tickers
from sector_etf_momentum.data.clean import create_aligned_dataset
from sector_etf_momentum.utils.logging_utils import setup_logger

logger = setup_logger(__name__)


def main():
    """Download and prepare data."""
    logger.info("=" * 80)
    logger.info("DOWNLOADING ETF DATA")
    logger.info("=" * 80)
    
    try:
        # Download all tickers
        logger.info("\nStep 1: Downloading raw price data...")
        ticker_data = download_all_tickers(force=False)
        
        # Create aligned dataset
        logger.info("\nStep 2: Cleaning and aligning data...")
        aligned = create_aligned_dataset(ticker_data)
        
        logger.info("\n" + "=" * 80)
        logger.info("DATA DOWNLOAD COMPLETE")
        logger.info("=" * 80)
        logger.info("\nNext step: Run 'python scripts/build_dataset.py' to create modeling dataset")
        
        return 0
        
    except Exception as e:
        logger.error(f"Error during data download: {str(e)}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
