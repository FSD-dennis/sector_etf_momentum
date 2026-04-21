#!/usr/bin/env python3
"""Build the modeling dataset with features and targets.

This script loads aligned prices, engineers features, computes targets,
and creates the final modeling dataset with train/val/test splits.
"""

import sys
from pathlib import Path

# Add src to path to allow imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from sector_etf_momentum.data.dataset import build_modeling_dataset
from sector_etf_momentum.utils.logging_utils import setup_logger

logger = setup_logger(__name__)


def main():
    """Build modeling dataset."""
    logger.info("=" * 80)
    logger.info("BUILDING MODELING DATASET")
    logger.info("=" * 80)
    
    try:
        # Build dataset
        logger.info("\nCreating modeling dataset with features and targets...")
        dataset = build_modeling_dataset()
        
        logger.info("\n" + "=" * 80)
        logger.info("DATASET BUILD COMPLETE")
        logger.info("=" * 80)
        logger.info(f"\nDataset saved with {len(dataset)} rows")
        logger.info("\nNext step: Run 'python scripts/train_model.py' to train the classifier")
        
        return 0
        
    except Exception as e:
        logger.error(f"Error during dataset build: {str(e)}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
