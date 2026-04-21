#!/usr/bin/env python3
"""Train the sector momentum prediction model.

This script trains a multi-class classifier to predict sector outperformance
and saves the trained model.
"""

import sys
from pathlib import Path

# Add src to path to allow imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from sector_etf_momentum.modeling.train import train_model
from sector_etf_momentum.utils.logging_utils import setup_logger

logger = setup_logger(__name__)


def main():
    """Train the model."""
    try:
        # Train model
        pipeline, val_metrics = train_model(model_type='random_forest')
        
        logger.info("\nNext step: Run 'python scripts/evaluate_model.py' to evaluate on test set")
        
        return 0
        
    except Exception as e:
        logger.error(f"Error during training: {str(e)}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
