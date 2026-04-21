#!/usr/bin/env python3
"""Evaluate the trained model and generate visualizations.

This script loads the trained model, generates predictions for all splits,
computes metrics, and creates visualization plots.
"""

import sys
from pathlib import Path

# Add src to path to allow imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from sector_etf_momentum.data.dataset import load_modeling_dataset
from sector_etf_momentum.modeling.train import load_trained_model
from sector_etf_momentum.modeling.pipeline import get_feature_importance
from sector_etf_momentum.evaluation.reporting import evaluate_and_save
from sector_etf_momentum.visualization.plots import create_all_plots
from sector_etf_momentum.features.targets import get_feature_columns
from sector_etf_momentum.utils.logging_utils import setup_logger

logger = setup_logger(__name__)


def main():
    """Evaluate the model."""
    logger.info("=" * 80)
    logger.info("MODEL EVALUATION")
    logger.info("=" * 80)
    
    try:
        # Load data and model
        logger.info("\nLoading dataset and trained model...")
        df = load_modeling_dataset()
        pipeline = load_trained_model()
        
        # Evaluate all splits
        logger.info("\nGenerating predictions and computing metrics...")
        results = evaluate_and_save(df, pipeline, splits=['train', 'val', 'test'])
        
        # Get feature importance
        feature_cols = get_feature_columns(df)
        if 'Sector' not in feature_cols:
            feature_cols = ['Sector'] + feature_cols
        feature_importance = get_feature_importance(pipeline, feature_cols)
        
        # Create visualizations for test set
        logger.info("\nCreating visualization plots...")
        if 'test' in results:
            create_all_plots(
                df=df,
                predictions=results['test']['predictions'],
                feature_importance=feature_importance,
                split='test'
            )
        
        logger.info("\n" + "=" * 80)
        logger.info("EVALUATION COMPLETE")
        logger.info("=" * 80)
        logger.info("\nResults saved to:")
        logger.info("  - outputs/metrics/ (predictions and metrics)")
        logger.info("  - outputs/plots/ (visualizations)")
        
        return 0
        
    except Exception as e:
        logger.error(f"Error during evaluation: {str(e)}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
