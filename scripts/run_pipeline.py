#!/usr/bin/env python3
"""Run the complete modeling pipeline from start to finish.

This script executes all steps:
1. Download ETF data
2. Build modeling dataset
3. Train classifier
4. Evaluate and create visualizations
"""

import sys
from pathlib import Path

# Add src to path to allow imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from sector_etf_momentum.data.fetch import download_all_tickers
from sector_etf_momentum.data.clean import create_aligned_dataset
from sector_etf_momentum.data.dataset import build_modeling_dataset
from sector_etf_momentum.modeling.train import train_model
from sector_etf_momentum.modeling.pipeline import get_feature_importance
from sector_etf_momentum.evaluation.reporting import evaluate_and_save
from sector_etf_momentum.visualization.plots import create_all_plots
from sector_etf_momentum.features.targets import get_feature_columns
from sector_etf_momentum.utils.logging_utils import setup_logger

logger = setup_logger(__name__)


def main():
    """Run complete pipeline."""
    logger.info("=" * 80)
    logger.info("SECTOR ETF MOMENTUM PREDICTION - FULL PIPELINE")
    logger.info("=" * 80)
    
    try:
        # Step 1: Download data
        logger.info("\n" + "=" * 80)
        logger.info("STEP 1: DOWNLOADING DATA")
        logger.info("=" * 80)
        ticker_data = download_all_tickers(force=False)
        aligned = create_aligned_dataset(ticker_data)
        
        # Step 2: Build dataset
        logger.info("\n" + "=" * 80)
        logger.info("STEP 2: BUILDING DATASET")
        logger.info("=" * 80)
        df = build_modeling_dataset(prices=aligned)
        
        # Step 3: Train model
        logger.info("\n" + "=" * 80)
        logger.info("STEP 3: TRAINING MODEL")
        logger.info("=" * 80)
        pipeline, val_metrics = train_model(df=df, model_type='random_forest')
        
        # Step 4: Evaluate
        logger.info("\n" + "=" * 80)
        logger.info("STEP 4: EVALUATION")
        logger.info("=" * 80)
        results = evaluate_and_save(df, pipeline, splits=['train', 'val', 'test'])
        
        # Step 5: Visualize
        logger.info("\n" + "=" * 80)
        logger.info("STEP 5: CREATING VISUALIZATIONS")
        logger.info("=" * 80)
        
        feature_cols = get_feature_columns(df)
        if 'Sector' not in feature_cols:
            feature_cols = ['Sector'] + feature_cols
        feature_importance = get_feature_importance(pipeline, feature_cols)
        
        if 'test' in results:
            create_all_plots(
                df=df,
                predictions=results['test']['predictions'],
                feature_importance=feature_importance,
                split='test'
            )
        
        # Final summary
        logger.info("\n" + "=" * 80)
        logger.info("PIPELINE COMPLETE!")
        logger.info("=" * 80)
        logger.info("\nAll outputs saved:")
        logger.info("  📁 data/raw/ - Raw ETF data")
        logger.info("  📁 data/processed/ - Aligned prices and modeling dataset")
        logger.info("  📁 outputs/models/ - Trained model")
        logger.info("  📁 outputs/metrics/ - Predictions and metrics")
        logger.info("  📁 outputs/plots/ - Visualizations")
        
        if 'test' in results:
            test_metrics = results['test']['metrics']
            logger.info("\n📊 Test Set Performance Summary:")
            if 'classification' in test_metrics:
                cm = test_metrics['classification']
                logger.info(f"  Balanced Accuracy: {cm.get('balanced_accuracy', 0):.4f}")
                logger.info(f"  Macro F1: {cm.get('macro_f1', 0):.4f}")
            if 'ranking' in test_metrics:
                rm = test_metrics['ranking']
                logger.info(f"  Top-1 Hit Rate: {rm.get('top1_hit_rate', 0):.4f}")
                logger.info(f"  NDCG@5: {rm.get('ndcg_at_5', 0):.4f}")
        
        logger.info("\n" + "=" * 80 + "\n")
        
        return 0
        
    except Exception as e:
        logger.error(f"Pipeline error: {str(e)}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
