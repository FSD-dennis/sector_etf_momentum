"""Reporting module for saving evaluation results.

This module handles saving predictions, metrics, and generating reports.
"""

import json
from pathlib import Path
from typing import Optional, Dict
import pandas as pd
import numpy as np

from sector_etf_momentum.config import CLASS_LABELS
from sector_etf_momentum.data.dataset import load_modeling_dataset
from sector_etf_momentum.modeling.train import load_trained_model
from sector_etf_momentum.evaluation.metrics import (
    rank_sectors_by_proba,
    compute_all_metrics,
)
from sector_etf_momentum.utils.logging_utils import get_logger
from sector_etf_momentum.utils.paths import get_metrics_dir

logger = get_logger(__name__)


def generate_predictions(
    df: pd.DataFrame,
    pipeline,
    split: str = 'test',
) -> pd.DataFrame:
    """Generate predictions for a dataset split.
    
    Args:
        df: Modeling dataset
        pipeline: Trained model pipeline
        split: Which split to predict on ('train', 'val', or 'test')
        
    Returns:
        DataFrame with predictions and probabilities
    """
    logger.info(f"Generating predictions for {split} set")
    
    # Filter to specified split
    split_df = df[df['Split'] == split].copy()
    
    if len(split_df) == 0:
        logger.warning(f"No data found for split: {split}")
        return pd.DataFrame()
    
    # Get features (same as training)
    feature_cols = [col for col in split_df.columns 
                    if col not in ['Date', 'Split', 'SectorForwardReturn', 
                                   'BenchmarkForwardReturn', 'ForwardReturn', 'Label']]
    
    # Ensure Sector is in features
    if 'Sector' not in feature_cols:
        feature_cols = ['Sector'] + feature_cols
    
    X = split_df[feature_cols]
    
    # Generate predictions
    y_pred = pipeline.predict(X)
    y_proba = pipeline.predict_proba(X)
    
    # Get class order from pipeline
    classes = pipeline.classes_
    
    # Add predictions to dataframe
    result = split_df[['Date', 'Sector', 'Label', 'ForwardReturn']].copy()
    result['Predicted_Label'] = y_pred
    
    # Add probability columns
    for i, cls in enumerate(classes):
        result[f'{cls.capitalize()}_Proba'] = y_proba[:, i]
    
    # Rank sectors by outperform probability
    result = rank_sectors_by_proba(result, proba_col='Outperform_Proba')
    
    logger.info(f"Generated {len(result)} predictions for {split} set")
    
    return result


def save_predictions(
    predictions: pd.DataFrame,
    output_file: Path,
) -> None:
    """Save predictions to file.
    
    Args:
        predictions: DataFrame with predictions
        output_file: Path to save predictions
    """
    logger.info(f"Saving predictions to {output_file}")
    predictions.to_parquet(output_file, index=False)


def save_metrics(
    metrics: Dict,
    output_file: Path,
) -> None:
    """Save metrics to JSON file.
    
    Args:
        metrics: Dictionary of metrics
        output_file: Path to save metrics
    """
    logger.info(f"Saving metrics to {output_file}")
    
    # Convert numpy types to native Python for JSON serialization
    def convert_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(item) for item in obj]
        else:
            return obj
    
    metrics_clean = convert_types(metrics)
    
    with open(output_file, 'w') as f:
        json.dump(metrics_clean, f, indent=2)


def print_metrics_summary(metrics: Dict, split: str = 'test') -> None:
    """Print a summary of metrics to console.
    
    Args:
        metrics: Dictionary of metrics
        split: Dataset split name
    """
    logger.info(f"\n{'=' * 80}")
    logger.info(f"{split.upper()} SET EVALUATION RESULTS")
    logger.info(f"{'=' * 80}")
    
    # Classification metrics
    if 'classification' in metrics:
        logger.info("\nClassification Metrics:")
        cm = metrics['classification']
        logger.info(f"  Accuracy: {cm.get('accuracy', 0):.4f}")
        logger.info(f"  Balanced Accuracy: {cm.get('balanced_accuracy', 0):.4f}")
        logger.info(f"  Macro F1: {cm.get('macro_f1', 0):.4f}")
        logger.info(f"  Weighted F1: {cm.get('weighted_f1', 0):.4f}")
        
        logger.info("\n  Per-Class Metrics:")
        for label in CLASS_LABELS:
            prec = cm.get(f'{label}_precision', 0)
            rec = cm.get(f'{label}_recall', 0)
            f1 = cm.get(f'{label}_f1', 0)
            logger.info(f"    {label:12s}: P={prec:.4f}, R={rec:.4f}, F1={f1:.4f}")
    
    # Ranking metrics
    if 'ranking' in metrics:
        logger.info("\nRanking Metrics:")
        rm = metrics['ranking']
        logger.info(f"  Top-1 Hit Rate: {rm.get('top1_hit_rate', 0):.4f}")
        logger.info(f"  Mean Daily Spearman: {rm.get('mean_daily_spearman', 0):.4f}")
        logger.info(f"  NDCG@5: {rm.get('ndcg_at_5', 0):.4f}")
    
    logger.info(f"\n{'=' * 80}\n")


def evaluate_and_save(
    df: Optional[pd.DataFrame] = None,
    pipeline = None,
    splits: list = ['train', 'val', 'test'],
) -> Dict:
    """Generate predictions and compute metrics for all splits.
    
    Args:
        df: Modeling dataset (loaded if None)
        pipeline: Trained model (loaded if None)
        splits: Which splits to evaluate
        
    Returns:
        Dictionary mapping split -> predictions and metrics
    """
    logger.info("Running full evaluation and saving results")
    
    # Load dataset if not provided
    if df is None:
        df = load_modeling_dataset()
    
    # Load model if not provided
    if pipeline is None:
        pipeline = load_trained_model()
    
    metrics_dir = get_metrics_dir()
    
    results = {}
    
    for split in splits:
        logger.info(f"\nEvaluating {split} set...")
        
        # Generate predictions
        predictions = generate_predictions(df, pipeline, split)
        
        if len(predictions) == 0:
            logger.warning(f"Skipping {split} (no data)")
            continue
        
        # Compute metrics
        metrics = compute_all_metrics(predictions)
        
        # Print summary
        print_metrics_summary(metrics, split)
        
        # Save predictions
        pred_file = metrics_dir / f"{split}_predictions.parquet"
        save_predictions(predictions, pred_file)
        
        # Save metrics
        metrics_file = metrics_dir / f"{split}_metrics.json"
        save_metrics(metrics, metrics_file)
        
        results[split] = {
            'predictions': predictions,
            'metrics': metrics,
        }
    
    logger.info("\nEvaluation complete. Results saved to outputs/metrics/")
    
    return results
