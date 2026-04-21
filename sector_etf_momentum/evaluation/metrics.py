"""Metrics calculation module for classification and ranking evaluation.

This module computes both classification metrics (accuracy, F1) and
ranking metrics (top-1 hit rate, Spearman correlation, NDCG).
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
from scipy.stats import spearmanr

from sector_etf_momentum.config import CLASS_LABELS
from sector_etf_momentum.utils.logging_utils import get_logger

logger = get_logger(__name__)


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """Compute classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary of classification metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
        'macro_f1': f1_score(y_true, y_pred, average='macro'),
        'weighted_f1': f1_score(y_true, y_pred, average='weighted'),
        'macro_precision': precision_score(y_true, y_pred, average='macro'),
        'macro_recall': recall_score(y_true, y_pred, average='macro'),
    }
    
    # Per-class metrics
    for i, label in enumerate(CLASS_LABELS):
        # Create binary mask for this class
        y_true_binary = (y_true == label).astype(int)
        y_pred_binary = (y_pred == label).astype(int)
        
        metrics[f'{label}_precision'] = precision_score(
            y_true_binary, y_pred_binary, zero_division=0
        )
        metrics[f'{label}_recall'] = recall_score(
            y_true_binary, y_pred_binary, zero_division=0
        )
        metrics[f'{label}_f1'] = f1_score(
            y_true_binary, y_pred_binary, zero_division=0
        )
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    metrics['confusion_matrix'] = cm.tolist()
    
    return metrics


def rank_sectors_by_proba(
    df: pd.DataFrame,
    proba_col: str = 'Outperform_Proba',
) -> pd.DataFrame:
    """Rank sectors by predicted outperform probability within each date.
    
    Args:
        df: DataFrame with Date, Sector, and probability columns
        proba_col: Name of probability column to use for ranking
        
    Returns:
        DataFrame with added 'Rank' column (1 = highest probability)
    """
    df = df.copy()
    
    # Rank within each date (1 = highest probability)
    df['Rank'] = df.groupby('Date')[proba_col].rank(ascending=False, method='first')
    
    return df


def compute_top1_hit_rate(df: pd.DataFrame, label_col: str = 'Label') -> float:
    """Compute top-1 hit rate: how often the top-ranked sector actually outperforms.
    
    Args:
        df: DataFrame with Date, Rank, and Label columns
        label_col: Name of label column
        
    Returns:
        Top-1 hit rate (proportion)
    """
    # Get top-ranked sector for each date
    top1 = df[df['Rank'] == 1].copy()
    
    # Count how many actually outperformed
    hits = (top1[label_col] == 'outperform').sum()
    total = len(top1)
    
    if total == 0:
        return 0.0
    
    return hits / total


def compute_daily_spearman(df: pd.DataFrame, label_col: str = 'Label') -> float:
    """Compute mean daily Spearman correlation between predicted rank and actual performance.
    
    Args:
        df: DataFrame with Date, Rank, ForwardReturn columns
        label_col: Name of label column (not used, keeping for consistency)
        
    Returns:
        Mean Spearman correlation across dates
    """
    correlations = []
    
    for date, group in df.groupby('Date'):
        if len(group) < 2:
            continue
        
        # Get predicted ranks (lower is better) and actual returns
        pred_ranks = group['Rank'].values
        actual_returns = group['ForwardReturn'].values
        
        # Skip if returns are all the same (no variation)
        if len(set(actual_returns)) == 1:
            continue
        
        # Compute Spearman correlation
        # Note: negative correlation expected (lower rank = higher return)
        corr, _ = spearmanr(pred_ranks, actual_returns)
        
        if not np.isnan(corr):
            correlations.append(corr)
    
    if len(correlations) == 0:
        return 0.0
    
    # We expect negative correlation (rank 1 should have highest return)
    # So we negate to get a positive "goodness" metric
    return -np.mean(correlations)


def compute_ndcg_at_k(
    df: pd.DataFrame,
    k: int = 5,
    return_col: str = 'ForwardReturn',
) -> float:
    """Compute mean NDCG@k across all dates.
    
    NDCG (Normalized Discounted Cumulative Gain) measures ranking quality
    by comparing predicted ranking to ideal ranking based on actual returns.
    
    Args:
        df: DataFrame with Date, Rank, and return columns
        k: Number of top items to consider
        return_col: Column name for actual returns
        
    Returns:
        Mean NDCG@k across dates
    """
    def dcg_at_k(returns, k):
        """Compute DCG@k for a single date."""
        returns = np.array(returns[:k])
        if len(returns) == 0:
            return 0.0
        gains = 2 ** returns - 1  # Exponential gain
        discounts = np.log2(np.arange(2, len(returns) + 2))
        return np.sum(gains / discounts)
    
    ndcg_scores = []
    
    for date, group in df.groupby('Date'):
        if len(group) < 2:
            continue
        
        # Sort by predicted rank
        group_sorted = group.sort_values('Rank')
        predicted_returns = group_sorted[return_col].values
        
        # Sort by actual returns (ideal ranking)
        actual_returns_sorted = sorted(group[return_col].values, reverse=True)
        
        # Compute DCG and IDCG
        dcg = dcg_at_k(predicted_returns, k)
        idcg = dcg_at_k(actual_returns_sorted, k)
        
        # Compute NDCG
        if idcg > 0:
            ndcg = dcg / idcg
            ndcg_scores.append(ndcg)
    
    if len(ndcg_scores) == 0:
        return 0.0
    
    return np.mean(ndcg_scores)


def compute_ranking_metrics(df: pd.DataFrame) -> Dict:
    """Compute all ranking metrics.
    
    Args:
        df: DataFrame with Date, Sector, Rank, Label, ForwardReturn columns
        
    Returns:
        Dictionary of ranking metrics
    """
    metrics = {
        'top1_hit_rate': compute_top1_hit_rate(df),
        'mean_daily_spearman': compute_daily_spearman(df),
        'ndcg_at_5': compute_ndcg_at_k(df, k=5),
    }
    
    return metrics


def compute_all_metrics(
    df: pd.DataFrame,
    y_true_col: str = 'Label',
    y_pred_col: str = 'Predicted_Label',
) -> Dict:
    """Compute both classification and ranking metrics.
    
    Args:
        df: DataFrame with predictions
        y_true_col: Column name for true labels
        y_pred_col: Column name for predicted labels
        
    Returns:
        Dictionary with 'classification' and 'ranking' subdictionaries
    """
    logger.info("Computing evaluation metrics")
    
    # Classification metrics
    y_true = df[y_true_col].values
    y_pred = df[y_pred_col].values
    
    classification_metrics = compute_classification_metrics(y_true, y_pred)
    
    # Ranking metrics (requires Date, Rank, ForwardReturn)
    if all(col in df.columns for col in ['Date', 'Rank', 'ForwardReturn']):
        ranking_metrics = compute_ranking_metrics(df)
    else:
        logger.warning("Missing columns for ranking metrics")
        ranking_metrics = {}
    
    return {
        'classification': classification_metrics,
        'ranking': ranking_metrics,
    }
