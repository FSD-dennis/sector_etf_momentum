"""Plotting module for visualizing results.

This module creates various plots to visualize model performance,
label distributions, and feature importance.
"""

from pathlib import Path
from typing import Optional, Dict
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from sector_etf_momentum.config import CLASS_LABELS
from sector_etf_momentum.utils.logging_utils import get_logger
from sector_etf_momentum.utils.paths import get_plots_dir

logger = get_logger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10


def plot_label_distribution(
    df: pd.DataFrame,
    output_file: Optional[Path] = None,
    title: str = "Label Distribution by Split",
) -> None:
    """Plot label distribution across splits.
    
    Args:
        df: DataFrame with Split and Label columns
        output_file: Path to save plot (default: plots dir)
        title: Plot title
    """
    logger.info("Creating label distribution plot")
    
    if output_file is None:
        plots_dir = get_plots_dir()
        output_file = plots_dir / "label_distribution.png"
    
    # Count labels by split
    label_counts = df.groupby(['Split', 'Label']).size().unstack(fill_value=0)
    
    # Ensure all labels are present
    for label in CLASS_LABELS:
        if label not in label_counts.columns:
            label_counts[label] = 0
    
    # Reorder columns
    label_counts = label_counts[CLASS_LABELS]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    label_counts.plot(kind='bar', ax=ax, color=['#d62728', '#7f7f7f', '#2ca02c'])
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Split', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.legend(title='Label', title_fontsize=11, fontsize=10)
    ax.tick_params(axis='x', rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved label distribution plot to {output_file}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_file: Optional[Path] = None,
    title: str = "Confusion Matrix",
    normalize: bool = False,
) -> None:
    """Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        output_file: Path to save plot (default: plots dir)
        title: Plot title
        normalize: If True, normalize by row (true label)
    """
    logger.info("Creating confusion matrix plot")
    
    if output_file is None:
        plots_dir = get_plots_dir()
        output_file = plots_dir / "confusion_matrix.png"
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        fmt = '.2f'
    else:
        fmt = 'd'
    
    # Create plot
    fig, ax = plt.subplots(figsize=(8, 7))
    
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap='Blues',
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        ax=ax,
        cbar_kws={'label': 'Proportion' if normalize else 'Count'}
    )
    
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved confusion matrix to {output_file}")


def plot_feature_importance(
    importance: Dict[str, float],
    output_file: Optional[Path] = None,
    title: str = "Feature Importance",
    top_n: int = 15,
) -> None:
    """Plot feature importance.
    
    Args:
        importance: Dictionary mapping feature -> importance score
        output_file: Path to save plot (default: plots dir)
        title: Plot title
        top_n: Number of top features to show
    """
    logger.info("Creating feature importance plot")
    
    if output_file is None:
        plots_dir = get_plots_dir()
        output_file = plots_dir / "feature_importance.png"
    
    if not importance:
        logger.warning("No feature importance data available")
        return
    
    # Sort and take top N
    sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    top_features = sorted_features[:top_n]
    
    # Reverse for plotting (highest at top)
    features, scores = zip(*top_features[::-1])
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, max(6, len(features) * 0.4)))
    
    y_pos = np.arange(len(features))
    ax.barh(y_pos, scores, color='steelblue')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features)
    ax.set_xlabel('Importance Score', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved feature importance plot to {output_file}")


def plot_ranking_performance(
    predictions: pd.DataFrame,
    output_file: Optional[Path] = None,
    title: str = "Top-Ranked Sector Performance Over Time",
) -> None:
    """Plot performance of top-ranked sectors over time.
    
    Args:
        predictions: DataFrame with Date, Rank, Label, ForwardReturn columns
        output_file: Path to save plot (default: plots dir)
        title: Plot title
    """
    logger.info("Creating ranking performance plot")
    
    if output_file is None:
        plots_dir = get_plots_dir()
        output_file = plots_dir / "ranking_performance.png"
    
    # Get top-ranked sector for each date
    top1 = predictions[predictions['Rank'] == 1].copy()
    top1 = top1.sort_values('Date')
    
    # Create plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # Plot 1: Cumulative returns of top-ranked sectors
    cumulative_returns = (1 + top1['ForwardReturn']).cumprod()
    ax1.plot(top1['Date'], cumulative_returns, linewidth=2, color='steelblue')
    ax1.set_ylabel('Cumulative Return (Product)', fontsize=12)
    ax1.set_title('Cumulative Returns of Top-Ranked Sectors', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    
    # Plot 2: Hit rate over time (rolling window)
    window = 20  # 20-date rolling window
    top1['Hit'] = (top1['Label'] == 'outperform').astype(int)
    rolling_hit_rate = top1['Hit'].rolling(window=window, min_periods=1).mean()
    
    ax2.plot(top1['Date'], rolling_hit_rate, linewidth=2, color='green')
    ax2.set_xlabel('Date', fontsize=12)
    ax2.set_ylabel(f'Hit Rate ({window}-period rolling)', fontsize=12)
    ax2.set_title('Top-1 Hit Rate Over Time', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved ranking performance plot to {output_file}")


def create_all_plots(
    df: pd.DataFrame,
    predictions: pd.DataFrame,
    feature_importance: Optional[Dict[str, float]] = None,
    split: str = 'test',
) -> None:
    """Create all visualization plots.
    
    Args:
        df: Full modeling dataset
        predictions: Predictions for the split
        feature_importance: Feature importance scores
        split: Which split the predictions are from
    """
    logger.info(f"Creating all plots for {split} set")
    
    plots_dir = get_plots_dir()
    
    # Label distribution (full dataset)
    plot_label_distribution(
        df,
        output_file=plots_dir / "label_distribution.png"
    )
    
    # Confusion matrix
    plot_confusion_matrix(
        predictions['Label'].values,
        predictions['Predicted_Label'].values,
        output_file=plots_dir / f"{split}_confusion_matrix.png",
        title=f"Confusion Matrix ({split.capitalize()} Set)",
        normalize=True
    )
    
    # Feature importance
    if feature_importance:
        plot_feature_importance(
            feature_importance,
            output_file=plots_dir / "feature_importance.png"
        )
    
    # Ranking performance
    if all(col in predictions.columns for col in ['Date', 'Rank', 'ForwardReturn']):
        plot_ranking_performance(
            predictions,
            output_file=plots_dir / f"{split}_ranking_performance.png",
            title=f"Top-Ranked Sector Performance ({split.capitalize()} Set)"
        )
    
    logger.info(f"All plots saved to {plots_dir}")
