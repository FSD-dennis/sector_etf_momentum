"""Model training module.

This module handles training the sector momentum classifier and
saving the trained model.
"""

from pathlib import Path
from typing import Optional, Tuple
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import classification_report, balanced_accuracy_score

from sector_etf_momentum.config import CLASS_LABELS, SKLEARN_SEED
from sector_etf_momentum.data.dataset import load_modeling_dataset
from sector_etf_momentum.features.targets import get_feature_columns
from sector_etf_momentum.modeling.pipeline import create_model_pipeline, get_feature_importance
from sector_etf_momentum.utils.logging_utils import get_logger
from sector_etf_momentum.utils.paths import get_models_dir
from sector_etf_momentum.utils.seeds import set_seeds

logger = get_logger(__name__)


def prepare_train_val_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Prepare training and validation datasets.
    
    Args:
        df: Complete modeling dataset with Split column
        
    Returns:
        Tuple of (X_train, y_train, X_val, y_val)
    """
    logger.info("Preparing train/val splits")
    
    # Get feature columns
    feature_cols = get_feature_columns(df)
    
    # Add Sector to features (will be encoded in pipeline)
    if 'Sector' not in feature_cols:
        feature_cols = ['Sector'] + feature_cols
    
    # Split data
    train_df = df[df['Split'] == 'train'].copy()
    val_df = df[df['Split'] == 'val'].copy()
    
    logger.info(f"Training set: {len(train_df)} rows")
    logger.info(f"Validation set: {len(val_df)} rows")
    
    # Prepare X and y
    X_train = train_df[feature_cols]
    y_train = train_df['Label']
    
    X_val = val_df[feature_cols]
    y_val = val_df['Label']
    
    # Validate no missing values
    assert not X_train.isna().any().any(), "Training features have missing values"
    assert not y_train.isna().any(), "Training labels have missing values"
    assert not X_val.isna().any().any(), "Validation features have missing values"
    assert not y_val.isna().any(), "Validation labels have missing values"
    
    # Log label distributions
    logger.info("\nTraining label distribution:")
    logger.info(y_train.value_counts().sort_index())
    
    logger.info("\nValidation label distribution:")
    logger.info(y_val.value_counts().sort_index())
    
    return X_train, y_train, X_val, y_val


def train_model(
    df: Optional[pd.DataFrame] = None,
    model_type: str = 'random_forest',
    output_file: Optional[Path] = None,
    **model_kwargs,
):
    """Train the sector momentum classifier.
    
    Args:
        df: Modeling dataset (loaded if None)
        model_type: Type of model ('random_forest' or 'logistic')
        output_file: Path to save trained model (default: models dir)
        **model_kwargs: Additional model parameters
        
    Returns:
        Tuple of (trained_pipeline, validation_metrics)
    """
    logger.info("=" * 80)
    logger.info("TRAINING SECTOR MOMENTUM MODEL")
    logger.info("=" * 80)
    
    # Set seeds for reproducibility
    set_seeds(SKLEARN_SEED)
    
    # Load dataset if not provided
    if df is None:
        df = load_modeling_dataset()
    
    # Prepare train/val data
    X_train, y_train, X_val, y_val = prepare_train_val_data(df)
    
    # Get feature columns (excluding Sector which is handled separately)
    all_features = list(X_train.columns)
    
    # Create pipeline
    pipeline = create_model_pipeline(
        feature_columns=all_features,
        model_type=model_type,
        **model_kwargs
    )
    
    # Train model
    logger.info(f"\nTraining {model_type} model...")
    pipeline.fit(X_train, y_train)
    logger.info("Training complete")
    
    # Evaluate on validation set
    logger.info("\nEvaluating on validation set...")
    y_val_pred = pipeline.predict(X_val)
    
    # Get prediction probabilities
    y_val_proba = pipeline.predict_proba(X_val)
    
    # Calculate metrics
    val_balanced_acc = balanced_accuracy_score(y_val, y_val_pred)
    
    logger.info(f"\nValidation Balanced Accuracy: {val_balanced_acc:.4f}")
    
    # Classification report
    logger.info("\nValidation Classification Report:")
    report = classification_report(
        y_val,
        y_val_pred,
        target_names=CLASS_LABELS,
        digits=4
    )
    logger.info("\n" + report)
    
    # Feature importance (if available)
    importance = get_feature_importance(pipeline, all_features)
    if importance:
        logger.info("\nTop 10 Feature Importances:")
        for i, (feature, score) in enumerate(list(importance.items())[:10]):
            logger.info(f"  {i+1}. {feature}: {score:.4f}")
    
    # Prepare validation metrics
    val_metrics = {
        'balanced_accuracy': val_balanced_acc,
        'classification_report': report,
        'feature_importance': importance,
    }
    
    # Save model
    if output_file is None:
        models_dir = get_models_dir()
        output_file = models_dir / "sector_momentum_model.pkl"
    
    logger.info(f"\nSaving trained model to {output_file}")
    joblib.dump(pipeline, output_file)
    
    logger.info("\n" + "=" * 80)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 80)
    
    return pipeline, val_metrics


def load_trained_model(model_file: Optional[Path] = None):
    """Load a previously trained model.
    
    Args:
        model_file: Path to model file (default: models dir)
        
    Returns:
        Trained pipeline
        
    Raises:
        FileNotFoundError: If model file doesn't exist
    """
    if model_file is None:
        models_dir = get_models_dir()
        model_file = models_dir / "sector_momentum_model.pkl"
    
    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found at {model_file}")
    
    logger.info(f"Loading trained model from {model_file}")
    pipeline = joblib.load(model_file)
    
    return pipeline
