"""Modeling pipeline construction using scikit-learn.

This module defines the preprocessing and model pipeline for
sector momentum prediction.
"""

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from typing import List, Optional

from sector_etf_momentum.config import MODEL_PARAMS, CLASS_LABELS
from sector_etf_momentum.utils.logging_utils import get_logger

logger = get_logger(__name__)


class SectorEncoder(BaseEstimator, TransformerMixin):
    """Encode sector ticker symbols as integers.
    
    Inherits from BaseEstimator and TransformerMixin to ensure
    compatibility with scikit-learn pipelines and cloning.
    """
    
    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.fitted = False
    
    def fit(self, X, y=None):
        """Fit the encoder on sector values.
        
        Args:
            X: DataFrame or Series with Sector column
            y: Ignored (for sklearn compatibility)
            
        Returns:
            self
        """
        if hasattr(X, 'values'):
            sectors = X.values.ravel()
        else:
            sectors = np.array(X).ravel()
        
        self.label_encoder.fit(sectors)
        self.fitted = True
        return self
    
    def transform(self, X):
        """Transform sectors to integer codes.
        
        Args:
            X: DataFrame or Series with Sector column
            
        Returns:
            2D numpy array of encoded sectors
        """
        if not self.fitted:
            raise ValueError("Encoder not fitted. Call fit() first.")
        
        if hasattr(X, 'values'):
            sectors = X.values.ravel()
        else:
            sectors = np.array(X).ravel()
        
        encoded = self.label_encoder.transform(sectors)
        return encoded.reshape(-1, 1)
    
    def fit_transform(self, X, y=None):
        """Fit and transform in one step.
        
        Args:
            X: DataFrame or Series with Sector column
            y: Ignored (for sklearn compatibility)
            
        Returns:
            2D numpy array of encoded sectors
        """
        return self.fit(X, y).transform(X)


def create_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str] = ['Sector'],
) -> ColumnTransformer:
    """Create preprocessing pipeline.
    
    Args:
        numeric_features: List of numeric feature column names
        categorical_features: List of categorical feature names
        
    Returns:
        ColumnTransformer for preprocessing
    """
    # Define transformers
    numeric_transformer = StandardScaler()
    categorical_transformer = SectorEncoder()
    
    # Combine transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
        ],
        remainder='drop'  # Drop any columns not specified
    )
    
    return preprocessor


def create_model_pipeline(
    feature_columns: List[str],
    model_type: str = 'random_forest',
    **model_kwargs,
) -> Pipeline:
    """Create complete modeling pipeline.
    
    Args:
        feature_columns: List of all feature column names
        model_type: Type of model ('random_forest' or 'logistic')
        **model_kwargs: Additional model parameters
        
    Returns:
        Scikit-learn Pipeline
    """
    logger.info(f"Creating {model_type} pipeline")
    
    # Separate numeric and categorical features
    categorical_features = ['Sector']
    numeric_features = [f for f in feature_columns if f not in categorical_features]
    
    logger.info(f"Numeric features ({len(numeric_features)}): {numeric_features}")
    logger.info(f"Categorical features: {categorical_features}")
    
    # Create preprocessor
    preprocessor = create_preprocessor(numeric_features, categorical_features)
    
    # Create model
    if model_type == 'random_forest':
        model_params = MODEL_PARAMS.copy()
        model_params.update(model_kwargs)
        
        # Random Forest specific defaults
        if 'n_estimators' not in model_params:
            model_params['n_estimators'] = 100
        if 'max_depth' not in model_params:
            model_params['max_depth'] = 10
        if 'min_samples_split' not in model_params:
            model_params['min_samples_split'] = 20
        if 'min_samples_leaf' not in model_params:
            model_params['min_samples_leaf'] = 10
        
        model = RandomForestClassifier(**model_params)
        
    elif model_type == 'logistic':
        from sklearn.linear_model import LogisticRegression
        
        model_params = MODEL_PARAMS.copy()
        model_params.update(model_kwargs)
        
        # Logistic regression specific defaults
        if 'max_iter' not in model_params:
            model_params['max_iter'] = 1000
        if 'multi_class' not in model_params:
            model_params['multi_class'] = 'multinomial'
        if 'solver' not in model_params:
            model_params['solver'] = 'lbfgs'
        
        # Remove n_jobs if present (not supported by LogisticRegression)
        model_params.pop('n_jobs', None)
        
        model = LogisticRegression(**model_params)
    
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    
    # Create pipeline
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', model),
    ])
    
    logger.info(f"Pipeline created with {len(pipeline.named_steps)} steps")
    
    return pipeline


def get_feature_importance(pipeline: Pipeline, feature_columns: List[str]) -> dict:
    """Extract feature importance from trained pipeline.
    
    Note: Only works for tree-based models.
    
    Args:
        pipeline: Trained pipeline
        feature_columns: Original feature column names
        
    Returns:
        Dictionary mapping feature names to importance scores
    """
    model = pipeline.named_steps['classifier']
    
    # Check if model has feature_importances_
    if not hasattr(model, 'feature_importances_'):
        logger.warning("Model does not have feature_importances_ attribute")
        return {}
    
    # Get preprocessor to understand feature order
    preprocessor = pipeline.named_steps['preprocessor']
    
    # Build feature name list (numeric features + categorical)
    categorical_features = ['Sector']
    numeric_features = [f for f in feature_columns if f not in categorical_features]
    
    all_feature_names = numeric_features + categorical_features
    
    # Get importances
    importances = model.feature_importances_
    
    if len(all_feature_names) != len(importances):
        logger.warning(
            f"Feature count mismatch: {len(all_feature_names)} names vs "
            f"{len(importances)} importances"
        )
        return {}
    
    # Create dictionary
    importance_dict = dict(zip(all_feature_names, importances))
    
    # Sort by importance
    importance_dict = dict(
        sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    )
    
    return importance_dict
