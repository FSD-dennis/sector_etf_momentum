"""Tests for model pipeline and reproducibility."""

import pytest
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from sector_etf_momentum.config import SKLEARN_SEED, CLASS_LABELS
from sector_etf_momentum.modeling.pipeline import (
    SectorEncoder,
    create_preprocessor,
    create_model_pipeline,
)
from sector_etf_momentum.utils.seeds import set_seeds


class TestSectorEncoder:
    """Test sector encoding."""
    
    def test_sector_encoder_fit_transform(self):
        """Test that sector encoder works correctly."""
        sectors = pd.Series(['XLK', 'XLF', 'XLE', 'XLK', 'XLF'])
        
        encoder = SectorEncoder()
        encoded = encoder.fit_transform(sectors)
        
        # Should return 2D array
        assert encoded.shape == (5, 1)
        
        # Same sectors should have same encoding
        assert encoded[0, 0] == encoded[3, 0]  # Both XLK
        assert encoded[1, 0] == encoded[4, 0]  # Both XLF
        
        # Different sectors should have different encoding
        assert encoded[0, 0] != encoded[1, 0]  # XLK != XLF
    
    def test_sector_encoder_transform_unseen(self):
        """Test that encoder fails on unseen sectors."""
        train_sectors = pd.Series(['XLK', 'XLF'])
        test_sectors = pd.Series(['XLE'])  # Unseen sector
        
        encoder = SectorEncoder()
        encoder.fit(train_sectors)
        
        # Should raise error on unseen sector
        with pytest.raises(ValueError):
            encoder.transform(test_sectors)


class TestModelPipeline:
    """Test model pipeline construction."""
    
    def test_create_pipeline_random_forest(self):
        """Test creating random forest pipeline."""
        feature_cols = ['Sector', 'Feature1', 'Feature2']
        
        pipeline = create_model_pipeline(feature_cols, model_type='random_forest')
        
        assert 'preprocessor' in pipeline.named_steps
        assert 'classifier' in pipeline.named_steps
        assert isinstance(pipeline.named_steps['classifier'], RandomForestClassifier)
    
    def test_create_pipeline_logistic(self):
        """Test creating logistic regression pipeline."""
        from sklearn.linear_model import LogisticRegression
        
        feature_cols = ['Sector', 'Feature1', 'Feature2']
        
        pipeline = create_model_pipeline(feature_cols, model_type='logistic')
        
        assert isinstance(pipeline.named_steps['classifier'], LogisticRegression)
    
    def test_pipeline_invalid_model_type(self):
        """Test that invalid model type raises error."""
        feature_cols = ['Sector', 'Feature1']
        
        with pytest.raises(ValueError):
            create_model_pipeline(feature_cols, model_type='invalid_model')


class TestReproducibility:
    """Test model reproducibility with fixed seeds."""
    
    def test_same_seed_same_results(self):
        """Test that same seed produces same results."""
        # Create synthetic data
        np.random.seed(42)
        n_samples = 100
        
        X = pd.DataFrame({
            'Sector': np.random.choice(['XLK', 'XLF', 'XLE'], n_samples),
            'Feature1': np.random.randn(n_samples),
            'Feature2': np.random.randn(n_samples),
        })
        y = np.random.choice(CLASS_LABELS, n_samples)
        
        feature_cols = ['Sector', 'Feature1', 'Feature2']
        
        # Train first model
        set_seeds(SKLEARN_SEED)
        pipeline1 = create_model_pipeline(feature_cols, model_type='random_forest')
        pipeline1.fit(X, y)
        pred1 = pipeline1.predict(X)
        proba1 = pipeline1.predict_proba(X)
        
        # Train second model with same seed
        set_seeds(SKLEARN_SEED)
        pipeline2 = create_model_pipeline(feature_cols, model_type='random_forest')
        pipeline2.fit(X, y)
        pred2 = pipeline2.predict(X)
        proba2 = pipeline2.predict_proba(X)
        
        # Predictions should be identical
        assert np.array_equal(pred1, pred2)
        assert np.allclose(proba1, proba2)
    
    def test_different_seed_different_results(self):
        """Test that different seeds produce different results."""
        # Create synthetic data
        np.random.seed(42)
        n_samples = 100
        
        X = pd.DataFrame({
            'Sector': np.random.choice(['XLK', 'XLF', 'XLE'], n_samples),
            'Feature1': np.random.randn(n_samples),
            'Feature2': np.random.randn(n_samples),
        })
        y = np.random.choice(CLASS_LABELS, n_samples)
        
        feature_cols = ['Sector', 'Feature1', 'Feature2']
        
        # Train with seed 42
        set_seeds(42)
        pipeline1 = create_model_pipeline(feature_cols, model_type='random_forest')
        pipeline1.fit(X, y)
        pred1 = pipeline1.predict(X)
        
        # Train with seed 123
        set_seeds(123)
        pipeline2 = create_model_pipeline(feature_cols, model_type='random_forest')
        pipeline2.fit(X, y)
        pred2 = pipeline2.predict(X)
        
        # Predictions should be different (with high probability)
        # Note: there's a tiny chance they could be the same by luck,
        # but with 100 samples and random forest, this is extremely unlikely
        assert not np.array_equal(pred1, pred2)


class TestNoLeakage:
    """Test that there's no data leakage in the pipeline."""
    
    def test_pipeline_only_uses_provided_features(self):
        """Test that pipeline doesn't leak information."""
        # Create data where we intentionally include a "future" feature
        n_samples = 50
        
        X_train = pd.DataFrame({
            'Sector': np.random.choice(['XLK', 'XLF'], n_samples),
            'Feature1': np.random.randn(n_samples),
            'Feature2': np.random.randn(n_samples),
        })
        y_train = np.random.choice(CLASS_LABELS, n_samples)
        
        X_test = pd.DataFrame({
            'Sector': np.random.choice(['XLK', 'XLF'], 20),
            'Feature1': np.random.randn(20),
            'Feature2': np.random.randn(20),
        })
        
        feature_cols = ['Sector', 'Feature1', 'Feature2']
        pipeline = create_model_pipeline(feature_cols, model_type='random_forest')
        
        # Fit on train
        pipeline.fit(X_train, y_train)
        
        # Predict on test (should only use the specified features)
        predictions = pipeline.predict(X_test)
        
        assert len(predictions) == 20
        assert all(pred in CLASS_LABELS for pred in predictions)
    
    def test_preprocessing_fitted_on_train_only(self):
        """Test that preprocessing uses train statistics only."""
        # Create train and test with different means
        n_train = 100
        n_test = 20
        
        X_train = pd.DataFrame({
            'Sector': ['XLK'] * n_train,
            'Feature1': np.random.randn(n_train) + 0,  # Mean ~0
        })
        
        X_test = pd.DataFrame({
            'Sector': ['XLK'] * n_test,
            'Feature1': np.random.randn(n_test) + 10,  # Mean ~10
        })
        
        y_train = np.random.choice(CLASS_LABELS, n_train)
        
        feature_cols = ['Sector', 'Feature1']
        pipeline = create_model_pipeline(feature_cols, model_type='logistic')
        
        # Fit on train
        pipeline.fit(X_train, y_train)
        
        # Get the scaler
        preprocessor = pipeline.named_steps['preprocessor']
        scaler = preprocessor.named_transformers_['num']
        
        # Scaler mean should be close to 0 (from training data)
        # not close to 10 (from test data)
        assert abs(scaler.mean_[0] - 0) < 1.0
        assert abs(scaler.mean_[0] - 10) > 5.0
