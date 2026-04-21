"""Central configuration for the sector ETF momentum prediction project.

This module defines all constants including tickers, date ranges,
split boundaries, random seeds, feature parameters, and output paths.
"""

from datetime import datetime
from pathlib import Path

# ============================================================================
# Tickers and Market Data
# ============================================================================

# Sector ETFs to analyze
SECTOR_TICKERS = [
    "XLK",  # Technology
    "XLF",  # Financials
    "XLE",  # Energy
    "XLV",  # Health Care
    "XLY",  # Consumer Discretionary
]

# Benchmark
BENCHMARK_TICKER = "SPY"  # S&P 500

# All tickers combined
ALL_TICKERS = SECTOR_TICKERS + [BENCHMARK_TICKER]

# ============================================================================
# Date Ranges
# ============================================================================

# Overall data range (inclusive)
DATA_START_DATE = "2010-01-01"
DATA_END_DATE = "2025-12-31"

# Train/validation/test split dates
TRAIN_START = "2010-01-01"
TRAIN_END = "2021-12-31"

VAL_START = "2022-01-01"
VAL_END = "2023-12-31"

TEST_START = "2024-01-01"
TEST_END = "2025-12-31"

# ============================================================================
# Feature Engineering Parameters
# ============================================================================

# Rolling window parameters
SHORT_WINDOW = 20  # 20-day rolling return
LONG_WINDOW = 60   # 60-day rolling volatility

# Forward prediction horizon
FORWARD_HORIZON = 5  # 5-day forward returns

# Target classes (tertile-based)
NUM_CLASSES = 3
CLASS_LABELS = ["underperform", "neutral", "outperform"]

# ============================================================================
# Model Configuration
# ============================================================================

# Random seeds for reproducibility
RANDOM_SEED = 42
NUMPY_SEED = 42
SKLEARN_SEED = 42

# Model hyperparameters (baseline)
MODEL_PARAMS = {
    "random_state": SKLEARN_SEED,
    "n_jobs": -1,
    "class_weight": "balanced",
    # Additional params can be added for specific models
}

# ============================================================================
# File Paths (relative to project root)
# ============================================================================

# Directory structure
DATA_DIR = "data"
RAW_DATA_DIR = f"{DATA_DIR}/raw"
PROCESSED_DATA_DIR = f"{DATA_DIR}/processed"
OUTPUTS_DIR = "outputs"
MODELS_DIR = f"{OUTPUTS_DIR}/models"
METRICS_DIR = f"{OUTPUTS_DIR}/metrics"
PLOTS_DIR = f"{OUTPUTS_DIR}/plots"

# File names
ALIGNED_PRICES_FILE = "aligned_prices.parquet"
MODELING_DATASET_FILE = "modeling_dataset.parquet"
MODEL_FILE = "sector_momentum_model.pkl"
TRAIN_PREDICTIONS_FILE = "train_predictions.parquet"
VAL_PREDICTIONS_FILE = "val_predictions.parquet"
TEST_PREDICTIONS_FILE = "test_predictions.parquet"
CLASSIFICATION_METRICS_FILE = "classification_metrics.json"
RANKING_METRICS_FILE = "ranking_metrics.json"

# ============================================================================
# Logging Configuration
# ============================================================================

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOG_LEVEL = "INFO"

# ============================================================================
# Validation
# ============================================================================

def validate_config():
    """Validate configuration consistency."""
    # Check date ordering
    assert TRAIN_START <= TRAIN_END, "Invalid training date range"
    assert VAL_START <= VAL_END, "Invalid validation date range"
    assert TEST_START <= TEST_END, "Invalid test date range"
    assert TRAIN_END < VAL_START, "Training and validation periods overlap"
    assert VAL_END < TEST_START, "Validation and test periods overlap"
    
    # Check window parameters
    assert SHORT_WINDOW > 0, "Short window must be positive"
    assert LONG_WINDOW > SHORT_WINDOW, "Long window must exceed short window"
    assert FORWARD_HORIZON > 0, "Forward horizon must be positive"
    
    # Check tickers
    assert len(SECTOR_TICKERS) > 0, "Must specify at least one sector ticker"
    assert BENCHMARK_TICKER not in SECTOR_TICKERS, "Benchmark should not be in sector list"
    
    # Check classes
    assert NUM_CLASSES == 3, "Current implementation supports 3-class classification"
    assert len(CLASS_LABELS) == NUM_CLASSES, "Mismatch between NUM_CLASSES and CLASS_LABELS"


# Validate on import
validate_config()
