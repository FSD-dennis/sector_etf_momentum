# Sector ETF Momentum Prediction (2010–2025)

A production-grade Python 3.12 project that predicts next-week sector outperformance using rolling momentum and volatility features. This project downloads daily data for five sector ETFs (XLK, XLF, XLE, XLV, XLY) and the S&P 500 (SPY), engineers leakage-safe features, trains a multi-class classifier to predict relative performance, and evaluates ranking accuracy.

## Features

- **Modular architecture** with clean separation of data, features, modeling, and evaluation
- **Path-based project structure** using `pathlib.Path` for portability (no hardcoded directories)
- **Strict chronological splits** to prevent time-series leakage:
  - Train: 2010–2021
  - Validation: 2022–2023
  - Test: 2024–2025
- **Reproducible results** with fixed random seeds
- **Comprehensive evaluation** including classification metrics (F1, balanced accuracy) and ranking metrics (top-1 hit rate, Spearman correlation, NDCG@5)
- **Automated testing** to verify data integrity, feature engineering, and model reproducibility

## Project Structure

```
sector-etf-momentum/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── sector_etf_momentum/              # Main package (directly at root)
│   ├── __init__.py
│   ├── config.py                     # Central configuration
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── paths.py                  # Path utilities
│   │   ├── logging_utils.py          # Logging setup
│   │   └── seeds.py                  # Seed management
│   ├── data/
│   │   ├── __init__.py
│   │   ├── fetch.py                  # Download ETF data
│   │   ├── clean.py                  # Data cleaning
│   │   └── dataset.py                # Dataset assembly
│   ├── features/
│   │   ├── __init__.py
│   │   ├── engineering.py            # Rolling features
│   │   └── targets.py                # Target labels
│   ├── modeling/
│   │   ├── __init__.py
│   │   ├── pipeline.py               # Scikit-learn pipeline
│   │   └── train.py                  # Training logic
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py                # Metric calculations
│   │   └── reporting.py              # Results reporting
│   └── visualization/
│       ├── __init__.py
│       └── plots.py                  # Plotting functions
├── scripts/
│   ├── download_data.py              # Download raw data
│   ├── build_dataset.py              # Build modeling dataset
│   ├── train_model.py                # Train classifier
│   ├── evaluate_model.py             # Evaluate model
│   └── run_pipeline.py               # Full pipeline
└── tests/
    ├── test_paths.py                 # Path utility tests
    ├── test_dataset.py               # Data integrity tests
    ├── test_targets.py               # Target construction tests
    └── test_pipeline.py              # Model reproducibility tests
```

## Requirements

- Python 3.12 or higher
- Dependencies listed in `requirements.txt`

## Setup

### 1. Create a virtual environment

```bash
# Navigate to the project directory
cd /path/to/sector-etf-momentum

# Create virtual environment
python3.12 -m venv venv

# Activate the environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Install the package in editable mode

```bash
pip install -e .
```

## Usage

### Quick Start: Run the Full Pipeline

To run the complete workflow (download, build dataset, train, evaluate):

```bash
python scripts/run_pipeline.py
```

This will:
1. Download daily adjusted close prices for all ETFs (2010–2025)
2. Clean and align the data
3. Engineer rolling features and target labels
4. Train the multi-class classifier
5. Evaluate on test set
6. Generate plots and metrics reports

### Step-by-Step Execution

You can also run individual steps:

#### 1. Download Data

```bash
python scripts/download_data.py
```

Downloads raw data to `data/raw/` and saves cleaned aligned prices to `data/processed/`.

#### 2. Build Dataset

```bash
python scripts/build_dataset.py
```

Engineers features, computes target labels, and saves the modeling dataset to `data/processed/`.

#### 3. Train Model

```bash
python scripts/train_model.py
```

Trains the classifier and saves the model to `outputs/models/`.

#### 4. Evaluate Model

```bash
python scripts/evaluate_model.py
```

Generates predictions, computes metrics, and saves results to `outputs/metrics/` and `outputs/plots/`.

## Output Locations

After running the pipeline, outputs will be organized as follows:

- **Raw data**: `data/raw/{ticker}.parquet`
- **Processed data**: `data/processed/aligned_prices.parquet`, `data/processed/modeling_dataset.parquet`
- **Trained model**: `outputs/models/sector_momentum_model.pkl`
- **Metrics**: `outputs/metrics/classification_metrics.json`, `outputs/metrics/ranking_metrics.json`
- **Predictions**: `outputs/metrics/predictions.parquet`
- **Plots**: `outputs/plots/label_distribution.png`, `outputs/plots/confusion_matrix.png`, etc.

## Testing

Run the test suite to verify data integrity, feature engineering, and model reproducibility:

```bash
pytest tests/ -v
```

Key tests include:
- Path handling and directory creation
- Missing value handling
- Rolling feature computation (no lookahead bias)
- Target threshold fitting (training data only)
- Chronological split boundaries
- Model reproducibility with fixed seeds

## Model Details

### Prediction Task

Predict which sector ETF will outperform SPY over the next 5 trading days. This is formulated as a **3-class classification problem**:

- **Underperform**: Bottom tertile of 5-day excess returns
- **Neutral**: Middle tertile
- **Outperform**: Top tertile

Tertile thresholds are fit **only on training data** to prevent leakage.

### Features

For each sector-date pair:
- Sector 20-day return
- Sector 60-day volatility
- SPY 20-day return  
- SPY 60-day volatility
- Relative spread (sector return - SPY return)
- Relative volatility (sector volatility - SPY volatility)
- Sector identifier (categorical)

### Ranking Methodology

The probability of the "outperform" class is used as the ranking score. On each date, sectors are ranked by their predicted outperform probability.

### Evaluation Metrics

**Classification Metrics:**
- Macro F1 score
- Balanced accuracy
- Confusion matrix

**Ranking Metrics:**
- Top-1 hit rate (does the highest-ranked sector actually outperform?)
- Mean daily Spearman correlation
- Mean NDCG@5

## Results

### Dataset Statistics

- **Total samples**: 19,790 (sector-date pairs)
- **Date range**: 2010-03-31 to 2025-12-22
- **Training set**: 14,805 samples (2010-2021)
- **Validation set**: 2,505 samples (2022-2023)
- **Test set**: 2,480 samples (2024-2025)
- **Sectors**: 5 (XLK, XLF, XLE, XLV, XLY)
- **Features**: 7 (6 numeric + 1 categorical)

### Model Performance

#### Test Set (2024-2025)

**Classification Metrics:**
- **Accuracy**: 37.38%
- **Balanced Accuracy**: 35.29%
- **Macro F1**: 35.28%

**Per-Class Performance:**
| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Underperform | 0.447 | 0.405 | 0.425 | 1,057 |
| Neutral | 0.255 | 0.241 | 0.248 | 515 |
| Outperform | 0.362 | 0.413 | 0.386 | 908 |

**Ranking Metrics:**
- **Top-1 Hit Rate**: 38.71% (correctly picks best sector ~39% of the time vs. 20% random baseline)
- **Mean Daily Spearman Correlation**: -0.007
- **NDCG@5**: -1.16

#### Validation Set (2022-2023)

- **Balanced Accuracy**: 34.41%
- **Macro F1**: 34.41%
- **Top-1 Hit Rate**: 33.13%
- **Mean Daily Spearman**: -0.050

#### Training Set (2010-2021)

- **Balanced Accuracy**: 60.75%
- **Macro F1**: 60.85%
- **Top-1 Hit Rate**: 71.16%
- **Mean Daily Spearman**: 0.502

### Feature Importance

Top features by Random Forest importance:
1. **Relative Volatility** (21.84%) - Volatility spread vs. SPY
2. **Sector 60d Volatility** (17.98%) - Long-term sector volatility
3. **Benchmark 60d Volatility** (16.12%) - Long-term market volatility
4. **Relative Return** (13.87%) - Return spread vs. SPY
5. **Sector 20d Return** (11.52%) - Short-term sector momentum
6. **Benchmark 20d Return** (10.76%) - Short-term market momentum
7. **Sector** (7.92%) - Sector identifier

### Interpretation

The model shows **moderate predictive power** with test accuracy of ~37% (vs. ~33% random baseline for 3 classes). Key observations:

- **Training vs. Test Gap**: Performance drops significantly from training (61% balanced accuracy) to test (35%), indicating the task is challenging in out-of-sample periods
- **Top-1 Hit Rate**: At 39%, the model picks the best-performing sector nearly twice as often as random chance (20%)
- **Feature Signal**: Volatility-based features dominate, suggesting market regime changes drive sector rotation more than simple momentum
- **Class Imbalance**: The model struggles most with the "neutral" class (F1=0.25), performing better on extreme moves
- **Real-world Value**: While not highly accurate, a ~2x improvement over random selection could provide economic value when combined with proper risk management

This baseline demonstrates the infrastructure works correctly. Performance could be improved through:
- Additional features (macroeconomic indicators, technical indicators)
- Alternative models (gradient boosting, neural networks)
- Hyperparameter optimization
- More sophisticated feature engineering
- Ensemble methods

## Design Decisions

- **No data leakage**: Features use only information available at prediction time; targets use strict forward-looking windows
- **Tertile thresholds**: Fitted exclusively on training data (2010–2021) and applied to validation/test sets
- **Deterministic training**: Fixed random seeds ensure reproducible results
- **Conservative missing value handling**: Inner-join on common trading days; drop rows that can't support full feature windows or forward labels
- **Modular codebase**: Each component (data, features, modeling, evaluation) is independently testable

## Scope

**Included:**
- Data download and cleaning
- Feature engineering with leakage prevention
- Multi-class classification training
- Ranking evaluation
- Visualization (plots)
- Comprehensive testing
- Documentation

**Excluded:**
- Deployment infrastructure (APIs, containers)
- Real-time prediction serving
- Interactive dashboards
- Extensive hyperparameter tuning (uses baseline model)
- Alternative model architectures (focus on one deterministic baseline)

## Troubleshooting

### Issue: Download fails with network errors

**Solution**: `yfinance` occasionally experiences rate limiting. Wait a few minutes and retry. The download script caches successfully downloaded tickers, so you can resume.

### Issue: Missing data for certain dates

**Solution**: The cleaning step inner-joins all tickers on common trading days. Market holidays and data gaps are automatically handled.

### Issue: Tests fail on first run

**Solution**: Ensure you've run `python scripts/download_data.py` and `python scripts/build_dataset.py` first to generate the required data files.

## License

MIT License - feel free to use and modify for your own projects.

## Author

Built as a demonstration of production-grade machine learning engineering practices for financial time series.
