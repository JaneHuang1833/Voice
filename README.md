# Voice: Earnings Call Emotion Analysis

A research project exploring the relationship between executive emotions in earnings call audio and stock market reactions.

## Project Overview

This repository contains experiments analyzing how emotional signals from S&P 500 earnings call audio correlate with stock market volatility and returns. The project uses audio embeddings, dimensionality reduction (PCA, sPCA), and canonical correlation analysis (CCA) to identify predictive patterns.

**Key Finding**: Executive emotions predict short-term volatility (R² ≈ 0.02) but not returns. Emotion spillover effects exist within Technology and Consumer sectors over 3-day windows.

## Repository Structure

```
Voice/
├── experiments/
│   ├── data_processing/          # Q&A segment extraction and dataset building
│   ├── cca_analysis/              # Canonical Correlation Analysis experiments
│   ├── spca_alignment/            # Supervised PCA alignment methods
│   ├── pls_analysis/              # Partial Least Squares experiments
│   └── spillover_analysis/        # Cross-company emotion spillover studies
├── stock_data.py                  # Stock data utilities
├── EXPERIMENTS_OVERVIEW.md        # Detailed experiment timeline and findings
├── CCA实验综合总结报告.md          # Comprehensive CCA experiment report (Chinese)
└── README.md                      # This file
```

## Experiments

### 1. Data Processing
- **Q&A Segment Extraction**: Split earnings call transcripts into Q&A segments
- **Dataset Construction**: Build feature matrices (X: audio emotions, Y: market reactions)
- **Coverage**: 8,219 meetings from S&P 500 companies (2015-2021)

### 2. Feature Engineering
- **Audio Features**: 24 emotion statistics (mean/max/std for 8 emotions) + 8 PCA components from 1024-dim embeddings
- **Market Features**: Returns (T+1 to T+20), volatility (5/10/20-day), volume, Sharpe ratio
- **Best Model**: Fusion of low-dimensional acoustic features + emotion features (CV = 0.1988, R² = 0.0443)

### 3. Methodology Comparison
- **CCA vs PLS**: CCA outperforms PLS for multi-target prediction (R² = 0.0165 vs 0.0139)
- **sPCA Alignment**: Supervised alignment before dimensionality reduction slightly improves performance
- **Key Insight**: CCA is insensitive to feature scaling; PLS is sensitive (use `scale=False`)

### 4. Emotion Spillover
- **Research Question**: Does Company A's emotion affect Company B's volatility?
- **Method**: Market-cap weighted × time-decay spillover variable
- **Results**:
  - **3-day window**: Significant spillover (β = 0.001482, p = 0.032)
  - **10-day window**: No significant effect
  - **Sector-specific**: Technology (β = 0.006, p = 0.026) and Consumer (β = 0.002, p = 0.028) show spillover; Healthcare and Financials do not

## Key Findings

### Predictability
- **Volatility**: Weakly predictable (R² ≈ 0.02)
- **Returns**: Not predictable (R² < 0)
- **Best Target**: `volatility_post_5d` (5-day post-meeting volatility)

### Emotion Spillover
- **Temporal**: Short-term effect (3 days), not long-term (10 days)
- **Sectoral**: Technology and Consumer sectors show spillover; Healthcare and Financials do not
- **Economic Significance**: 1σ increase in peer emotion → 0.6% increase in volatility (Technology)

### Methodological Contributions
1. **CCA Scaling Insensitivity**: CCA optimizes correlation, which cancels out scaling factors
2. **Alignment Timing**: Supervised alignment should occur in high-dimensional space before dimensionality reduction
3. **PLS for Prediction**: Use PLS1 coefficients for emotion synthesis when prediction is the goal

## Installation

```bash
# Clone repository
git clone https://github.com/JaneHuang1833/Voice.git
cd Voice

# Install dependencies
pip install numpy pandas scikit-learn scipy matplotlib seaborn
```

## Usage

### 1. Build Dataset
```bash
cd experiments/data_processing
python build_XY_datasets_4k.py
```

### 2. Run CCA Experiment
```bash
cd experiments/cca_analysis
python run_cca_experiment.py
```

### 3. Analyze Spillover
```bash
cd experiments/spillover_analysis
python build_spillover_dataset.py
python run_spillover_regression.py
```

## Data

**Note**: Raw audio data is not included in this repository due to size constraints. The experiments use pre-computed emotion features and embeddings.

### Data Structure
- **Audio Features**: `/mnt/e/sp500_emotions/{TICKER}/{YEAR}{QUARTER}/{TICKER}_{YEAR}{QUARTER}_a_segments.csv`
- **Stock Data**: `data/sp500/{TICKER}/`
- **Metadata**: `data/sp500/{TICKER}/{YEAR}{QUARTER}/{TICKER}_{YEAR}{QUARTER}_meta.csv`

## Results Summary

| Experiment | Method | Features | CV Score | Best R² | Key Insight |
|------------|--------|----------|----------|---------|-------------|
| Baseline | PCA only | 8 PCA | 0.1243 | 0.0165 | Unsupervised baseline |
| sPCA Alignment | sPCA → PCA | 8 aligned | 0.1251 | 0.0173 | Slight improvement |
| Low-dim Fusion | Emotion + Acoustic | 46 features | 0.1988 | 0.0443 | Best performance |
| PLS1 | Single target | 8 PCA | - | 0.0139 | Good for prediction |
| Spillover (3-day) | Weighted spillover | - | - | - | β = 0.001482, p = 0.032 |

## Limitations

1. **Weak Signal**: R² ≈ 0.02 indicates very weak predictive power
2. **Linear Methods**: PCA, CCA, PLS are all linear; non-linear methods may improve
3. **Sample Size**: 7,283 meetings from S&P 500 Top 30 (2015-2021)
4. **Causality**: Cannot rule out common factors driving both emotion and volatility

## Future Directions

- **Data Expansion**: Extend to all S&P 500 companies and longer time period
- **Non-linear Methods**: Test neural networks and other non-linear models
- **Network Analysis**: Build emotion network to identify key information hubs
- **Real-time System**: Develop live spillover monitoring and trading signals

## Citation

If you use this code or findings in your research, please cite:

```
Huang, J. (2026). Voice: Earnings Call Emotion Analysis.
GitHub repository: https://github.com/JaneHuang1833/Voice
```

## License

MIT License

## Contact

**Author**: Jane Huang
**Email**: [Jane.Huang1833@gmail.com]
**Project Date**: March 2026

## Acknowledgments

This project analyzes S&P 500 earnings call audio data to understand the relationship between executive emotions and market reactions. Special thanks to the open-source community for providing the tools that made this research possible.
