#!/usr/bin/env python3
"""
Build Spillover Dataset

Steps:
1. Compute PLS1 emotion scores for all meetings
2. Load stock data (market cap, volatility)
3. Build spillover panel with:
   - emotion_spillover (market-cap weighted + time decay)
   - own_emotion
   - volatility_post_5d (target)
   - control variables
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import timedelta
from sklearn.cross_decomposition import PLSRegression

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0305_pca_returns_extended")
STOCK_DIR = Path("/mnt/d/JaneHuang/voice/260126_stock_data/earningscall_full/sp500")
OUTPUT_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0315_spillover")

print("=" * 80)
print("Building Spillover Dataset")
print("=" * 80)

# ── Step 1: Compute PLS1 Emotion Scores ───────────────────────────────────────
print("\n[Step 1] Computing PLS1 emotion scores...")

# Load PCA features and Y
df_X = pd.read_csv(DATA_DIR / "dataset_X.csv")
df_Y_full = pd.read_csv(DATA_DIR / "dataset_Y.csv")

X = df_X.drop(columns=['meeting_id']).values
y_vol = df_Y_full['volatility_post_5d'].values

# Fit PLS1 on full data (n_components=1, as determined in previous experiments)
pls = PLSRegression(n_components=1, scale=True)
pls.fit(X, y_vol)

# Get PLS1 coefficients (weights for 8 PCA components)
pls_coef = pls.coef_.ravel()  # shape: (8,)
print(f"PLS1 coefficients: {pls_coef}")

# Compute emotion scores for all meetings
emotion_scores = X @ pls_coef  # shape: (n_meetings,)
df_X['emotion_score'] = emotion_scores

print(f"Emotion scores: mean={emotion_scores.mean():.4f}, std={emotion_scores.std():.4f}")

# Save
df_X.to_csv(OUTPUT_DIR / "dataset_X_with_emotion.csv", index=False)
print(f"✓ Saved dataset_X_with_emotion.csv")

# ── Step 2: Load Meeting Dates and Filter to Top 30 ───────────────────────────
print("\n[Step 2] Loading meeting dates and filtering to Top 30...")

df_Y_dates = pd.read_csv(OUTPUT_DIR / "dataset_Y_with_dates.csv")
df_Y_dates['meeting_date'] = pd.to_datetime(df_Y_dates['meeting_date'])
df_Y_dates['ticker'] = df_Y_dates['meeting_id'].str.rsplit('_', n=1).str[0]

top30 = pd.read_csv(OUTPUT_DIR / "top30_companies.csv")['ticker'].tolist()
df_top30 = df_Y_dates[df_Y_dates['ticker'].isin(top30)].copy()

print(f"Top 30 meetings: {len(df_top30)}")

# Merge with emotion scores
df_top30 = df_top30.merge(
    df_X[['meeting_id', 'emotion_score']],
    on='meeting_id',
    how='left'
)

print(f"Merged with emotion scores: {len(df_top30)} meetings")

# ── Step 3: Load Stock Data (Market Cap) ──────────────────────────────────────
print("\n[Step 3] Loading stock data for market cap...")

market_caps = {}
missing_tickers = []

for ticker in top30:
    stock_file = STOCK_DIR / ticker / f"{ticker}_stock_data.csv"
    if stock_file.exists():
        try:
            df_stock = pd.read_csv(stock_file)
            df_stock['Date'] = pd.to_datetime(df_stock['Date'])

            # Market cap = Close * Volume (approximation)
            # Better: use Close * Shares Outstanding, but we'll use Close as proxy
            # Normalize by mean to get relative market cap
            avg_close = df_stock['Close'].mean()
            market_caps[ticker] = avg_close
        except Exception as e:
            print(f"  Error loading {ticker}: {e}")
            missing_tickers.append(ticker)
    else:
        print(f"  Missing stock data: {ticker}")
        missing_tickers.append(ticker)

print(f"Loaded market cap for {len(market_caps)}/{len(top30)} companies")
if missing_tickers:
    print(f"Missing: {', '.join(missing_tickers)}")

# Normalize market caps (sum to 1 for weighting)
total_cap = sum(market_caps.values())
market_caps_norm = {k: v/total_cap for k, v in market_caps.items()}

# Save
pd.DataFrame({
    'ticker': list(market_caps.keys()),
    'market_cap_proxy': list(market_caps.values()),
    'market_cap_weight': list(market_caps_norm.values())
}).to_csv(OUTPUT_DIR / "market_caps.csv", index=False)
print(f"✓ Saved market_caps.csv")

# ── Step 4: Build Spillover Variables ─────────────────────────────────────────
print("\n[Step 4] Building spillover variables (10-day window)...")

spillover_data = []
window_days = 10

for idx, row in df_top30.iterrows():
    target_ticker = row['ticker']
    target_date = row['meeting_date']
    target_emotion = row['emotion_score']

    # Find other companies' meetings in [target_date - window_days, target_date - 1]
    window_start = target_date - timedelta(days=window_days)
    window_end = target_date - timedelta(days=1)

    other_meetings = df_top30[
        (df_top30['ticker'] != target_ticker) &
        (df_top30['meeting_date'] >= window_start) &
        (df_top30['meeting_date'] <= window_end)
    ].copy()

    if len(other_meetings) == 0:
        # No spillover
        spillover_data.append({
            'meeting_id': row['meeting_id'],
            'ticker': target_ticker,
            'meeting_date': target_date,
            'own_emotion': target_emotion,
            'emotion_spillover': np.nan,
            'emotion_spillover_pos': np.nan,
            'emotion_spillover_neg': np.nan,
            'n_spillover': 0,
            'volatility_post_5d': row['volatility_post_5d']
        })
    else:
        # Compute spillover with market-cap weighting + time decay
        weights = []
        emotions = []

        for _, other_row in other_meetings.iterrows():
            other_ticker = other_row['ticker']
            other_date = other_row['meeting_date']
            other_emotion = other_row['emotion_score']

            # Market cap weight
            mc_weight = market_caps_norm.get(other_ticker, 1.0/len(top30))

            # Time decay: exponential decay with half-life = 5 days
            days_ago = (target_date - other_date).days
            time_weight = np.exp(-np.log(2) * days_ago / 5.0)

            # Combined weight
            weight = mc_weight * time_weight
            weights.append(weight)
            emotions.append(other_emotion)

        # Normalize weights
        weights = np.array(weights)
        weights = weights / weights.sum()
        emotions = np.array(emotions)

        # Weighted average emotion
        emotion_spillover = (weights * emotions).sum()

        # Separate positive and negative emotions
        emotion_spillover_pos = (weights * np.maximum(emotions, 0)).sum()
        emotion_spillover_neg = (weights * np.minimum(emotions, 0)).sum()

        spillover_data.append({
            'meeting_id': row['meeting_id'],
            'ticker': target_ticker,
            'meeting_date': target_date,
            'own_emotion': target_emotion,
            'emotion_spillover': emotion_spillover,
            'emotion_spillover_pos': emotion_spillover_pos,
            'emotion_spillover_neg': emotion_spillover_neg,
            'n_spillover': len(other_meetings),
            'volatility_post_5d': row['volatility_post_5d']
        })

    if (idx + 1) % 100 == 0:
        print(f"  Processed {idx+1}/{len(df_top30)} meetings...")

df_spillover = pd.DataFrame(spillover_data)
print(f"\nSpillover dataset: {len(df_spillover)} meetings")
print(f"  With spillover: {df_spillover['emotion_spillover'].notna().sum()}")
print(f"  Without spillover: {df_spillover['emotion_spillover'].isna().sum()}")

# ── Step 5: Add Control Variables ─────────────────────────────────────────────
print("\n[Step 5] Adding control variables...")

# Add other Y variables as controls
control_vars = ['volatility_pre_5d', 'return_T-5_T0', 'return_T-10_T0']
for var in control_vars:
    if var in df_Y_dates.columns:
        df_spillover = df_spillover.merge(
            df_Y_dates[['meeting_id', var]],
            on='meeting_id',
            how='left'
        )

print(f"Added control variables: {control_vars}")

# ── Step 6: Save Final Dataset ────────────────────────────────────────────────
print("\n[Step 6] Saving final spillover dataset...")

# Drop rows without spillover for regression
df_spillover_clean = df_spillover.dropna(subset=['emotion_spillover']).copy()

df_spillover.to_csv(OUTPUT_DIR / "spillover_dataset_full.csv", index=False)
df_spillover_clean.to_csv(OUTPUT_DIR / "spillover_dataset_clean.csv", index=False)

print(f"✓ Saved spillover_dataset_full.csv ({len(df_spillover)} rows)")
print(f"✓ Saved spillover_dataset_clean.csv ({len(df_spillover_clean)} rows)")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

print(f"""
Dataset Statistics:
  - Total meetings: {len(df_spillover)}
  - Effective sample (with spillover): {len(df_spillover_clean)}
  - Coverage: {len(df_spillover_clean)/len(df_spillover)*100:.1f}%

Variables:
  - Target: volatility_post_5d
  - Key predictor: emotion_spillover (market-cap weighted + time decay)
  - Separate: emotion_spillover_pos, emotion_spillover_neg
  - Control: own_emotion, volatility_pre_5d, momentum

Emotion Score Statistics:
  - Own emotion: mean={df_spillover_clean['own_emotion'].mean():.4f}, std={df_spillover_clean['own_emotion'].std():.4f}
  - Spillover emotion: mean={df_spillover_clean['emotion_spillover'].mean():.4f}, std={df_spillover_clean['emotion_spillover'].std():.4f}
  - Correlation: {df_spillover_clean[['own_emotion', 'emotion_spillover']].corr().iloc[0,1]:.4f}

Next Step:
  Run panel regression to test spillover effects
""")

print("=" * 80)
