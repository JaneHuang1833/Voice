#!/usr/bin/env python3
"""
Build X and Y datasets from E drive processed meetings (4000+ samples)
Based on: /home/ivyhuang/project/earningscall_full/prompt/0301_build_XY_datasets.md
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import logging
import sys

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('dataset_construction_4k.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

# Paths
EMOTIONS_PATH = Path("/mnt/e/sp500_emotions")
STOCK_DATA_PATH = Path("/home/ivyhuang/project/earningscall_full/data/sp500")
OUTPUT_PATH = Path("/home/ivyhuang/project/earningscall_full/data/0303_FE_4k")

# Create output directory
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# Emotion columns
EMOTION_COLS = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised', 'unknown']

def find_all_meetings():
    """Scan E drive for all meetings with A segments"""
    meetings = []

    logging.info(f"Scanning {EMOTIONS_PATH} for meetings with A segments...")

    for ticker_dir in sorted(EMOTIONS_PATH.iterdir()):
        if not ticker_dir.is_dir():
            continue

        ticker = ticker_dir.name

        for meeting_dir in sorted(ticker_dir.iterdir()):
            if not meeting_dir.is_dir():
                continue

            year_quarter = meeting_dir.name

            # Check for A segments file
            a_file = meeting_dir / f"{ticker}_{year_quarter}_a_segments.csv"

            if a_file.exists():
                meetings.append({
                    'ticker': ticker,
                    'year_quarter': year_quarter,
                    'a_file': a_file,
                    'meeting_id': f"{ticker}_{year_quarter}"
                })

    logging.info(f"Found {len(meetings)} meetings with A segments")
    return meetings

def load_meeting_date(ticker, year_quarter):
    """Load meeting date from meta.csv"""
    try:
        meta_file = STOCK_DATA_PATH / ticker / year_quarter / f"{ticker}_{year_quarter}_meta.csv"
        if not meta_file.exists():
            return None

        meta_df = pd.read_csv(meta_file)
        if 'meeting_date2' in meta_df.columns and len(meta_df) > 0:
            return pd.to_datetime(meta_df['meeting_date2'].iloc[0])
        return None
    except Exception as e:
        logging.warning(f"Error loading meta for {ticker}_{year_quarter}: {e}")
        return None

def build_X_features(meetings):
    """Build Dataset X: Audio emotion features"""
    logging.info("Building Dataset X...")

    X_data = []
    embeddings_list = []
    valid_meetings = []

    for i, meeting in enumerate(meetings):
        if (i + 1) % 500 == 0:
            logging.info(f"Processing meeting {i+1}/{len(meetings)}...")

        try:
            # Load A segments (E drive uses comma separator)
            df = pd.read_csv(meeting['a_file'], on_bad_lines='skip')

            if len(df) == 0:
                logging.warning(f"Empty A segments: {meeting['meeting_id']}")
                continue

            # Calculate emotion statistics
            features = {'meeting_id': meeting['meeting_id']}

            for emotion in EMOTION_COLS:
                if emotion in df.columns:
                    features[f'{emotion}_mean'] = df[emotion].mean()
                    features[f'{emotion}_max'] = df[emotion].max()
                    features[f'{emotion}_std'] = df[emotion].std()

            # Extract embeddings
            embedding_cols = [col for col in df.columns if col.startswith('Embedding_')]
            if len(embedding_cols) > 0:
                # Mean pooling across all seconds
                embedding_mean = df[embedding_cols].mean(axis=0).values
                embeddings_list.append(embedding_mean)
                valid_meetings.append(meeting)
                X_data.append(features)
            else:
                logging.warning(f"No embeddings found: {meeting['meeting_id']}")

        except Exception as e:
            logging.error(f"Error processing {meeting['meeting_id']}: {e}")
            continue

    logging.info(f"Successfully processed {len(X_data)} meetings for X features")

    # Convert to DataFrame
    X_df = pd.DataFrame(X_data)

    # Apply PCA to embeddings
    logging.info("Applying PCA to embeddings...")
    embeddings_array = np.array(embeddings_list)

    # Standardize before PCA
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings_array)

    # PCA with 8 components
    pca = PCA(n_components=8)
    embeddings_pca = pca.fit_transform(embeddings_scaled)

    logging.info(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.4f}")
    logging.info(f"Per component: {pca.explained_variance_ratio_}")

    # Add PCA features to X_df
    for i in range(8):
        X_df[f'pca_{i+1}'] = embeddings_pca[:, i]

    return X_df, valid_meetings

def build_Y_features(valid_meetings):
    """Build Dataset Y: Stock market reaction features"""
    logging.info("Building Dataset Y...")

    Y_data = []
    final_meetings = []

    for i, meeting in enumerate(valid_meetings):
        if (i + 1) % 500 == 0:
            logging.info(f"Processing meeting {i+1}/{len(valid_meetings)}...")

        try:
            ticker = meeting['ticker']
            year_quarter = meeting['year_quarter']

            # Load meeting date
            meeting_date = load_meeting_date(ticker, year_quarter)
            if meeting_date is None:
                logging.warning(f"No meeting date: {meeting['meeting_id']}")
                continue

            # Load stock data
            stock_file = STOCK_DATA_PATH / ticker / f"{ticker}_stock_data.csv"
            if not stock_file.exists():
                logging.warning(f"No stock data: {ticker}")
                continue

            stock_df = pd.read_csv(stock_file)
            stock_df['Date'] = pd.to_datetime(stock_df['Date'])
            stock_df = stock_df.sort_values('Date').reset_index(drop=True)

            # Find T=0 (event date)
            event_idx = stock_df[stock_df['Date'] == meeting_date].index
            if len(event_idx) == 0:
                # Try to find closest date
                stock_df['date_diff'] = (stock_df['Date'] - meeting_date).abs()
                event_idx = stock_df['date_diff'].idxmin()
                if stock_df.loc[event_idx, 'date_diff'] > timedelta(days=7):
                    logging.warning(f"Meeting date too far from trading days: {meeting['meeting_id']}")
                    continue
            else:
                event_idx = event_idx[0]

            # Define windows
            pre_start = max(0, event_idx - 5)
            pre_end = event_idx
            post_start = event_idx
            post_end = min(len(stock_df), event_idx + 6)

            # Check if we have enough data
            if pre_end - pre_start < 3 or post_end - post_start < 3:
                logging.warning(f"Insufficient data around event: {meeting['meeting_id']}")
                continue

            features = {'meeting_id': meeting['meeting_id']}

            # Cumulative returns
            if 'Returns' in stock_df.columns:
                returns = stock_df['Returns'].values
                features['cum_return_T0_T1'] = returns[event_idx:min(event_idx+2, len(returns))].sum()
                features['cum_return_T0_T2'] = returns[event_idx:min(event_idx+3, len(returns))].sum()
                features['cum_return_T0_T5'] = returns[event_idx:min(event_idx+6, len(returns))].sum()

            # Volatility ratios
            if 'Parkinson_Vol' in stock_df.columns:
                pre_vol = stock_df.loc[pre_start:pre_end-1, 'Parkinson_Vol'].mean()
                post_vol = stock_df.loc[post_start:post_end-1, 'Parkinson_Vol'].mean()
                features['vol_ratio_parkinson'] = post_vol / pre_vol if pre_vol > 0 else np.nan

            if 'GK_Vol' in stock_df.columns:
                pre_vol = stock_df.loc[pre_start:pre_end-1, 'GK_Vol'].mean()
                post_vol = stock_df.loc[post_start:post_end-1, 'GK_Vol'].mean()
                features['vol_ratio_gk'] = post_vol / pre_vol if pre_vol > 0 else np.nan

            # Intraday range
            if 'Intraday_Range' in stock_df.columns:
                features['avg_intraday_range_post'] = stock_df.loc[post_start:post_end-1, 'Intraday_Range'].mean()

            # Volume features
            if 'Volume' in stock_df.columns:
                # Abnormal volume (compare to past 30 days)
                baseline_start = max(0, event_idx - 30)
                baseline_vol = stock_df.loc[baseline_start:pre_end-1, 'Volume'].mean()
                post_vol = stock_df.loc[post_start:post_end-1, 'Volume'].mean()
                features['abnormal_volume_ratio'] = post_vol / baseline_vol if baseline_vol > 0 else np.nan

                # Volume spike on T=0
                event_vol = stock_df.loc[event_idx, 'Volume']
                features['volume_spike_T0'] = event_vol / baseline_vol if baseline_vol > 0 else np.nan

            # Illiquidity change
            if 'Illiquidity' in stock_df.columns:
                pre_illiq = stock_df.loc[pre_start:pre_end-1, 'Illiquidity'].mean()
                post_illiq = stock_df.loc[post_start:post_end-1, 'Illiquidity'].mean()
                features['illiquidity_change'] = post_illiq - pre_illiq

            # Check for NaN/Inf
            has_invalid = any(pd.isna(v) or np.isinf(v) for v in features.values() if isinstance(v, (int, float)))
            if has_invalid:
                logging.warning(f"Invalid values in Y features: {meeting['meeting_id']}")
                continue

            Y_data.append(features)
            final_meetings.append(meeting)

        except Exception as e:
            logging.error(f"Error processing Y for {meeting['meeting_id']}: {e}")
            continue

    logging.info(f"Successfully processed {len(Y_data)} meetings for Y features")

    Y_df = pd.DataFrame(Y_data)
    return Y_df, final_meetings

def main():
    logging.info("="*80)
    logging.info("Starting Dataset Construction - E Drive 4K+ Meetings")
    logging.info("="*80)

    # Step 1: Find all meetings
    all_meetings = find_all_meetings()

    if len(all_meetings) == 0:
        logging.error("No meetings found!")
        return

    # Step 2: Build X features
    X_df, valid_meetings = build_X_features(all_meetings)

    if len(X_df) == 0:
        logging.error("No valid X features!")
        return

    # Step 3: Build Y features
    Y_df, final_meetings = build_Y_features(valid_meetings)

    if len(Y_df) == 0:
        logging.error("No valid Y features!")
        return

    # Step 4: Align X and Y
    logging.info("Aligning X and Y datasets...")
    X_df = X_df.set_index('meeting_id')
    Y_df = Y_df.set_index('meeting_id')

    # Keep only meetings that exist in both
    common_meetings = X_df.index.intersection(Y_df.index)
    X_df = X_df.loc[common_meetings].reset_index()
    Y_df = Y_df.loc[common_meetings].reset_index()

    logging.info(f"Final aligned dataset size: {len(X_df)} meetings")

    # Step 5: Save datasets
    X_output = OUTPUT_PATH / "dataset_X.csv"
    Y_output = OUTPUT_PATH / "dataset_Y.csv"

    X_df.to_csv(X_output, index=False)
    Y_df.to_csv(Y_output, index=False)

    logging.info(f"Saved Dataset X to: {X_output}")
    logging.info(f"Saved Dataset Y to: {Y_output}")

    # Step 6: Generate summary
    summary_file = OUTPUT_PATH / "dataset_summary.txt"
    with open(summary_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("Dataset Construction Summary - E Drive 4K+ Meetings\n")
        f.write("="*80 + "\n\n")
        f.write(f"Total meetings scanned: {len(all_meetings)}\n")
        f.write(f"Meetings with valid X features: {len(valid_meetings)}\n")
        f.write(f"Meetings with valid Y features: {len(final_meetings)}\n")
        f.write(f"Final aligned dataset size: {len(X_df)}\n\n")

        f.write("Dataset X Shape: " + str(X_df.shape) + "\n")
        f.write("Dataset Y Shape: " + str(Y_df.shape) + "\n\n")

        f.write("Dataset X Columns:\n")
        f.write(str(list(X_df.columns)) + "\n\n")

        f.write("Dataset Y Columns:\n")
        f.write(str(list(Y_df.columns)) + "\n\n")

        f.write("Dataset X Summary Statistics:\n")
        f.write(str(X_df.describe()) + "\n\n")

        f.write("Dataset Y Summary Statistics:\n")
        f.write(str(Y_df.describe()) + "\n\n")

    logging.info(f"Saved summary to: {summary_file}")
    logging.info("="*80)
    logging.info("Dataset construction completed successfully!")
    logging.info("="*80)

if __name__ == "__main__":
    main()
