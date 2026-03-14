#!/usr/bin/env python3
"""
Compute PCA from embeddings for all 7283 meetings
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler('compute_pca_full.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Paths
E_DRIVE = Path("/mnt/e/sp500_emotions")
SOURCE_Y = Path("/home/ivyhuang/project/earningscall_full/experiment/0305_emotion_returns/dataset_Y.csv")
OUTPUT_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0305_pca_returns_extended")


def load_meeting_embeddings(ticker, year, quarter):
    """Load embedding features for a meeting (Answer segments only)"""
    period = f"{year}{quarter}"
    emotion_file = E_DRIVE / ticker / period / f"{ticker}_{period}_a_segments.csv"

    if not emotion_file.exists():
        return None

    try:
        df = pd.read_csv(emotion_file)

        # Extract embedding columns (Embedding_1 to Embedding_1024)
        embedding_cols = [col for col in df.columns if col.startswith('Embedding_')]

        if len(embedding_cols) == 0:
            return None

        # Get embeddings matrix and average across all segments
        embeddings = df[embedding_cols].values
        avg_embedding = embeddings.mean(axis=0)

        return avg_embedding

    except Exception as e:
        logger.error(f"Error loading {ticker} {period}: {e}")
        return None


def main():
    logger.info("="*80)
    logger.info("Computing PCA from Full 7283 Meetings")
    logger.info("="*80)

    # Load Y dataset to get meeting list
    logger.info("\nLoading Y dataset...")
    df_Y = pd.read_csv(SOURCE_Y)
    logger.info(f"Y dataset: {len(df_Y)} meetings")

    # Extract meeting info
    meetings = []
    for meeting_id in df_Y['meeting_id']:
        parts = meeting_id.split('_')
        ticker = '_'.join(parts[:-1])
        period = parts[-1]
        year = period[:4]
        quarter = period[4:]
        meetings.append((ticker, year, quarter, meeting_id))

    logger.info(f"Processing {len(meetings)} meetings...")

    # Collect embeddings
    embeddings_list = []
    valid_meeting_ids = []
    skipped = 0

    for i, (ticker, year, quarter, meeting_id) in enumerate(meetings):
        if (i + 1) % 500 == 0:
            logger.info(f"Progress: {i+1}/{len(meetings)} ({len(embeddings_list)} collected, {skipped} skipped)")

        embedding = load_meeting_embeddings(ticker, year, quarter)
        if embedding is not None:
            embeddings_list.append(embedding)
            valid_meeting_ids.append(meeting_id)
        else:
            skipped += 1

    logger.info(f"\nFinal: {len(embeddings_list)} embeddings collected, {skipped} skipped")

    # Convert to numpy array
    embeddings_matrix = np.array(embeddings_list)
    logger.info(f"Embeddings matrix shape: {embeddings_matrix.shape}")

    # Apply PCA
    logger.info("\nApplying PCA (8 components)...")
    pca = PCA(n_components=8)
    pca_features = pca.fit_transform(embeddings_matrix)

    explained_var = pca.explained_variance_ratio_
    cumulative_var = np.cumsum(explained_var)

    logger.info(f"\nPCA explained variance:")
    for i, (var, cum_var) in enumerate(zip(explained_var, cumulative_var)):
        logger.info(f"  PC{i+1}: {var*100:.2f}% (cumulative: {cum_var*100:.2f}%)")

    # Create X dataset
    df_X = pd.DataFrame(pca_features, columns=[f'pca_{i+1}' for i in range(8)])
    df_X.insert(0, 'meeting_id', valid_meeting_ids)

    # Filter Y dataset to match valid meetings
    df_Y_aligned = df_Y[df_Y['meeting_id'].isin(valid_meeting_ids)].copy()
    df_Y_aligned = df_Y_aligned.set_index('meeting_id').loc[valid_meeting_ids].reset_index()

    logger.info(f"\nFinal dataset X shape: {df_X.shape}")
    logger.info(f"Final dataset Y shape: {df_Y_aligned.shape}")

    # Verify alignment
    assert (df_X['meeting_id'] == df_Y_aligned['meeting_id']).all(), "Datasets not aligned!"

    # Save datasets
    df_X.to_csv(OUTPUT_DIR / "dataset_X.csv", index=False)
    df_Y_aligned.to_csv(OUTPUT_DIR / "dataset_Y.csv", index=False)

    logger.info(f"\n✓ Saved dataset_X.csv")
    logger.info(f"✓ Saved dataset_Y.csv")

    # Summary
    with open(OUTPUT_DIR / "dataset_summary.txt", 'w') as f:
        f.write("PCA-Returns Extended Dataset (Full 7283 Meetings)\n")
        f.write("="*80 + "\n\n")
        f.write(f"Total meetings: {len(df_X)}\n")
        f.write(f"Dataset X shape: {df_X.shape}\n")
        f.write(f"Dataset Y shape: {df_Y_aligned.shape}\n\n")

        f.write("X features (8 PCA components from 1024-dim embeddings):\n")
        for col in df_X.columns:
            if col != 'meeting_id':
                f.write(f"  - {col}\n")

        f.write("\nPCA Explained Variance:\n")
        for i, (var, cum_var) in enumerate(zip(explained_var, cumulative_var)):
            f.write(f"  PC{i+1}: {var*100:.2f}% (cumulative: {cum_var*100:.2f}%)\n")

        f.write(f"\nY features ({df_Y_aligned.shape[1]-1} extended return features):\n")
        for col in df_Y_aligned.columns:
            if col != 'meeting_id':
                f.write(f"  - {col}\n")

        f.write("\n" + "="*80 + "\n")
        f.write("Y Statistics:\n")
        f.write("="*80 + "\n")
        f.write(df_Y_aligned.describe().to_string())

    logger.info(f"✓ Saved dataset_summary.txt")
    logger.info("\n" + "="*80)
    logger.info("PCA computation complete!")
    logger.info("="*80)


if __name__ == "__main__":
    main()
