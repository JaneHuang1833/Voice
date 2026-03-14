#!/usr/bin/env python3
"""
Build low-dim acoustic feature dataset from aaa_sp500 files.
For each meeting in PCA dataset_X.csv, read the *_a_dataset.csv file,
compute mean and std for 10 acoustic features (excluding run_test_z features).
Output: dataset_lowdim_X.csv (N rows × 21 cols: meeting_id + 20 features)
"""

import os
import pandas as pd
import numpy as np
import glob

LOWDIM_ROOT = "/mnt/d/JaneHuang/voice/aaa_sp500"
PCA_PATH = "/home/ivyhuang/project/earningscall_full/experiment/0305_pca_returns_extended/dataset_X.csv"
OUT_PATH = "/home/ivyhuang/project/earningscall_full/experiment/0310_lowdim_PCA"

KEEP_FEATURES = [
    "zero_crossings_rate", "frame_energy", "acf", "word_counts",
    "vowel_counts", "complex_word_counts", "spectral_centroids",
    "loudness", "sharpness", "mfcc"
]

os.makedirs(OUT_PATH, exist_ok=True)

pca_df = pd.read_csv(PCA_PATH)
meeting_ids = pca_df["meeting_id"].tolist()
print(f"Total meetings to process: {len(meeting_ids)}")


def parse_meeting_id(mid):
    """A_2021Q1 -> (ticker='A', year='2021', quarter='Q1')"""
    parts = mid.rsplit("_", 1)
    ticker = parts[0]
    yq = parts[1]          # e.g. '2021Q1'
    year = yq[:4]
    quarter = yq[4:]       # e.g. 'Q1'
    return ticker, year, quarter


def find_a_dataset(ticker, year, quarter):
    """Return path to *_a_dataset.csv or None if not found."""
    folder = os.path.join(LOWDIM_ROOT, ticker, f"{year}{quarter}")
    pattern = os.path.join(folder, f"*_a_dataset.csv")
    matches = glob.glob(pattern)
    return matches[0] if matches else None


rows = []
missing = 0
missing_ids = []

for mid in meeting_ids:
    ticker, year, quarter = parse_meeting_id(mid)
    fpath = find_a_dataset(ticker, year, quarter)

    if fpath is None:
        missing += 1
        missing_ids.append(mid)
        continue

    try:
        df = pd.read_csv(fpath)
        # Keep only the 10 features that exist in the file
        available = [f for f in KEEP_FEATURES if f in df.columns]
        if len(available) == 0:
            missing += 1
            missing_ids.append(mid)
            continue

        row = {"meeting_id": mid}
        for feat in KEEP_FEATURES:
            if feat in df.columns:
                vals = df[feat].dropna()
                row[f"{feat}_mean"] = vals.mean()
                row[f"{feat}_std"] = vals.std()
            else:
                row[f"{feat}_mean"] = np.nan
                row[f"{feat}_std"] = np.nan
        rows.append(row)

    except Exception as e:
        missing += 1
        missing_ids.append(mid)
        print(f"  Error reading {mid}: {e}")

print(f"\nProcessed: {len(rows)}/{len(meeting_ids)}")
print(f"Missing/skipped: {missing}")

out_df = pd.DataFrame(rows)
out_path = f"{OUT_PATH}/dataset_lowdim_X.csv"
out_df.to_csv(out_path, index=False)
print(f"✓ Saved {out_df.shape} to {out_path}")

if missing_ids:
    miss_df = pd.DataFrame({"meeting_id": missing_ids})
    miss_df.to_csv(f"{OUT_PATH}/missing_lowdim.csv", index=False)
    print(f"✓ Missing IDs saved to missing_lowdim.csv")
