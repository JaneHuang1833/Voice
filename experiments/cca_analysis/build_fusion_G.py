#!/usr/bin/env python3
"""
Build fusion_G: 20 low-dim acoustic features + 8 original PCA components (28 dims).
Compare with fusion_D (low-dim + residual PCA).
"""

import pandas as pd
import os

BASE = "/home/ivyhuang/project/earningscall_full/experiment"
LOWDIM_PATH = f"{BASE}/0310_lowdim_PCA/dataset_lowdim_X.csv"
PCA_PATH    = f"{BASE}/0305_pca_returns_extended/dataset_X.csv"
Y_PATH      = f"{BASE}/0305_emotion_returns/dataset_Y.csv"
OUT_PATH    = f"{BASE}/0310_lowdim_PCA"

os.makedirs(OUT_PATH, exist_ok=True)

print("=" * 70)
print("Building fusion_G: Low-dim + Original PCA")
print("=" * 70)

lowdim_X = pd.read_csv(LOWDIM_PATH)
pca_X    = pd.read_csv(PCA_PATH)
Y_df     = pd.read_csv(Y_PATH)

print(f"Low-dim X: {lowdim_X.shape}")
print(f"PCA X:     {pca_X.shape}")
print(f"Y:         {Y_df.shape}")

# Merge
merged = lowdim_X.merge(pca_X, on="meeting_id")
print(f"Merged (lowdim+PCA): {merged.shape}")

# Drop NaN
before = len(merged)
merged = merged.dropna()
print(f"After dropping NaN: {len(merged)} (dropped {before - len(merged)})")

# Build fusion_G
lowdim_cols = [c for c in lowdim_X.columns if c != "meeting_id"]
pca_cols    = [c for c in pca_X.columns if c != "meeting_id"]

fusion_G = merged[["meeting_id"] + lowdim_cols + pca_cols].copy()
fusion_G.to_csv(f"{OUT_PATH}/fusion_G_dataset_X.csv", index=False)
print(f"\n✓ fusion_G: {fusion_G.shape[1]-1} features (20 low-dim + 8 original PCA)")
print(f"  Samples: {len(fusion_G)}")

# Verify Y alignment
Y_aligned = Y_df[Y_df["meeting_id"].isin(fusion_G["meeting_id"])]
print(f"  Y samples: {len(Y_aligned)}")

print("\n✓ Ready for CCA. Run:")
print(f"  python3 run_cca_fusion_G.py")
