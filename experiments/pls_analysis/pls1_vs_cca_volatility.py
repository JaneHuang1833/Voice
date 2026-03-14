#!/usr/bin/env python3
"""
PLS1: 8 PCA → volatility_post_5d, n_components=1..8, 5-fold CV
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

DATA_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0305_pca_returns_extended")

df_X = pd.read_csv(DATA_DIR / "dataset_X.csv")
df_Y = pd.read_csv(DATA_DIR / "dataset_Y.csv")

X = df_X.drop(columns=['meeting_id']).values
y_cols = [c for c in df_Y.columns if c != 'meeting_id']
y_vol = df_Y['volatility_post_5d'].values

print(f"X: {X.shape}, y: {y_vol.shape}")

kf = KFold(n_splits=5, shuffle=True, random_state=42)

print("\nPLS1: 8 PCA → volatility_post_5d")
print("-" * 50)

for n_comp in range(1, 9):
    cv_r2 = []
    for tr, va in kf.split(X):
        pls = PLSRegression(n_components=n_comp, scale=True)
        pls.fit(X[tr], y_vol[tr])
        cv_r2.append(r2_score(y_vol[va], pls.predict(X[va]).ravel()))
    print(f"  n={n_comp}: CV R² = {np.mean(cv_r2):+.4f} ± {np.std(cv_r2):.4f}")

print("\n" + "=" * 50)
print("CCA (from 0305 experiment, all 21 Y targets):")
print("  n=1: volatility_post_5d R² = 0.0165")
print("=" * 50)
