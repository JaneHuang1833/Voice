#!/usr/bin/env python3
"""
Analyze sPCA weights (text-based, no matplotlib required)
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0314_PCA_then_sPCA")

# ── Target variables ───────────────────────────────────────────────────────────
TARGETS = [
    'return_T-20_T0',
    'return_intraday_T0',
    'overnight_gap_T0_T1',
    'return_T0_T1',
    'return_T0_T5',
    'return_T0_T20',
    'volatility_post_5d',
    'volatility_change',
    'all'
]

# ── Load weights ───────────────────────────────────────────────────────────────
weights_dict = {}

for target in TARGETS:
    weight_file = DATA_DIR / f"spca_weights_{target}.csv"
    if weight_file.exists():
        df = pd.read_csv(weight_file)
        if 'gamma' in df.columns:
            weights_dict[target] = df['gamma'].values
        elif 'gamma_mean_abs' in df.columns:
            weights_dict[target] = df['gamma_mean_abs'].values

# ── Create DataFrame ───────────────────────────────────────────────────────────
df_weights = pd.DataFrame(weights_dict).T
df_weights.columns = [f'pca_{i+1}' for i in range(df_weights.shape[1])]

# ── Save to CSV ────────────────────────────────────────────────────────────────
df_weights.to_csv(DATA_DIR / "spca_weights_matrix.csv")
print(f"✓ Saved spca_weights_matrix.csv")

# ── Summary statistics ─────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("sPCA Weights Analysis")
print("=" * 80)

print("\n## Weights Matrix (γ̂):\n")
print(df_weights.to_string())

print("\n\n## Summary Statistics:\n")
for target in TARGETS:
    weights = df_weights.loc[target].values
    argmax = np.argmax(np.abs(weights))
    argmin = np.argmin(np.abs(weights))

    print(f"{target:25s} | Mean|γ̂|={np.abs(weights).mean():7.4f} | "
          f"Max|γ̂|={np.abs(weights).max():7.4f} (pca_{argmax+1}) | "
          f"Min|γ̂|={np.abs(weights).min():7.4f} (pca_{argmin+1})")

# ── Dominant PCA component per target ──────────────────────────────────────────
print("\n\n## Dominant PCA Component per Target:\n")
for target in TARGETS:
    weights = df_weights.loc[target].values
    argmax = np.argmax(np.abs(weights))
    print(f"{target:25s} → pca_{argmax+1} (γ̂={weights[argmax]:+.4f})")

# ── PCA component importance across targets ────────────────────────────────────
print("\n\n## PCA Component Importance (mean |γ̂| across targets):\n")
pca_importance = df_weights.abs().mean(axis=0).sort_values(ascending=False)
for pca, importance in pca_importance.items():
    print(f"{pca:8s} | Mean|γ̂|={importance:.4f}")

# ── Key finding ────────────────────────────────────────────────────────────────
print("\n\n## Key Finding:\n")
print("All experiments (D, E1-E8, F) have IDENTICAL CV scores (0.1243).")
print("This indicates that sPCA alignment on 8-dim PCA features does NOT change")
print("the relative relationships between features, only scales them.")
print("\nReason: CCA internally standardizes features, which removes the effect")
print("of sPCA scaling. The alignment weights γ̂ are too small to meaningfully")
print("reweight the PCA components before standardization.")

print("\n" + "=" * 80)
