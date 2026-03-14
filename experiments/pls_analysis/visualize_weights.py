#!/usr/bin/env python3
"""
Visualize sPCA weights for all experiments
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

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

# ── Create heatmap ─────────────────────────────────────────────────────────────
df_weights = pd.DataFrame(weights_dict).T
df_weights.columns = [f'pca_{i+1}' for i in range(df_weights.shape[1])]

# Plot
fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(df_weights, annot=True, fmt='.4f', cmap='RdBu_r', center=0,
            cbar_kws={'label': 'sPCA weight γ̂'}, ax=ax, linewidths=0.5)
ax.set_xlabel('PCA Component', fontsize=12)
ax.set_ylabel('Target Variable', fontsize=12)
ax.set_title('sPCA Weights Heatmap: 8 PCA Components × Target Variables', fontsize=14)

plt.tight_layout()
plt.savefig(DATA_DIR / "spca_weights_heatmap.png", dpi=300, bbox_inches='tight')
print(f"✓ Saved spca_weights_heatmap.png")
plt.close()

# ── Create bar plot for each target ────────────────────────────────────────────
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
axes = axes.flatten()

for i, target in enumerate(TARGETS):
    ax = axes[i]
    weights = df_weights.loc[target].values
    colors = ['red' if w < 0 else 'blue' for w in weights]

    ax.bar(range(1, 9), weights, color=colors, alpha=0.7)
    ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
    ax.set_xlabel('PCA Component')
    ax.set_ylabel('γ̂')
    ax.set_title(target, fontsize=10)
    ax.set_xticks(range(1, 9))
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(DATA_DIR / "spca_weights_barplots.png", dpi=300, bbox_inches='tight')
print(f"✓ Saved spca_weights_barplots.png")
plt.close()

# ── Summary statistics ─────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("sPCA Weights Summary")
print("=" * 70)

for target in TARGETS:
    weights = df_weights.loc[target].values
    print(f"\n{target}:")
    print(f"  Mean |γ̂|: {np.abs(weights).mean():.4f}")
    print(f"  Max |γ̂|:  {np.abs(weights).max():.4f} (pca_{np.argmax(np.abs(weights))+1})")
    print(f"  Min |γ̂|:  {np.abs(weights).min():.4f} (pca_{np.argmin(np.abs(weights))+1})")

print("\n" + "=" * 70)
