#!/usr/bin/env python3
"""
sPCA Alignment on PCA Features (Experiment 0314_PCA_then_sPCA)

Algorithm:
  1. Load 8-dim PCA features from 0305 experiment (already contains max info)
  2. For each target variable, compute sPCA weights γ̂ (8 coefficients)
     - OLS: y = β₀ + γ_i · X_pca_i for i=1..8
     - γ̂_i = cov(X_pca_i, y) / var(X_pca_i)
  3. Align: W = X_pca · diag(γ̂)
  4. Save aligned features for CCA

Experiments:
  D (baseline): 8-dim PCA, no alignment (reference from 0305)
  E1-E8: Single-target alignment for 8 key market variables
  F: Multi-target alignment (mean |γ̂| across all Y columns)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys

# Optional visualization imports
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler('build_spca_aligned.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
SOURCE_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0305_pca_returns_extended")
OUTPUT_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0314_PCA_then_sPCA")

# ── Target variables for single-target experiments ────────────────────────────
SINGLE_TARGETS = [
    'return_T-20_T0',
    'return_intraday_T0',
    'overnight_gap_T0_T1',
    'return_T0_T1',
    'return_T0_T5',
    'return_T0_T20',
    'volatility_post_5d',
    'volatility_change'
]


# ── Helper: compute sPCA weights ──────────────────────────────────────────────
def compute_spca_weights_single(X_pca: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Compute sPCA weights via OLS (no standardization).

    X_pca: (T, 8), raw PCA features
    y: (T,), target variable
    Returns: γ̂ (8,)

    Formula: γ̂_i = cov(X_pca_i, y) / var(X_pca_i)
    """
    n_features = X_pca.shape[1]
    gamma = np.zeros(n_features)

    for i in range(n_features):
        X_i = X_pca[:, i]
        var_x = np.var(X_i, ddof=1)
        if var_x > 1e-10:
            gamma[i] = np.cov(X_i, y)[0, 1] / var_x
        else:
            gamma[i] = 0.0

    return gamma


def compute_spca_weights_all_y(X_pca: np.ndarray, Y_mat: np.ndarray) -> np.ndarray:
    """
    Compute mean |γ̂| across all Y columns.

    X_pca: (T, 8)
    Y_mat: (T, n_y)
    Returns: γ̂_mean (8,)
    """
    n_y = Y_mat.shape[1]
    gammas = []

    for j in range(n_y):
        gamma_j = compute_spca_weights_single(X_pca, Y_mat[:, j])
        gammas.append(np.abs(gamma_j))

    gamma_mean = np.mean(gammas, axis=0)
    return gamma_mean


# ── Helper: apply sPCA alignment ──────────────────────────────────────────────
def apply_spca_alignment(X_pca: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """
    W = X_pca · diag(γ̂)

    X_pca: (T, 8)
    gamma: (8,)
    Returns: W (T, 8)
    """
    return X_pca * gamma[np.newaxis, :]


# ── Visualization: weight heatmap ─────────────────────────────────────────────
def plot_weights_heatmap(weights_dict: dict, output_path: Path):
    """
    Plot heatmap of sPCA weights for all experiments.

    weights_dict: {exp_name: gamma (8,)}
    """
    if not HAS_MATPLOTLIB:
        logger.warning("matplotlib not available, skipping visualization")
        return

    # Convert to DataFrame
    df = pd.DataFrame(weights_dict).T
    df.columns = [f'pca_{i+1}' for i in range(df.shape[1])]

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df, annot=True, fmt='.4f', cmap='RdBu_r', center=0,
                cbar_kws={'label': 'sPCA weight γ̂'}, ax=ax)
    ax.set_xlabel('PCA Component')
    ax.set_ylabel('Target Variable')
    ax.set_title('sPCA Weights Heatmap (8 PCA components × Target variables)')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"✓ Saved weights heatmap: {output_path}")
    plt.close()


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 70)
    logger.info("sPCA Alignment on PCA Features — Experiment 0314_PCA_then_sPCA")
    logger.info("=" * 70)

    # --- Load data ---
    logger.info(f"\n[Step 1] Loading data from {SOURCE_DIR}")
    df_X = pd.read_csv(SOURCE_DIR / "dataset_X.csv")
    df_Y = pd.read_csv(SOURCE_DIR / "dataset_Y.csv")

    logger.info(f"X shape: {df_X.shape} (meeting_id + 8 PCA)")
    logger.info(f"Y shape: {df_Y.shape} (meeting_id + {df_Y.shape[1]-1} targets)")

    # Verify alignment
    assert (df_X['meeting_id'].values == df_Y['meeting_id'].values).all(), \
        "X and Y meeting_id mismatch!"

    # Copy to output dir
    df_X.to_csv(OUTPUT_DIR / "dataset_X_pca.csv", index=False)
    df_Y.to_csv(OUTPUT_DIR / "dataset_Y.csv", index=False)
    logger.info("✓ Copied dataset_X_pca.csv and dataset_Y.csv")

    # Extract arrays
    meeting_ids = df_X['meeting_id'].values
    X_pca = df_X.drop(columns=['meeting_id']).values  # (T, 8)
    Y_mat = df_Y.drop(columns=['meeting_id']).values  # (T, n_y)
    y_cols = [c for c in df_Y.columns if c != 'meeting_id']

    logger.info(f"X_pca: {X_pca.shape}, Y_mat: {Y_mat.shape}")

    # --- Single-target experiments (E1-E8) ---
    logger.info(f"\n[Step 2] Single-target sPCA alignment (E1-E8)")
    weights_dict = {}

    for target in SINGLE_TARGETS:
        if target not in y_cols:
            logger.warning(f"Target '{target}' not found in Y, skipping")
            continue

        logger.info(f"\n  Processing: {target}")

        # Get target column
        y_idx = y_cols.index(target)
        y = Y_mat[:, y_idx]

        # Compute weights
        gamma = compute_spca_weights_single(X_pca, y)
        logger.info(f"    γ̂ stats: mean={np.abs(gamma).mean():.4f}, "
                   f"max={np.abs(gamma).max():.4f}, "
                   f"argmax=pca_{np.argmax(np.abs(gamma))+1}")

        # Save weights
        weight_file = OUTPUT_DIR / f"spca_weights_{target}.csv"
        pd.DataFrame({
            'pca_component': [f'pca_{i+1}' for i in range(len(gamma))],
            'gamma': gamma
        }).to_csv(weight_file, index=False)
        logger.info(f"    ✓ Saved {weight_file.name}")

        # Apply alignment
        W = apply_spca_alignment(X_pca, gamma)

        # Save aligned features
        df_W = pd.DataFrame(W, columns=[f'spca_{i+1}' for i in range(W.shape[1])])
        df_W.insert(0, 'meeting_id', meeting_ids)
        aligned_file = OUTPUT_DIR / f"dataset_X_spca_{target}.csv"
        df_W.to_csv(aligned_file, index=False)
        logger.info(f"    ✓ Saved {aligned_file.name}")

        # Store for visualization
        weights_dict[target] = gamma

    # --- Multi-target experiment (F) ---
    logger.info(f"\n[Step 3] Multi-target sPCA alignment (F)")
    gamma_all = compute_spca_weights_all_y(X_pca, Y_mat)
    logger.info(f"  γ̂_mean stats: mean={gamma_all.mean():.4f}, "
               f"max={gamma_all.max():.4f}, "
               f"argmax=pca_{np.argmax(gamma_all)+1}")

    # Save weights
    weight_file = OUTPUT_DIR / "spca_weights_all.csv"
    pd.DataFrame({
        'pca_component': [f'pca_{i+1}' for i in range(len(gamma_all))],
        'gamma_mean_abs': gamma_all
    }).to_csv(weight_file, index=False)
    logger.info(f"  ✓ Saved {weight_file.name}")

    # Apply alignment
    W_all = apply_spca_alignment(X_pca, gamma_all)

    # Save aligned features
    df_W_all = pd.DataFrame(W_all, columns=[f'spca_{i+1}' for i in range(W_all.shape[1])])
    df_W_all.insert(0, 'meeting_id', meeting_ids)
    aligned_file = OUTPUT_DIR / "dataset_X_spca_all.csv"
    df_W_all.to_csv(aligned_file, index=False)
    logger.info(f"  ✓ Saved {aligned_file.name}")

    # Store for visualization
    weights_dict['all_targets'] = gamma_all

    # --- Visualization ---
    logger.info(f"\n[Step 4] Generating weight visualizations")
    plot_weights_heatmap(weights_dict, OUTPUT_DIR / "spca_weights_heatmap.png")

    # --- Summary ---
    logger.info("\n" + "=" * 70)
    logger.info("Build complete. Output files:")
    logger.info(f"  dataset_X_pca.csv — {df_X.shape[0]} meetings × 8 PCA (baseline)")
    logger.info(f"  dataset_Y.csv — {df_Y.shape[0]} meetings × {len(y_cols)} targets")
    logger.info(f"  dataset_X_spca_{{target}}.csv — {len(SINGLE_TARGETS)} files (E1-E8)")
    logger.info(f"  dataset_X_spca_all.csv — multi-target alignment (F)")
    logger.info(f"  spca_weights_{{target}}.csv — {len(SINGLE_TARGETS)+1} weight files")
    logger.info(f"  spca_weights_heatmap.png — visualization")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
