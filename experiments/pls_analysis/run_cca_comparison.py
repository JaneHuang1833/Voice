#!/usr/bin/env python3
"""
CCA Comparison for sPCA Alignment Experiments (0314_PCA_then_sPCA)

Compare:
  D (baseline): 8-dim PCA, no alignment
  E1-E8: Single-target sPCA alignment
  F: Multi-target sPCA alignment

For each experiment:
  - 5-fold cross-validation
  - n_components ∈ {1, 2, ..., 8}
  - Metrics: CV score, best R², best target
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.cross_decomposition import CCA
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import logging
import sys
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler('cca_comparison.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0314_PCA_then_sPCA")

# ── Experiment definitions ─────────────────────────────────────────────────────
EXPERIMENTS = {
    'D_baseline': 'dataset_X_pca.csv',
    'E1_return_T-20_T0': 'dataset_X_spca_return_T-20_T0.csv',
    'E2_return_intraday_T0': 'dataset_X_spca_return_intraday_T0.csv',
    'E3_overnight_gap_T0_T1': 'dataset_X_spca_overnight_gap_T0_T1.csv',
    'E4_return_T0_T1': 'dataset_X_spca_return_T0_T1.csv',
    'E5_return_T0_T5': 'dataset_X_spca_return_T0_T5.csv',
    'E6_return_T0_T20': 'dataset_X_spca_return_T0_T20.csv',
    'E7_volatility_post_5d': 'dataset_X_spca_volatility_post_5d.csv',
    'E8_volatility_change': 'dataset_X_spca_volatility_change.csv',
    'F_all_targets': 'dataset_X_spca_all.csv'
}


# ── CCA with cross-validation ─────────────────────────────────────────────────
def run_cca_cv(X: np.ndarray, Y: np.ndarray, n_components: int, n_folds: int = 5):
    """
    Run CCA with k-fold cross-validation.

    Returns:
        cv_scores: list of canonical correlations for each fold
        cv_mean: mean CV score
        cv_std: std CV score
    """
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    cv_scores = []

    for train_idx, val_idx in kf.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        Y_train, Y_val = Y[train_idx], Y[val_idx]

        # Standardize
        scaler_X = StandardScaler()
        scaler_Y = StandardScaler()
        X_train_std = scaler_X.fit_transform(X_train)
        Y_train_std = scaler_Y.fit_transform(Y_train)
        X_val_std = scaler_X.transform(X_val)
        Y_val_std = scaler_Y.transform(Y_val)

        # Fit CCA
        cca = CCA(n_components=n_components, max_iter=1000)
        cca.fit(X_train_std, Y_train_std)

        # Transform validation set
        X_c_val, Y_c_val = cca.transform(X_val_std, Y_val_std)

        # Compute canonical correlations
        corrs = []
        for i in range(n_components):
            corr = np.corrcoef(X_c_val[:, i], Y_c_val[:, i])[0, 1]
            corrs.append(corr)

        # Average correlation for this fold
        cv_scores.append(np.mean(corrs))

    return cv_scores, np.mean(cv_scores), np.std(cv_scores)


def run_cca_full(X: np.ndarray, Y: np.ndarray, n_components: int):
    """
    Run CCA on full dataset and compute metrics.

    Returns:
        avg_corr: average canonical correlation
        r2_dict: {y_col: R²} for each Y column
    """
    # Standardize
    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()
    X_std = scaler_X.fit_transform(X)
    Y_std = scaler_Y.fit_transform(Y)

    # Fit CCA
    cca = CCA(n_components=n_components, max_iter=1000)
    cca.fit(X_std, Y_std)

    # Transform
    X_c, Y_c = cca.transform(X_std, Y_std)

    # Canonical correlations
    corrs = []
    for i in range(n_components):
        corr = np.corrcoef(X_c[:, i], Y_c[:, i])[0, 1]
        corrs.append(corr)
    avg_corr = np.mean(corrs)

    # Predict Y from X_c
    Y_pred = Y_c @ cca.y_loadings_.T  # (T, n_y)

    # R² for each Y column
    r2_dict = {}
    for j in range(Y.shape[1]):
        r2 = r2_score(Y_std[:, j], Y_pred[:, j])
        r2_dict[j] = max(0, r2)  # clip negative R²

    return avg_corr, r2_dict


# ── Main comparison ────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 70)
    logger.info("CCA Comparison — Experiment 0314_PCA_then_sPCA")
    logger.info("=" * 70)

    # --- Load Y ---
    logger.info("\n[Step 1] Loading Y dataset")
    df_Y = pd.read_csv(DATA_DIR / "dataset_Y.csv")
    y_cols = [c for c in df_Y.columns if c != 'meeting_id']
    Y_mat = df_Y[y_cols].values
    logger.info(f"Y shape: {Y_mat.shape} ({len(y_cols)} targets)")

    # --- Run experiments ---
    logger.info("\n[Step 2] Running CCA for all experiments")
    results = []

    for exp_name, x_file in EXPERIMENTS.items():
        logger.info(f"\n  Experiment: {exp_name}")
        x_path = DATA_DIR / x_file

        if not x_path.exists():
            logger.warning(f"    File not found: {x_file}, skipping")
            continue

        # Load X
        df_X = pd.read_csv(x_path)
        X_mat = df_X.drop(columns=['meeting_id']).values
        logger.info(f"    X shape: {X_mat.shape}")

        # Verify alignment
        assert (df_X['meeting_id'].values == df_Y['meeting_id'].values).all(), \
            f"Meeting ID mismatch for {exp_name}!"

        # Run CCA for n_components = 1..8
        for n_comp in range(1, 9):
            logger.info(f"    n_components={n_comp}")

            # Cross-validation
            cv_scores, cv_mean, cv_std = run_cca_cv(X_mat, Y_mat, n_comp)
            logger.info(f"      CV: {cv_mean:.4f} ± {cv_std:.4f}")

            # Full dataset
            avg_corr, r2_dict = run_cca_full(X_mat, Y_mat, n_comp)
            logger.info(f"      Full avg corr: {avg_corr:.4f}")

            # Best R² target
            best_y_idx = max(r2_dict, key=r2_dict.get)
            best_r2 = r2_dict[best_y_idx]
            best_target = y_cols[best_y_idx]
            logger.info(f"      Best R²: {best_r2:.4f} ({best_target})")

            # Store results
            results.append({
                'experiment': exp_name,
                'n_components': n_comp,
                'cv_mean': cv_mean,
                'cv_std': cv_std,
                'full_avg_corr': avg_corr,
                'best_r2': best_r2,
                'best_target': best_target
            })

            # Store all R² values
            for j, target in enumerate(y_cols):
                results.append({
                    'experiment': exp_name,
                    'n_components': n_comp,
                    'target': target,
                    'r2': r2_dict[j]
                })

    # --- Save results ---
    logger.info("\n[Step 3] Saving results")
    df_results = pd.DataFrame(results)
    df_results.to_csv(DATA_DIR / "cca_comparison_results.csv", index=False)
    logger.info("✓ Saved cca_comparison_results.csv")

    # --- Generate summary ---
    logger.info("\n[Step 4] Generating summary")

    # Best model per experiment
    summary_rows = []
    for exp_name in EXPERIMENTS.keys():
        exp_data = df_results[
            (df_results['experiment'] == exp_name) &
            (df_results['cv_mean'].notna())
        ]
        if exp_data.empty:
            continue

        best_row = exp_data.loc[exp_data['cv_mean'].idxmax()]
        summary_rows.append({
            'experiment': exp_name,
            'best_n_comp': int(best_row['n_components']),
            'best_cv': best_row['cv_mean'],
            'best_r2': best_row['best_r2'],
            'best_target': best_row['best_target']
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(DATA_DIR / "cca_comparison_summary.csv", index=False)
    logger.info("✓ Saved cca_comparison_summary.csv")

    # --- Generate report ---
    logger.info("\n[Step 5] Generating markdown report")
    generate_report(df_results, df_summary, y_cols)

    logger.info("\n" + "=" * 70)
    logger.info("CCA comparison complete!")
    logger.info("=" * 70)


def generate_report(df_results, df_summary, y_cols):
    """Generate markdown report."""
    report_path = DATA_DIR / "cca_comparison_report.md"

    with open(report_path, 'w') as f:
        f.write("# sPCA Alignment CCA Comparison Report\n\n")
        f.write(f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**Total meetings**: {len(df_results[df_results['experiment'] == 'D_baseline']['cv_mean'].dropna())}\n\n")

        # Summary table
        f.write("## Experiment Summary\n\n")
        f.write("| Experiment | Best n_comp | Best CV | Best R² | Best target |\n")
        f.write("|------------|-------------|---------|---------|-------------|\n")
        for _, row in df_summary.iterrows():
            f.write(f"| {row['experiment']} | {row['best_n_comp']} | "
                   f"{row['best_cv']:.4f} | {row['best_r2']:.4f} | "
                   f"{row['best_target']} |\n")

        # CV scores by n_components for each experiment
        f.write("\n## CV Scores by n_components\n\n")
        for exp_name in EXPERIMENTS.keys():
            exp_data = df_results[
                (df_results['experiment'] == exp_name) &
                (df_results['cv_mean'].notna())
            ].sort_values('n_components')

            if exp_data.empty:
                continue

            f.write(f"### {exp_name}\n\n")
            f.write("| n_comp | CV mean | CV std | Full avg corr |\n")
            f.write("|--------|---------|--------|---------------|\n")
            for _, row in exp_data.iterrows():
                f.write(f"| {int(row['n_components'])} | {row['cv_mean']:.4f} | "
                       f"{row['cv_std']:.4f} | {row['full_avg_corr']:.4f} |\n")
            f.write("\n")

        # Top R² targets for best model of each experiment
        f.write("## Top 5 Predicted Targets (Best Model per Experiment)\n\n")
        for exp_name in EXPERIMENTS.keys():
            # Get best n_comp for this experiment
            best_row = df_summary[df_summary['experiment'] == exp_name]
            if best_row.empty:
                continue
            best_n_comp = int(best_row.iloc[0]['best_n_comp'])

            # Get R² for all targets at best n_comp
            target_data = df_results[
                (df_results['experiment'] == exp_name) &
                (df_results['n_components'] == best_n_comp) &
                (df_results['target'].notna())
            ].sort_values('r2', ascending=False).head(5)

            if target_data.empty:
                continue

            f.write(f"### {exp_name} (n_comp={best_n_comp})\n\n")
            f.write("| Target | R² |\n")
            f.write("|--------|----||\n")
            for _, row in target_data.iterrows():
                f.write(f"| {row['target']} | {row['r2']:.4f} |\n")
            f.write("\n")

    logger.info(f"✓ Saved {report_path}")


if __name__ == "__main__":
    main()
