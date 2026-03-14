#!/usr/bin/env python3
"""
PLS Experiment: 8 PCA components → Market Reactions

1. PLS1: Single-target PLS for each Y variable (21 experiments)
2. PLS2: Multi-target PLS for all Y variables together
3. 5-fold CV, n_components ∈ {1..8}
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import logging
import sys

DATA_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0305_pca_returns_extended")
OUTPUT_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0314_PLS")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler(OUTPUT_DIR / 'pls_experiment.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def run_cv_pls1(X, y, n_components, n_folds=5):
    """Single-target PLS with CV. Returns mean R² across folds."""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    scores = []
    for tr, va in kf.split(X):
        pls = PLSRegression(n_components=n_components, scale=True)
        pls.fit(X[tr], y[tr])
        y_pred = pls.predict(X[va]).ravel()
        scores.append(r2_score(y[va], y_pred))
    return np.mean(scores), np.std(scores)


def run_cv_pls2(X, Y, n_components, n_folds=5):
    """Multi-target PLS with CV. Returns overall R² and per-target R²."""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    overall_scores = []
    per_target = {j: [] for j in range(Y.shape[1])}

    for tr, va in kf.split(X):
        pls = PLSRegression(n_components=n_components, scale=True)
        pls.fit(X[tr], Y[tr])
        Y_pred = pls.predict(X[va])
        overall_scores.append(r2_score(Y[va], Y_pred, multioutput='variance_weighted'))
        for j in range(Y.shape[1]):
            per_target[j].append(r2_score(Y[va][:, j], Y_pred[:, j]))

    return np.mean(overall_scores), {j: np.mean(v) for j, v in per_target.items()}


def main():
    logger.info("=" * 70)
    logger.info("PLS Experiment: 8 PCA → Market Reactions")
    logger.info("=" * 70)

    # Load data
    df_X = pd.read_csv(DATA_DIR / "dataset_X.csv")
    df_Y = pd.read_csv(DATA_DIR / "dataset_Y.csv")

    X = df_X.drop(columns=['meeting_id']).values
    Y = df_Y.drop(columns=['meeting_id']).values
    y_cols = [c for c in df_Y.columns if c != 'meeting_id']

    logger.info(f"X: {X.shape}, Y: {Y.shape} ({len(y_cols)} targets)")

    # ── Part 1: PLS1 (single-target) ──────────────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("Part 1: PLS1 — Single-target PLS for each Y variable")
    logger.info("=" * 70)

    pls1_results = []

    for j, target in enumerate(y_cols):
        y = Y[:, j]
        best_cv, best_n, best_std = -999, 0, 0

        for n_comp in range(1, 9):
            cv_mean, cv_std = run_cv_pls1(X, y, n_comp)
            pls1_results.append({
                'target': target,
                'n_components': n_comp,
                'cv_r2_mean': cv_mean,
                'cv_r2_std': cv_std
            })
            if cv_mean > best_cv:
                best_cv, best_n, best_std = cv_mean, n_comp, cv_std

        logger.info(f"  {target:30s} | best n={best_n} | CV R²={best_cv:+.4f} ± {best_std:.4f}")

    df_pls1 = pd.DataFrame(pls1_results)
    df_pls1.to_csv(OUTPUT_DIR / "pls1_single_target_results.csv", index=False)

    # ── Part 2: PLS2 (multi-target) ──────────────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("Part 2: PLS2 — Multi-target PLS (all Y together)")
    logger.info("=" * 70)

    pls2_results = []

    for n_comp in range(1, 9):
        overall_r2, per_target_r2 = run_cv_pls2(X, Y, n_comp)

        row = {'n_components': n_comp, 'overall_cv_r2': overall_r2}
        for j, target in enumerate(y_cols):
            row[target] = per_target_r2[j]
        pls2_results.append(row)

        # Top 3 targets
        sorted_targets = sorted(per_target_r2.items(), key=lambda x: x[1], reverse=True)
        top3 = [(y_cols[idx], r2) for idx, r2 in sorted_targets[:3]]
        logger.info(f"  n={n_comp} | overall={overall_r2:+.4f} | "
                    f"top: {top3[0][0]}={top3[0][1]:+.4f}, "
                    f"{top3[1][0]}={top3[1][1]:+.4f}, "
                    f"{top3[2][0]}={top3[2][1]:+.4f}")

    df_pls2 = pd.DataFrame(pls2_results)
    df_pls2.to_csv(OUTPUT_DIR / "pls2_multi_target_results.csv", index=False)

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("Summary: Best PLS1 per target (sorted by CV R²)")
    logger.info("=" * 70)

    summary = []
    for target in y_cols:
        sub = df_pls1[df_pls1['target'] == target]
        best = sub.loc[sub['cv_r2_mean'].idxmax()]
        summary.append({
            'target': target,
            'best_n_comp': int(best['n_components']),
            'cv_r2': best['cv_r2_mean'],
            'cv_r2_std': best['cv_r2_std']
        })

    df_summary = pd.DataFrame(summary).sort_values('cv_r2', ascending=False)
    df_summary.to_csv(OUTPUT_DIR / "pls1_summary.csv", index=False)

    for _, row in df_summary.iterrows():
        logger.info(f"  {row['target']:30s} | n={int(row['best_n_comp'])} | "
                    f"CV R²={row['cv_r2']:+.4f} ± {row['cv_r2_std']:.4f}")

    # PLS2 best
    best_pls2 = df_pls2.loc[df_pls2['overall_cv_r2'].idxmax()]
    logger.info(f"\nPLS2 best: n={int(best_pls2['n_components'])} | "
                f"overall CV R²={best_pls2['overall_cv_r2']:+.4f}")

    logger.info("\n" + "=" * 70)
    logger.info("Done. Results saved to 0314_PCA_then_sPCA/")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
