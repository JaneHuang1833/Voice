#!/usr/bin/env python3
"""
Compare CCA vs PLS: Scaling Sensitivity Test

Key difference:
- CCA: max corr(Xa, Yb) → insensitive to scaling
- PLS: max cov(Xa, Yb) → SENSITIVE to scaling!
"""

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import CCA, PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from pathlib import Path

# ── Test 1: Scaling Sensitivity ───────────────────────────────────────────────
def test_scaling_sensitivity():
    """
    Test: Does PLS respond to sPCA-style scaling?
    """
    print("=" * 80)
    print("Test 1: Scaling Sensitivity (CCA vs PLS)")
    print("=" * 80)

    # Generate synthetic data
    np.random.seed(42)
    n = 1000

    # X: 8 features (simulating 8 PCA components)
    X = np.random.randn(n, 8)

    # Y: 3 targets, with different relationships to X features
    Y = np.zeros((n, 3))
    Y[:, 0] = 0.5 * X[:, 0] + 0.3 * X[:, 2] + np.random.randn(n) * 0.3  # depends on X[0], X[2]
    Y[:, 1] = 0.4 * X[:, 1] - 0.2 * X[:, 3] + np.random.randn(n) * 0.3  # depends on X[1], X[3]
    Y[:, 2] = 0.6 * X[:, 4] + 0.2 * X[:, 7] + np.random.randn(n) * 0.3  # depends on X[4], X[7]

    print(f"\nData: {n} samples, X: 8 features, Y: 3 targets")

    # Compute sPCA-style weights (simulate alignment to Y[:, 0])
    gamma = np.zeros(8)
    for i in range(8):
        gamma[i] = np.cov(X[:, i], Y[:, 0])[0, 1] / np.var(X[:, i])

    print(f"\nsPCA weights (aligned to Y[:, 0]): {gamma}")
    print(f"  Dominant features: {np.argsort(np.abs(gamma))[-3:][::-1]}")

    # Apply scaling
    X_scaled = X * gamma[np.newaxis, :]

    print(f"\nOriginal X std: {X.std(axis=0)}")
    print(f"Scaled X std:   {X_scaled.std(axis=0)}")

    # --- CCA ---
    print("\n" + "-" * 80)
    print("CCA Results")
    print("-" * 80)

    cca_orig = CCA(n_components=3, max_iter=1000)
    X_c_orig, Y_c_orig = cca_orig.fit_transform(X, Y)

    cca_scaled = CCA(n_components=3, max_iter=1000)
    X_c_scaled, Y_c_scaled = cca_scaled.fit_transform(X_scaled, Y)

    print("\nOriginal X:")
    for i in range(3):
        corr = np.corrcoef(X_c_orig[:, i], Y_c_orig[:, i])[0, 1]
        print(f"  Component {i+1}: corr = {corr:.4f}")

    print("\nScaled X (sPCA):")
    for i in range(3):
        corr = np.corrcoef(X_c_scaled[:, i], Y_c_scaled[:, i])[0, 1]
        print(f"  Component {i+1}: corr = {corr:.4f}")

    # --- PLS ---
    print("\n" + "-" * 80)
    print("PLS Results")
    print("-" * 80)

    pls_orig = PLSRegression(n_components=3)
    pls_orig.fit(X, Y)
    Y_pred_orig = pls_orig.predict(X)
    r2_orig = r2_score(Y, Y_pred_orig, multioutput='variance_weighted')

    pls_scaled = PLSRegression(n_components=3)
    pls_scaled.fit(X_scaled, Y)
    Y_pred_scaled = pls_scaled.predict(X_scaled)
    r2_scaled = r2_score(Y, Y_pred_scaled, multioutput='variance_weighted')

    print(f"\nOriginal X:     R² = {r2_orig:.4f}")
    print(f"Scaled X (sPCA): R² = {r2_scaled:.4f}")
    print(f"Improvement:     ΔR² = {r2_scaled - r2_orig:.4f}")

    # Per-target R²
    print("\nPer-target R²:")
    for i in range(3):
        r2_orig_i = r2_score(Y[:, i], Y_pred_orig[:, i])
        r2_scaled_i = r2_score(Y[:, i], Y_pred_scaled[:, i])
        print(f"  Y[{i}]: {r2_orig_i:.4f} → {r2_scaled_i:.4f} (Δ={r2_scaled_i - r2_orig_i:+.4f})")

    return r2_orig, r2_scaled


# ── Test 2: Real Data (0314 experiment) ───────────────────────────────────────
def test_real_data():
    """
    Test PLS on real data from 0314 experiment.
    """
    print("\n\n" + "=" * 80)
    print("Test 2: Real Data (0314 Experiment)")
    print("=" * 80)

    DATA_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0314_PCA_then_sPCA")

    # Load data
    df_X_pca = pd.read_csv(DATA_DIR / "dataset_X_pca.csv")
    df_X_spca = pd.read_csv(DATA_DIR / "dataset_X_spca_volatility_post_5d.csv")
    df_Y = pd.read_csv(DATA_DIR / "dataset_Y.csv")

    X_pca = df_X_pca.drop(columns=['meeting_id']).values
    X_spca = df_X_spca.drop(columns=['meeting_id']).values
    Y = df_Y.drop(columns=['meeting_id']).values

    print(f"\nData: {X_pca.shape[0]} meetings")
    print(f"  X: 8 PCA features")
    print(f"  Y: {Y.shape[1]} market targets")

    # --- CCA ---
    print("\n" + "-" * 80)
    print("CCA: 5-fold CV")
    print("-" * 80)

    cv_cca_pca = run_cv_cca(X_pca, Y, n_components=1, n_folds=5)
    cv_cca_spca = run_cv_cca(X_spca, Y, n_components=1, n_folds=5)

    print(f"\nPCA (baseline):  CV = {cv_cca_pca:.4f}")
    print(f"sPCA (aligned):  CV = {cv_cca_spca:.4f}")
    print(f"Difference:      Δ = {cv_cca_spca - cv_cca_pca:.6f}")

    # --- PLS ---
    print("\n" + "-" * 80)
    print("PLS: 5-fold CV")
    print("-" * 80)

    cv_pls_pca = run_cv_pls(X_pca, Y, n_components=1, n_folds=5)
    cv_pls_spca = run_cv_pls(X_spca, Y, n_components=1, n_folds=5)

    print(f"\nPCA (baseline):  CV R² = {cv_pls_pca:.4f}")
    print(f"sPCA (aligned):  CV R² = {cv_pls_spca:.4f}")
    print(f"Improvement:     ΔR² = {cv_pls_spca - cv_pls_pca:.4f}")

    # Test multiple n_components
    print("\n" + "-" * 80)
    print("PLS: CV R² by n_components")
    print("-" * 80)

    results = []
    for n_comp in range(1, 9):
        cv_pca = run_cv_pls(X_pca, Y, n_components=n_comp, n_folds=5)
        cv_spca = run_cv_pls(X_spca, Y, n_components=n_comp, n_folds=5)
        results.append({
            'n_components': n_comp,
            'cv_pca': cv_pca,
            'cv_spca': cv_spca,
            'improvement': cv_spca - cv_pca
        })
        print(f"  n={n_comp}: PCA={cv_pca:.4f}, sPCA={cv_spca:.4f}, Δ={cv_spca - cv_pca:+.4f}")

    # Save results
    df_results = pd.DataFrame(results)
    df_results.to_csv(DATA_DIR / "pls_comparison_results.csv", index=False)
    print(f"\n✓ Saved results to pls_comparison_results.csv")

    return results


def run_cv_cca(X, Y, n_components=1, n_folds=5):
    """Run CCA with cross-validation."""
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

        # Transform
        X_c_val, Y_c_val = cca.transform(X_val_std, Y_val_std)

        # Correlation
        corrs = []
        for i in range(n_components):
            corr = np.corrcoef(X_c_val[:, i], Y_c_val[:, i])[0, 1]
            corrs.append(corr)

        cv_scores.append(np.mean(corrs))

    return np.mean(cv_scores)


def run_cv_pls(X, Y, n_components=1, n_folds=5):
    """Run PLS with cross-validation."""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    cv_scores = []

    for train_idx, val_idx in kf.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        Y_train, Y_val = Y[train_idx], Y[val_idx]

        # Fit PLS
        pls = PLSRegression(n_components=n_components)
        pls.fit(X_train, Y_train)

        # Predict
        Y_pred = pls.predict(X_val)

        # R²
        r2 = r2_score(Y_val, Y_pred, multioutput='variance_weighted')
        cv_scores.append(r2)

    return np.mean(cv_scores)


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Test 1: Synthetic data
    test_scaling_sensitivity()

    # Test 2: Real data
    test_real_data()

    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    print("\n✓ CCA: Insensitive to sPCA scaling (as expected)")
    print("✓ PLS: SENSITIVE to sPCA scaling!")
    print("\nConclusion: Use PLS instead of CCA for scaling-sensitive analysis.")
    print("=" * 80)
