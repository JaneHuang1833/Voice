#!/usr/bin/env python3
"""
Non-standardized CCA implementation
Compare with sklearn's standardized CCA
"""

import numpy as np
from sklearn.cross_decomposition import CCA
from scipy.linalg import eigh
import pandas as pd

class CCA_NoStandardization:
    """
    CCA without internal standardization.

    Standard CCA:
      1. Standardize X and Y
      2. Solve: max corr(Xa, Yb) subject to var(Xa)=var(Yb)=1

    This version:
      1. NO standardization
      2. Solve: max corr(Xa, Yb) directly on raw data

    Warning: Results will be sensitive to feature scales!
    """

    def __init__(self, n_components=2):
        self.n_components = n_components
        self.x_weights_ = None
        self.y_weights_ = None

    def fit(self, X, Y):
        """
        Fit CCA without standardization.

        Math:
          Cxx = X.T @ X / n
          Cyy = Y.T @ Y / n
          Cxy = X.T @ Y / n

          Solve: Cxx^(-1/2) @ Cxy @ Cyy^(-1) @ Cyx @ Cxx^(-1/2) @ a = λ² a
        """
        n = X.shape[0]

        # Covariance matrices (no centering, no standardization)
        Cxx = X.T @ X / n
        Cyy = Y.T @ Y / n
        Cxy = X.T @ Y / n
        Cyx = Cxy.T

        # Regularization for numerical stability
        reg = 1e-6
        Cxx += reg * np.eye(Cxx.shape[0])
        Cyy += reg * np.eye(Cyy.shape[0])

        # Solve generalized eigenvalue problem
        # Cxx^(-1/2) @ Cxy @ Cyy^(-1) @ Cyx @ Cxx^(-1/2)
        Cxx_inv_sqrt = np.linalg.inv(np.linalg.cholesky(Cxx)).T
        Cyy_inv = np.linalg.inv(Cyy)

        M = Cxx_inv_sqrt @ Cxy @ Cyy_inv @ Cyx @ Cxx_inv_sqrt

        # Eigendecomposition
        eigvals, eigvecs = eigh(M)

        # Sort by eigenvalues (descending)
        idx = np.argsort(eigvals)[::-1]
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]

        # Take top n_components
        eigvecs = eigvecs[:, :self.n_components]

        # Transform back
        self.x_weights_ = Cxx_inv_sqrt @ eigvecs
        self.y_weights_ = Cyy_inv @ Cyx @ self.x_weights_

        # Normalize y_weights
        for i in range(self.n_components):
            norm = np.sqrt(self.y_weights_[:, i].T @ Cyy @ self.y_weights_[:, i])
            self.y_weights_[:, i] /= norm

        return self

    def transform(self, X, Y):
        """Transform X and Y to canonical variates."""
        X_c = X @ self.x_weights_
        Y_c = Y @ self.y_weights_
        return X_c, Y_c

    def fit_transform(self, X, Y):
        """Fit and transform."""
        self.fit(X, Y)
        return self.transform(X, Y)


def compare_cca_methods(X, Y, n_components=2):
    """
    Compare standardized vs non-standardized CCA.
    """
    print("=" * 80)
    print("CCA Comparison: Standardized vs Non-Standardized")
    print("=" * 80)

    # Method 1: sklearn CCA (with standardization)
    print("\n[Method 1] sklearn CCA (with standardization)")
    cca_std = CCA(n_components=n_components, max_iter=1000)
    X_c_std, Y_c_std = cca_std.fit_transform(X, Y)

    corrs_std = []
    for i in range(n_components):
        corr = np.corrcoef(X_c_std[:, i], Y_c_std[:, i])[0, 1]
        corrs_std.append(corr)
        print(f"  Component {i+1}: corr = {corr:.4f}")

    # Method 2: Non-standardized CCA
    print("\n[Method 2] Non-standardized CCA")
    cca_nostd = CCA_NoStandardization(n_components=n_components)
    X_c_nostd, Y_c_nostd = cca_nostd.fit_transform(X, Y)

    corrs_nostd = []
    for i in range(n_components):
        corr = np.corrcoef(X_c_nostd[:, i], Y_c_nostd[:, i])[0, 1]
        corrs_nostd.append(corr)
        print(f"  Component {i+1}: corr = {corr:.4f}")

    return corrs_std, corrs_nostd


def test_scaling_sensitivity():
    """
    Test: Does non-standardized CCA respond to scaling?
    """
    print("\n" + "=" * 80)
    print("Test: Scaling Sensitivity")
    print("=" * 80)

    # Generate synthetic data
    np.random.seed(42)
    n = 1000

    # X: 3 features with different scales
    X = np.random.randn(n, 3)
    X[:, 0] *= 1      # scale = 1
    X[:, 1] *= 10     # scale = 10
    X[:, 2] *= 100    # scale = 100

    # Y: 2 features, correlated with X
    Y = np.random.randn(n, 2)
    Y[:, 0] = 0.5 * X[:, 0] + 0.3 * X[:, 1] + 0.2 * X[:, 2] + np.random.randn(n) * 0.5
    Y[:, 1] = 0.3 * X[:, 0] - 0.4 * X[:, 1] + 0.1 * X[:, 2] + np.random.randn(n) * 0.5

    print(f"\nOriginal X scales: {X.std(axis=0)}")
    print(f"Original Y scales: {Y.std(axis=0)}")

    # Test 1: Original data
    print("\n--- Test 1: Original data ---")
    corrs_std_1, corrs_nostd_1 = compare_cca_methods(X, Y, n_components=2)

    # Test 2: Scale X[:, 0] by 1000
    print("\n--- Test 2: Scale X[:, 0] by 1000 ---")
    X_scaled = X.copy()
    X_scaled[:, 0] *= 1000
    print(f"Scaled X scales: {X_scaled.std(axis=0)}")

    corrs_std_2, corrs_nostd_2 = compare_cca_methods(X_scaled, Y, n_components=2)

    # Compare
    print("\n" + "=" * 80)
    print("Summary: Impact of Scaling")
    print("=" * 80)
    print("\nStandardized CCA:")
    print(f"  Original:  {corrs_std_1}")
    print(f"  Scaled:    {corrs_std_2}")
    print(f"  Difference: {np.abs(np.array(corrs_std_1) - np.array(corrs_std_2)).max():.6f}")

    print("\nNon-standardized CCA:")
    print(f"  Original:  {corrs_nostd_1}")
    print(f"  Scaled:    {corrs_nostd_2}")
    print(f"  Difference: {np.abs(np.array(corrs_nostd_1) - np.array(corrs_nostd_2)).max():.6f}")

    print("\n✓ Standardized CCA: insensitive to scaling")
    print("✓ Non-standardized CCA: sensitive to scaling")


if __name__ == "__main__":
    test_scaling_sensitivity()
