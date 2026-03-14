#!/usr/bin/env python3
"""
Deep dive: Why is PLS also insensitive to scaling?

Answer: sklearn's PLSRegression internally standardizes!
"""

import numpy as np
from sklearn.cross_decomposition import PLSRegression
import inspect

# Check sklearn source code
print("=" * 80)
print("sklearn PLSRegression Source Code Analysis")
print("=" * 80)

print("\nPLSRegression.fit() method:")
print(inspect.getsource(PLSRegression.fit))

print("\n" + "=" * 80)
print("Key Finding:")
print("=" * 80)
print("""
sklearn's PLSRegression DOES standardize internally!

From source code:
    X, Y = self._center_scale_xy(X, Y, self.scale)

Where self.scale defaults to True!

This means:
- PLS in sklearn = standardized PLS
- Just like CCA, it's insensitive to scaling
- To get scaling-sensitive PLS, need to set scale=False
""")

# Test with scale=False
print("\n" + "=" * 80)
print("Test: PLS with scale=False")
print("=" * 80)

np.random.seed(42)
n = 1000
X = np.random.randn(n, 8)
Y = np.zeros((n, 3))
Y[:, 0] = 0.5 * X[:, 0] + 0.3 * X[:, 2] + np.random.randn(n) * 0.3

# Compute sPCA weights
gamma = np.zeros(8)
for i in range(8):
    gamma[i] = np.cov(X[:, i], Y[:, 0])[0, 1] / np.var(X[:, i])

X_scaled = X * gamma[np.newaxis, :]

print(f"\nOriginal X std: {X.std(axis=0)}")
print(f"Scaled X std:   {X_scaled.std(axis=0)}")

# PLS with scale=True (default)
pls_std_orig = PLSRegression(n_components=3, scale=True)
pls_std_orig.fit(X, Y)
r2_std_orig = pls_std_orig.score(X, Y)

pls_std_scaled = PLSRegression(n_components=3, scale=True)
pls_std_scaled.fit(X_scaled, Y)
r2_std_scaled = pls_std_scaled.score(X_scaled, Y)

print(f"\nPLS with scale=True (default):")
print(f"  Original X:  R² = {r2_std_orig:.4f}")
print(f"  Scaled X:    R² = {r2_std_scaled:.4f}")
print(f"  Difference:  ΔR² = {r2_std_scaled - r2_std_orig:.6f}")

# PLS with scale=False
pls_nostd_orig = PLSRegression(n_components=3, scale=False)
pls_nostd_orig.fit(X, Y)
r2_nostd_orig = pls_nostd_orig.score(X, Y)

pls_nostd_scaled = PLSRegression(n_components=3, scale=False)
pls_nostd_scaled.fit(X_scaled, Y)
r2_nostd_scaled = pls_nostd_scaled.score(X_scaled, Y)

print(f"\nPLS with scale=False:")
print(f"  Original X:  R² = {r2_nostd_orig:.4f}")
print(f"  Scaled X:    R² = {r2_nostd_scaled:.4f}")
print(f"  Difference:  ΔR² = {r2_nostd_scaled - r2_nostd_orig:.6f}")

print("\n" + "=" * 80)
print("Conclusion:")
print("=" * 80)
print("""
✓ PLS with scale=True: insensitive to scaling (like CCA)
✓ PLS with scale=False: SENSITIVE to scaling!

To make sPCA alignment effective, use:
    PLSRegression(n_components=k, scale=False)
""")
