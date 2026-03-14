#!/usr/bin/env python3
"""
Test PLS with scale=False on real data (0314 experiment)

This should make sPCA alignment effective!
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

DATA_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0314_PCA_then_sPCA")

# ── Load data ──────────────────────────────────────────────────────────────────
print("=" * 80)
print("PLS with scale=False: Real Data Test")
print("=" * 80)

df_X_pca = pd.read_csv(DATA_DIR / "dataset_X_pca.csv")
df_Y = pd.read_csv(DATA_DIR / "dataset_Y.csv")

# Load all sPCA variants
spca_variants = {
    'baseline': 'dataset_X_pca.csv',
    'return_T-20_T0': 'dataset_X_spca_return_T-20_T0.csv',
    'return_intraday_T0': 'dataset_X_spca_return_intraday_T0.csv',
    'overnight_gap_T0_T1': 'dataset_X_spca_overnight_gap_T0_T1.csv',
    'return_T0_T1': 'dataset_X_spca_return_T0_T1.csv',
    'return_T0_T5': 'dataset_X_spca_return_T0_T5.csv',
    'return_T0_T20': 'dataset_X_spca_return_T0_T20.csv',
    'volatility_post_5d': 'dataset_X_spca_volatility_post_5d.csv',
    'volatility_change': 'dataset_X_spca_volatility_change.csv',
    'all_targets': 'dataset_X_spca_all.csv'
}

Y = df_Y.drop(columns=['meeting_id']).values
y_cols = [c for c in df_Y.columns if c != 'meeting_id']

print(f"\nData: {Y.shape[0]} meetings, {Y.shape[1]} targets")
print(f"Targets: {y_cols[:5]}... (showing first 5)")


# ── Cross-validation function ──────────────────────────────────────────────────
def run_cv_pls(X, Y, n_components=1, n_folds=5, scale=False):
    """Run PLS with cross-validation."""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    cv_r2_scores = []
    cv_per_target_r2 = {i: [] for i in range(Y.shape[1])}

    for train_idx, val_idx in kf.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        Y_train, Y_val = Y[train_idx], Y[val_idx]

        # Fit PLS
        pls = PLSRegression(n_components=n_components, scale=scale)
        pls.fit(X_train, Y_train)

        # Predict
        Y_pred = pls.predict(X_val)

        # Overall R²
        r2 = r2_score(Y_val, Y_pred, multioutput='variance_weighted')
        cv_r2_scores.append(r2)

        # Per-target R²
        for i in range(Y.shape[1]):
            r2_i = r2_score(Y_val[:, i], Y_pred[:, i])
            cv_per_target_r2[i].append(r2_i)

    # Average across folds
    cv_r2_mean = np.mean(cv_r2_scores)
    cv_per_target_r2_mean = {i: np.mean(scores) for i, scores in cv_per_target_r2.items()}

    return cv_r2_mean, cv_per_target_r2_mean


# ── Test: scale=True vs scale=False ────────────────────────────────────────────
print("\n" + "=" * 80)
print("Comparison: scale=True vs scale=False")
print("=" * 80)

results_scale_true = []
results_scale_false = []

for variant_name, x_file in spca_variants.items():
    x_path = DATA_DIR / x_file
    if not x_path.exists():
        continue

    df_X = pd.read_csv(x_path)
    X = df_X.drop(columns=['meeting_id']).values

    # Test with n_components=1
    cv_r2_true, _ = run_cv_pls(X, Y, n_components=1, scale=True)
    cv_r2_false, _ = run_cv_pls(X, Y, n_components=1, scale=False)

    results_scale_true.append({'variant': variant_name, 'cv_r2': cv_r2_true})
    results_scale_false.append({'variant': variant_name, 'cv_r2': cv_r2_false})

    print(f"\n{variant_name:25s} | scale=True: {cv_r2_true:7.4f} | "
          f"scale=False: {cv_r2_false:7.4f} | Δ={cv_r2_false - cv_r2_true:+.4f}")

# Find best variant for scale=False
df_scale_false = pd.DataFrame(results_scale_false)
best_variant = df_scale_false.loc[df_scale_false['cv_r2'].idxmax()]

print("\n" + "=" * 80)
print(f"Best variant (scale=False): {best_variant['variant']}")
print(f"  CV R² = {best_variant['cv_r2']:.4f}")
print("=" * 80)


# ── Detailed analysis: best variant ────────────────────────────────────────────
print("\n" + "=" * 80)
print(f"Detailed Analysis: {best_variant['variant']}")
print("=" * 80)

best_x_file = spca_variants[best_variant['variant']]
df_X_best = pd.read_csv(DATA_DIR / best_x_file)
X_best = df_X_best.drop(columns=['meeting_id']).values

# Test multiple n_components
print("\nCV R² by n_components (scale=False):")
for n_comp in range(1, 9):
    cv_r2, per_target_r2 = run_cv_pls(X_best, Y, n_components=n_comp, scale=False)

    # Find best predicted target
    best_target_idx = max(per_target_r2, key=per_target_r2.get)
    best_target_r2 = per_target_r2[best_target_idx]
    best_target_name = y_cols[best_target_idx]

    print(f"  n={n_comp}: CV R²={cv_r2:7.4f} | "
          f"Best target: {best_target_name} (R²={best_target_r2:.4f})")

# Compare with baseline
print("\n" + "-" * 80)
print("Baseline (PCA, no sPCA) with scale=False:")
print("-" * 80)

X_baseline = df_X_pca.drop(columns=['meeting_id']).values

for n_comp in range(1, 9):
    cv_r2, per_target_r2 = run_cv_pls(X_baseline, Y, n_components=n_comp, scale=False)

    best_target_idx = max(per_target_r2, key=per_target_r2.get)
    best_target_r2 = per_target_r2[best_target_idx]
    best_target_name = y_cols[best_target_idx]

    print(f"  n={n_comp}: CV R²={cv_r2:7.4f} | "
          f"Best target: {best_target_name} (R²={best_target_r2:.4f})")


# ── Save results ───────────────────────────────────────────────────────────────
df_results = pd.DataFrame({
    'variant': [r['variant'] for r in results_scale_false],
    'cv_r2_scale_false': [r['cv_r2'] for r in results_scale_false],
    'cv_r2_scale_true': [r['cv_r2'] for r in results_scale_true]
})
df_results['improvement'] = df_results['cv_r2_scale_false'] - df_results['cv_r2_scale_true']
df_results = df_results.sort_values('cv_r2_scale_false', ascending=False)

df_results.to_csv(DATA_DIR / "pls_scale_false_results.csv", index=False)
print(f"\n✓ Saved results to pls_scale_false_results.csv")

print("\n" + "=" * 80)
print("Summary")
print("=" * 80)
print(f"\nBest sPCA alignment: {best_variant['variant']}")
print(f"  CV R² (scale=False) = {best_variant['cv_r2']:.4f}")
print(f"\nBaseline (no sPCA):")
baseline_r2 = df_results[df_results['variant'] == 'baseline']['cv_r2_scale_false'].values[0]
print(f"  CV R² (scale=False) = {baseline_r2:.4f}")
print(f"\nImprovement: ΔR² = {best_variant['cv_r2'] - baseline_r2:+.4f}")
print("=" * 80)
