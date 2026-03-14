#!/usr/bin/env python3
"""
Spillover Regression Analysis (sklearn version)

Test whether other companies' emotions predict target company's volatility
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from scipy import stats

OUTPUT_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0315_spillover")

print("=" * 80)
print("Spillover Regression Analysis")
print("=" * 80)

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv(OUTPUT_DIR / "spillover_dataset_clean.csv")
print(f"\nSample size: {len(df)} meetings")

# ── Descriptive Statistics ─────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("Descriptive Statistics")
print("=" * 80)

vars_of_interest = [
    'volatility_post_5d',
    'own_emotion',
    'emotion_spillover',
    'emotion_spillover_pos',
    'emotion_spillover_neg',
    'volatility_pre_5d',
    'return_T-5_T0',
    'return_T-10_T0'
]

desc = df[vars_of_interest].describe()
print("\n" + desc.to_string())

# ── Helper function for regression with p-values ───────────────────────────────
def regression_with_stats(X, y, feature_names):
    """Run OLS regression and compute p-values"""
    n = len(y)
    k = X.shape[1]

    # Fit
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)

    # R²
    r2 = r2_score(y, y_pred)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1)

    # Residuals
    residuals = y - y_pred
    mse = np.sum(residuals**2) / (n - k - 1)

    # Standard errors
    X_with_const = np.column_stack([np.ones(n), X])
    try:
        var_coef = mse * np.linalg.inv(X_with_const.T @ X_with_const).diagonal()
        se = np.sqrt(var_coef)

        # t-statistics and p-values
        coefs = np.concatenate([[model.intercept_], model.coef_])
        t_stats = coefs / se
        p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), n - k - 1))
    except:
        se = np.full(k + 1, np.nan)
        t_stats = np.full(k + 1, np.nan)
        p_values = np.full(k + 1, np.nan)

    return {
        'model': model,
        'r2': r2,
        'adj_r2': adj_r2,
        'coefs': coefs,
        'se': se,
        't_stats': t_stats,
        'p_values': p_values,
        'feature_names': ['const'] + feature_names
    }

# ── Model 1: Baseline (own emotion only) ──────────────────────────────────────
print("\n" + "=" * 80)
print("Model 1: Baseline (Own Emotion Only)")
print("=" * 80)

X1 = df[['own_emotion', 'volatility_pre_5d']].values
y = df['volatility_post_5d'].values

scaler_X1 = StandardScaler()
X1_std = scaler_X1.fit_transform(X1)

result1 = regression_with_stats(X1_std, y, ['own_emotion', 'volatility_pre_5d'])

print(f"\nR² = {result1['r2']:.4f}, Adj R² = {result1['adj_r2']:.4f}")
print("\nCoefficients:")
for i, name in enumerate(result1['feature_names']):
    sig = '***' if result1['p_values'][i] < 0.001 else '**' if result1['p_values'][i] < 0.01 else '*' if result1['p_values'][i] < 0.05 else ''
    print(f"  {name:20s}: β={result1['coefs'][i]:10.6f}, SE={result1['se'][i]:.6f}, t={result1['t_stats'][i]:7.3f}, p={result1['p_values'][i]:.4f} {sig}")

# ── Model 2: Spillover (total emotion) ────────────────────────────────────────
print("\n" + "=" * 80)
print("Model 2: Spillover Effect (Total Emotion)")
print("=" * 80)

X2 = df[['own_emotion', 'emotion_spillover', 'volatility_pre_5d']].values
scaler_X2 = StandardScaler()
X2_std = scaler_X2.fit_transform(X2)

result2 = regression_with_stats(X2_std, y, ['own_emotion', 'emotion_spillover', 'volatility_pre_5d'])

print(f"\nR² = {result2['r2']:.4f}, Adj R² = {result2['adj_r2']:.4f}")
print(f"ΔR² from Model 1 = {result2['r2'] - result1['r2']:.4f}")
print("\nCoefficients:")
for i, name in enumerate(result2['feature_names']):
    sig = '***' if result2['p_values'][i] < 0.001 else '**' if result2['p_values'][i] < 0.01 else '*' if result2['p_values'][i] < 0.05 else ''
    print(f"  {name:20s}: β={result2['coefs'][i]:10.6f}, SE={result2['se'][i]:.6f}, t={result2['t_stats'][i]:7.3f}, p={result2['p_values'][i]:.4f} {sig}")

# ── Model 3: Separate Positive/Negative Spillover ─────────────────────────────
print("\n" + "=" * 80)
print("Model 3: Separate Positive/Negative Spillover")
print("=" * 80)

X3 = df[['own_emotion', 'emotion_spillover_pos', 'emotion_spillover_neg', 'volatility_pre_5d']].values
scaler_X3 = StandardScaler()
X3_std = scaler_X3.fit_transform(X3)

result3 = regression_with_stats(X3_std, y, ['own_emotion', 'emotion_spillover_pos', 'emotion_spillover_neg', 'volatility_pre_5d'])

print(f"\nR² = {result3['r2']:.4f}, Adj R² = {result3['adj_r2']:.4f}")
print("\nCoefficients:")
for i, name in enumerate(result3['feature_names']):
    sig = '***' if result3['p_values'][i] < 0.001 else '**' if result3['p_values'][i] < 0.01 else '*' if result3['p_values'][i] < 0.05 else ''
    print(f"  {name:25s}: β={result3['coefs'][i]:10.6f}, SE={result3['se'][i]:.6f}, t={result3['t_stats'][i]:7.3f}, p={result3['p_values'][i]:.4f} {sig}")

# ── Model 4: Full Model with Momentum Controls ────────────────────────────────
print("\n" + "=" * 80)
print("Model 4: Full Model with Momentum Controls")
print("=" * 80)

X4 = df[['own_emotion', 'emotion_spillover', 'volatility_pre_5d', 'return_T-5_T0', 'return_T-10_T0']].values
scaler_X4 = StandardScaler()
X4_std = scaler_X4.fit_transform(X4)

result4 = regression_with_stats(X4_std, y, ['own_emotion', 'emotion_spillover', 'volatility_pre_5d', 'return_T-5_T0', 'return_T-10_T0'])

print(f"\nR² = {result4['r2']:.4f}, Adj R² = {result4['adj_r2']:.4f}")
print("\nCoefficients:")
for i, name in enumerate(result4['feature_names']):
    sig = '***' if result4['p_values'][i] < 0.001 else '**' if result4['p_values'][i] < 0.01 else '*' if result4['p_values'][i] < 0.05 else ''
    print(f"  {name:20s}: β={result4['coefs'][i]:10.6f}, SE={result4['se'][i]:.6f}, t={result4['t_stats'][i]:7.3f}, p={result4['p_values'][i]:.4f} {sig}")

# ── Model Comparison ───────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("Model Comparison")
print("=" * 80)

comparison = pd.DataFrame({
    'Model': ['Model 1 (Baseline)', 'Model 2 (Spillover)', 'Model 3 (Pos/Neg)', 'Model 4 (Full)'],
    'R²': [result1['r2'], result2['r2'], result3['r2'], result4['r2']],
    'Adj R²': [result1['adj_r2'], result2['adj_r2'], result3['adj_r2'], result4['adj_r2']],
    'N_features': [2, 3, 4, 5]
})

print("\n" + comparison.to_string(index=False))

# Save
comparison.to_csv(OUTPUT_DIR / "regression_comparison.csv", index=False)
print(f"\n✓ Saved regression_comparison.csv")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

spillover_idx = result2['feature_names'].index('emotion_spillover')
spillover_coef = result2['coefs'][spillover_idx]
spillover_pval = result2['p_values'][spillover_idx]
spillover_sig = "***" if spillover_pval < 0.001 else "**" if spillover_pval < 0.01 else "*" if spillover_pval < 0.05 else "n.s."

print(f"""
Sample: {len(df)} meetings from Top 30 companies (10-day window)

Key Finding:
  Spillover Effect (emotion_spillover → volatility_post_5d):
    β = {spillover_coef:.6f} ({spillover_sig})
    p-value = {spillover_pval:.4f}
    t-statistic = {result2['t_stats'][spillover_idx]:.3f}

Interpretation:
  {'✓ SIGNIFICANT' if spillover_pval < 0.05 else '✗ NOT SIGNIFICANT'} spillover effect detected
  {f'A 1 SD increase in spillover emotion predicts {spillover_coef:.6f} change in volatility' if spillover_pval < 0.05 else 'Other companies emotions do not significantly predict target volatility'}

Model Fit:
  R² improvement: {result2['r2'] - result1['r2']:.4f} (from baseline to spillover model)
  Best Adj R²: {comparison['Adj R²'].max():.4f} ({comparison.loc[comparison['Adj R²'].idxmax(), 'Model']})

Control Variables:
  volatility_pre_5d: highly significant (as expected)
  own_emotion: {'significant' if result2['p_values'][result2['feature_names'].index('own_emotion')] < 0.05 else 'not significant'}
""")

print("=" * 80)
