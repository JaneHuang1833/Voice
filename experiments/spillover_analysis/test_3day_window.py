#!/usr/bin/env python3
"""
Spillover Analysis: 3-day Window for Top 30

Test if shorter window captures more immediate spillover effects
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from scipy import stats

OUTPUT_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0315_spillover")

print("=" * 80)
print("Spillover Analysis: 3-day Window")
print("=" * 80)

# ── Load data ──────────────────────────────────────────────────────────────────
df_Y_dates = pd.read_csv(OUTPUT_DIR / "dataset_Y_with_dates.csv")
df_Y_dates['meeting_date'] = pd.to_datetime(df_Y_dates['meeting_date'])
df_Y_dates['ticker'] = df_Y_dates['meeting_id'].str.rsplit('_', n=1).str[0]

df_X_emotion = pd.read_csv(OUTPUT_DIR / "dataset_X_with_emotion.csv")
market_caps = pd.read_csv(OUTPUT_DIR / "market_caps.csv")

top30 = pd.read_csv(OUTPUT_DIR / "top30_companies.csv")['ticker'].tolist()
df_top30 = df_Y_dates[df_Y_dates['ticker'].isin(top30)].copy()

# Merge emotion scores
df_top30 = df_top30.merge(
    df_X_emotion[['meeting_id', 'emotion_score']],
    on='meeting_id',
    how='left'
)

# Market cap weights
market_caps_dict = dict(zip(market_caps['ticker'], market_caps['market_cap_weight']))

print(f"\nSample: {len(df_top30)} meetings from Top 30 companies")

# ── Build spillover with 3-day window ──────────────────────────────────────────
print("\n[Step 1] Building spillover variables (3-day window)...")

spillover_data = []
window_days = 3

for idx, row in df_top30.iterrows():
    target_ticker = row['ticker']
    target_date = row['meeting_date']
    target_emotion = row['emotion_score']

    window_start = target_date - timedelta(days=window_days)
    window_end = target_date - timedelta(days=1)

    other_meetings = df_top30[
        (df_top30['ticker'] != target_ticker) &
        (df_top30['meeting_date'] >= window_start) &
        (df_top30['meeting_date'] <= window_end)
    ].copy()

    if len(other_meetings) == 0:
        spillover_data.append({
            'meeting_id': row['meeting_id'],
            'ticker': target_ticker,
            'meeting_date': target_date,
            'own_emotion': target_emotion,
            'emotion_spillover': np.nan,
            'n_spillover': 0,
            'volatility_post_5d': row['volatility_post_5d'],
            'volatility_pre_5d': row['volatility_pre_5d'],
            'return_T-5_T0': row['return_T-5_T0'],
            'return_T-10_T0': row['return_T-10_T0']
        })
    else:
        weights = []
        emotions = []

        for _, other_row in other_meetings.iterrows():
            other_ticker = other_row['ticker']
            other_date = other_row['meeting_date']
            other_emotion = other_row['emotion_score']

            mc_weight = market_caps_dict.get(other_ticker, 1.0/len(top30))
            days_ago = (target_date - other_date).days
            time_weight = np.exp(-np.log(2) * days_ago / 2.0)  # half-life = 2 days

            weight = mc_weight * time_weight
            weights.append(weight)
            emotions.append(other_emotion)

        weights = np.array(weights)
        weights = weights / weights.sum()
        emotions = np.array(emotions)

        emotion_spillover = (weights * emotions).sum()

        spillover_data.append({
            'meeting_id': row['meeting_id'],
            'ticker': target_ticker,
            'meeting_date': target_date,
            'own_emotion': target_emotion,
            'emotion_spillover': emotion_spillover,
            'n_spillover': len(other_meetings),
            'volatility_post_5d': row['volatility_post_5d'],
            'volatility_pre_5d': row['volatility_pre_5d'],
            'return_T-5_T0': row['return_T-5_T0'],
            'return_T-10_T0': row['return_T-10_T0']
        })

df_spillover = pd.DataFrame(spillover_data)
df_spillover_clean = df_spillover.dropna(subset=['emotion_spillover']).copy()

print(f"Total meetings: {len(df_spillover)}")
print(f"With spillover: {len(df_spillover_clean)} ({len(df_spillover_clean)/len(df_spillover)*100:.1f}%)")
print(f"Avg spillover count: {df_spillover_clean['n_spillover'].mean():.2f}")

# Save
df_spillover_clean.to_csv(OUTPUT_DIR / "spillover_3day.csv", index=False)
print(f"✓ Saved spillover_3day.csv")

# ── Regression ─────────────────────────────────────────────────────────────────
print("\n[Step 2] Running regression...")

def regression_with_stats(X, y, feature_names):
    n = len(y)
    k = X.shape[1]
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1)
    residuals = y - y_pred
    mse = np.sum(residuals**2) / (n - k - 1)
    X_with_const = np.column_stack([np.ones(n), X])
    try:
        var_coef = mse * np.linalg.inv(X_with_const.T @ X_with_const).diagonal()
        se = np.sqrt(var_coef)
        coefs = np.concatenate([[model.intercept_], model.coef_])
        t_stats = coefs / se
        p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), n - k - 1))
    except:
        se = np.full(k + 1, np.nan)
        t_stats = np.full(k + 1, np.nan)
        p_values = np.full(k + 1, np.nan)
        coefs = np.concatenate([[model.intercept_], model.coef_])
    return {
        'r2': r2, 'adj_r2': adj_r2, 'coefs': coefs, 'se': se,
        't_stats': t_stats, 'p_values': p_values,
        'feature_names': ['const'] + feature_names
    }

y = df_spillover_clean['volatility_post_5d'].values

# Model 1: Baseline
X1 = df_spillover_clean[['own_emotion', 'volatility_pre_5d']].values
scaler1 = StandardScaler()
X1_std = scaler1.fit_transform(X1)
result1 = regression_with_stats(X1_std, y, ['own_emotion', 'volatility_pre_5d'])

# Model 2: Spillover
X2 = df_spillover_clean[['own_emotion', 'emotion_spillover', 'volatility_pre_5d']].values
scaler2 = StandardScaler()
X2_std = scaler2.fit_transform(X2)
result2 = regression_with_stats(X2_std, y, ['own_emotion', 'emotion_spillover', 'volatility_pre_5d'])

print("\n" + "=" * 80)
print("Model 1: Baseline")
print("=" * 80)
print(f"R² = {result1['r2']:.4f}, Adj R² = {result1['adj_r2']:.4f}")
for i, name in enumerate(result1['feature_names']):
    sig = '***' if result1['p_values'][i] < 0.001 else '**' if result1['p_values'][i] < 0.01 else '*' if result1['p_values'][i] < 0.05 else ''
    print(f"  {name:20s}: β={result1['coefs'][i]:10.6f}, p={result1['p_values'][i]:.4f} {sig}")

print("\n" + "=" * 80)
print("Model 2: Spillover (3-day window)")
print("=" * 80)
print(f"R² = {result2['r2']:.4f}, Adj R² = {result2['adj_r2']:.4f}")
print(f"ΔR² = {result2['r2'] - result1['r2']:.4f}")
for i, name in enumerate(result2['feature_names']):
    sig = '***' if result2['p_values'][i] < 0.001 else '**' if result2['p_values'][i] < 0.01 else '*' if result2['p_values'][i] < 0.05 else ''
    print(f"  {name:20s}: β={result2['coefs'][i]:10.6f}, p={result2['p_values'][i]:.4f} {sig}")

# ── Summary ────────────────────────────────────────────────────────────────────
spillover_idx = result2['feature_names'].index('emotion_spillover')
spillover_coef = result2['coefs'][spillover_idx]
spillover_pval = result2['p_values'][spillover_idx]

print("\n" + "=" * 80)
print("SUMMARY: 3-day Window")
print("=" * 80)
print(f"""
Sample: {len(df_spillover_clean)} meetings (vs 629 with 10-day window)
Coverage: {len(df_spillover_clean)/len(df_spillover)*100:.1f}% (vs 90.4% with 10-day)

Spillover Effect:
  β = {spillover_coef:.6f}
  p = {spillover_pval:.4f} {'***' if spillover_pval < 0.001 else '**' if spillover_pval < 0.01 else '*' if spillover_pval < 0.05 else '(n.s.)'}

Result: {'✓ SIGNIFICANT' if spillover_pval < 0.05 else '✗ NOT SIGNIFICANT'}

Comparison with 10-day window:
  10-day: β=0.000237, p=0.6415 (n.s.)
  3-day:  β={spillover_coef:.6f}, p={spillover_pval:.4f}
""")
print("=" * 80)
