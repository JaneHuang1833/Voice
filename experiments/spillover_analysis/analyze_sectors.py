#!/usr/bin/env python3
"""
Sector-Level Spillover Analysis (10-day window)

Test spillover effects within each sector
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
print("Sector-Level Spillover Analysis (10-day window)")
print("=" * 80)

# ── Load data ──────────────────────────────────────────────────────────────────
df_Y_dates = pd.read_csv(OUTPUT_DIR / "dataset_Y_with_dates.csv")
df_Y_dates['meeting_date'] = pd.to_datetime(df_Y_dates['meeting_date'])
df_Y_dates['ticker'] = df_Y_dates['meeting_id'].str.rsplit('_', n=1).str[0]

df_X_emotion = pd.read_csv(OUTPUT_DIR / "dataset_X_with_emotion.csv")
sectors_df = pd.read_csv(OUTPUT_DIR / "company_sectors.csv")

# Merge
df_all = df_Y_dates.merge(
    df_X_emotion[['meeting_id', 'emotion_score']],
    on='meeting_id',
    how='left'
).merge(
    sectors_df,
    on='ticker',
    how='left'
)

# ── Helper functions ───────────────────────────────────────────────────────────
def build_sector_spillover(df_sector, window_days=10):
    """Build spillover dataset for a sector"""
    spillover_data = []

    for idx, row in df_sector.iterrows():
        target_ticker = row['ticker']
        target_date = row['meeting_date']
        target_emotion = row['emotion_score']

        window_start = target_date - timedelta(days=window_days)
        window_end = target_date - timedelta(days=1)

        other_meetings = df_sector[
            (df_sector['ticker'] != target_ticker) &
            (df_sector['meeting_date'] >= window_start) &
            (df_sector['meeting_date'] <= window_end)
        ].copy()

        if len(other_meetings) == 0:
            spillover_data.append({
                'meeting_id': row['meeting_id'],
                'ticker': target_ticker,
                'own_emotion': target_emotion,
                'emotion_spillover': np.nan,
                'n_spillover': 0,
                'volatility_post_5d': row['volatility_post_5d'],
                'volatility_pre_5d': row['volatility_pre_5d']
            })
        else:
            # Equal weighting + time decay
            weights = []
            emotions = []

            for _, other_row in other_meetings.iterrows():
                other_date = other_row['meeting_date']
                other_emotion = other_row['emotion_score']

                days_ago = (target_date - other_date).days
                time_weight = np.exp(-np.log(2) * days_ago / 5.0)

                weights.append(time_weight)
                emotions.append(other_emotion)

            weights = np.array(weights)
            weights = weights / weights.sum()
            emotions = np.array(emotions)

            emotion_spillover = (weights * emotions).sum()

            spillover_data.append({
                'meeting_id': row['meeting_id'],
                'ticker': target_ticker,
                'own_emotion': target_emotion,
                'emotion_spillover': emotion_spillover,
                'n_spillover': len(other_meetings),
                'volatility_post_5d': row['volatility_post_5d'],
                'volatility_pre_5d': row['volatility_pre_5d']
            })

    return pd.DataFrame(spillover_data)


def regression_with_stats(X, y, feature_names):
    """Run regression and compute statistics"""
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


# ── Analyze each sector ────────────────────────────────────────────────────────
viable_sectors = ['Technology', 'Financials', 'Consumer', 'Healthcare']
results_summary = []

for sector in viable_sectors:
    print("\n" + "=" * 80)
    print(f"Sector: {sector}")
    print("=" * 80)

    # Filter to sector
    df_sector = df_all[df_all['sector'] == sector].copy()
    companies = df_sector['ticker'].unique()

    print(f"\nCompanies ({len(companies)}): {', '.join(companies)}")
    print(f"Meetings: {len(df_sector)}")

    # Build spillover
    df_spillover = build_sector_spillover(df_sector, window_days=10)
    df_clean = df_spillover.dropna(subset=['emotion_spillover']).copy()

    print(f"With spillover: {len(df_clean)} ({len(df_clean)/len(df_spillover)*100:.1f}%)")
    print(f"Avg spillover count: {df_clean['n_spillover'].mean():.2f}")

    if len(df_clean) < 20:
        print("⚠ Sample too small, skipping regression")
        continue

    # Regression
    y = df_clean['volatility_post_5d'].values
    X = df_clean[['own_emotion', 'emotion_spillover', 'volatility_pre_5d']].values

    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)

    result = regression_with_stats(X_std, y, ['own_emotion', 'emotion_spillover', 'volatility_pre_5d'])

    print(f"\nRegression Results:")
    print(f"  R² = {result['r2']:.4f}, Adj R² = {result['adj_r2']:.4f}")
    print(f"  Sample size: {len(df_clean)}")

    for i, name in enumerate(result['feature_names']):
        sig = '***' if result['p_values'][i] < 0.001 else '**' if result['p_values'][i] < 0.01 else '*' if result['p_values'][i] < 0.05 else ''
        print(f"  {name:20s}: β={result['coefs'][i]:10.6f}, p={result['p_values'][i]:.4f} {sig}")

    # Extract spillover coefficient
    spillover_idx = result['feature_names'].index('emotion_spillover')
    spillover_coef = result['coefs'][spillover_idx]
    spillover_pval = result['p_values'][spillover_idx]
    spillover_sig = spillover_pval < 0.05

    results_summary.append({
        'sector': sector,
        'n_companies': len(companies),
        'n_meetings': len(df_sector),
        'n_with_spillover': len(df_clean),
        'coverage_pct': len(df_clean)/len(df_spillover)*100,
        'avg_spillover_count': df_clean['n_spillover'].mean(),
        'spillover_coef': spillover_coef,
        'spillover_pval': spillover_pval,
        'spillover_sig': spillover_sig,
        'r2': result['r2'],
        'adj_r2': result['adj_r2']
    })

    # Save sector-specific results
    df_clean.to_csv(OUTPUT_DIR / f"spillover_sector_{sector.lower()}.csv", index=False)

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("SUMMARY: Sector-Level Spillover Effects")
print("=" * 80)

df_summary = pd.DataFrame(results_summary)
df_summary = df_summary.sort_values('spillover_pval')

print("\n" + df_summary.to_string(index=False))

# Save
df_summary.to_csv(OUTPUT_DIR / "sector_spillover_summary.csv", index=False)
print(f"\n✓ Saved sector_spillover_summary.csv")

# ── Key findings ───────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("KEY FINDINGS")
print("=" * 80)

sig_sectors = df_summary[df_summary['spillover_sig'] == True]

if len(sig_sectors) > 0:
    print(f"\n✓ Significant spillover found in {len(sig_sectors)} sector(s):")
    for _, row in sig_sectors.iterrows():
        print(f"\n  {row['sector']}:")
        print(f"    β = {row['spillover_coef']:.6f}, p = {row['spillover_pval']:.4f}")
        print(f"    Sample: {int(row['n_with_spillover'])} meetings")
        print(f"    R² = {row['r2']:.4f}")
else:
    print("\n✗ No significant spillover effects found in any sector")

print("\n" + "=" * 80)
