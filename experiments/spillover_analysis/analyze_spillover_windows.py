#!/usr/bin/env python3
"""
Spillover Analysis: Top 30 Companies with 10-day Window

Calculate effective sample size for spillover study
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import timedelta

OUTPUT_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0315_spillover")

print("=" * 80)
print("Spillover Analysis: Top 30 Companies, 10-day Window")
print("=" * 80)

# ── Load data ──────────────────────────────────────────────────────────────────
df_Y = pd.read_csv(OUTPUT_DIR / "dataset_Y_with_dates.csv")
df_Y['meeting_date'] = pd.to_datetime(df_Y['meeting_date'])
df_Y['ticker'] = df_Y['meeting_id'].str.rsplit('_', n=1).str[0]

top30 = pd.read_csv(OUTPUT_DIR / "top30_companies.csv")['ticker'].tolist()

print(f"\nTotal meetings: {len(df_Y)}")
print(f"Top 30 companies: {', '.join(top30[:10])}... (showing first 10)")

# Filter to top 30
df_top30 = df_Y[df_Y['ticker'].isin(top30)].copy().sort_values('meeting_date')
print(f"Top 30 meetings: {len(df_top30)}")

# ── Calculate spillover for different windows ──────────────────────────────────
for window_days in [5, 10, 15, 30]:
    print("\n" + "=" * 80)
    print(f"Window: {window_days} days")
    print("=" * 80)

    overlap_counts = []

    for idx, row in df_top30.iterrows():
        target_ticker = row['ticker']
        target_date = row['meeting_date']

        # Find other companies' meetings in [target_date - window_days, target_date - 1]
        window_start = target_date - timedelta(days=window_days)
        window_end = target_date - timedelta(days=1)

        other_meetings = df_top30[
            (df_top30['ticker'] != target_ticker) &
            (df_top30['meeting_date'] >= window_start) &
            (df_top30['meeting_date'] <= window_end)
        ]

        overlap_counts.append({
            'meeting_id': row['meeting_id'],
            'ticker': target_ticker,
            'date': target_date,
            'n_spillover': len(other_meetings),
            'spillover_tickers': ','.join(other_meetings['ticker'].tolist()) if len(other_meetings) > 0 else ''
        })

    df_overlap = pd.DataFrame(overlap_counts)

    # Statistics
    n_with_spillover = (df_overlap['n_spillover'] > 0).sum()
    pct_with_spillover = n_with_spillover / len(df_overlap) * 100

    print(f"\nTotal target meetings: {len(df_overlap)}")
    print(f"Meetings with spillover (n>0): {n_with_spillover} ({pct_with_spillover:.1f}%)")
    print(f"Meetings with no spillover: {(df_overlap['n_spillover'] == 0).sum()}")

    print(f"\nSpillover statistics:")
    print(f"  Mean: {df_overlap['n_spillover'].mean():.2f}")
    print(f"  Median: {df_overlap['n_spillover'].median():.0f}")
    print(f"  Max: {df_overlap['n_spillover'].max()}")
    print(f"  Std: {df_overlap['n_spillover'].std():.2f}")

    print(f"\nSpillover count distribution:")
    dist = df_overlap['n_spillover'].value_counts().sort_index()
    for count, freq in dist.head(10).items():
        print(f"  {count:2d} spillovers: {freq:3d} meetings ({freq/len(df_overlap)*100:.1f}%)")

    # Per-company statistics
    print(f"\nTop 10 companies by spillover coverage:")
    company_stats = []
    for ticker in top30:
        sub = df_overlap[df_overlap['ticker'] == ticker]
        if len(sub) > 0:
            company_stats.append({
                'ticker': ticker,
                'n_meetings': len(sub),
                'n_with_spillover': (sub['n_spillover'] > 0).sum(),
                'pct_with_spillover': (sub['n_spillover'] > 0).mean() * 100,
                'avg_spillover': sub['n_spillover'].mean()
            })

    df_company_stats = pd.DataFrame(company_stats).sort_values('pct_with_spillover', ascending=False)
    for _, row in df_company_stats.head(10).iterrows():
        print(f"  {row['ticker']:10s} | {row['n_meetings']:2d} meetings | "
              f"{row['pct_with_spillover']:5.1f}% with spillover | "
              f"avg={row['avg_spillover']:.2f}")

    # Save for 10-day window
    if window_days == 10:
        df_overlap.to_csv(OUTPUT_DIR / "spillover_top30_10day.csv", index=False)
        df_company_stats.to_csv(OUTPUT_DIR / "company_stats_top30_10day.csv", index=False)
        print(f"\n✓ Saved spillover_top30_10day.csv")
        print(f"✓ Saved company_stats_top30_10day.csv")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("SUMMARY & RECOMMENDATION")
print("=" * 80)

# Load 10-day results
df_10day = pd.read_csv(OUTPUT_DIR / "spillover_top30_10day.csv")
effective_sample = df_10day[df_10day['n_spillover'] > 0]

print(f"""
Top 30 Companies Analysis:
  - Total meetings: {len(df_10day)}
  - Effective sample (10-day window): {len(effective_sample)}
  - Coverage: {len(effective_sample)/len(df_10day)*100:.1f}%
  - Avg spillover per meeting: {df_10day['n_spillover'].mean():.2f}

Recommendation:
  ✓ Use Top 30 companies
  ✓ Use 10-day window (good balance: {len(effective_sample)} observations)
  ✓ Sufficient sample size for panel regression

Next Steps:
  1. Compute PLS1 emotion scores (8 PCA → volatility_post_5d)
  2. Build spillover panel dataset with:
     - emotion_spillover (market-cap weighted + time decay)
     - own_emotion (control)
     - VIX (market factor)
  3. Run panel regression
""")

print("=" * 80)
