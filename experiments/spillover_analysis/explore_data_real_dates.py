#!/usr/bin/env python3
"""
Data Exploration: Spillover Study with REAL meeting dates

Load actual meeting dates from meta.csv files
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

# ── Paths ──────────────────────────────────────────────────────────────────────
STOCK_DATA_DIR = Path("/home/ivyhuang/project/earningscall_full/data/sp500")
DATA_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0305_pca_returns_extended")
OUTPUT_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0315_spillover")

print("=" * 80)
print("Spillover Study: Data Exploration (Real Meeting Dates)")
print("=" * 80)

# ── Load Y dataset to get meeting list ────────────────────────────────────────
df_Y = pd.read_csv(DATA_DIR / "dataset_Y.csv")
print(f"\nTotal meetings in dataset: {len(df_Y)}")

# Parse meeting_id
df_Y['ticker'] = df_Y['meeting_id'].str.rsplit('_', n=1).str[0]
df_Y['period'] = df_Y['meeting_id'].str.rsplit('_', n=1).str[1]

# ── Load real meeting dates from meta.csv ─────────────────────────────────────
print("\nLoading real meeting dates from meta.csv files...")

meeting_dates = []
missing_count = 0

for idx, row in df_Y.iterrows():
    ticker = row['ticker']
    period = row['period']

    meta_path = STOCK_DATA_DIR / ticker / period / f"{ticker}_{period}_meta.csv"

    if meta_path.exists():
        try:
            df_meta = pd.read_csv(meta_path)
            if 'meeting_date2' in df_meta.columns and len(df_meta) > 0:
                date_str = df_meta['meeting_date2'].iloc[0]
                meeting_date = pd.to_datetime(date_str)
                meeting_dates.append({
                    'meeting_id': row['meeting_id'],
                    'ticker': ticker,
                    'period': period,
                    'meeting_date': meeting_date
                })
            else:
                missing_count += 1
        except Exception as e:
            missing_count += 1
    else:
        missing_count += 1

    if (idx + 1) % 1000 == 0:
        print(f"  Processed {idx+1}/{len(df_Y)} meetings...")

df_meetings = pd.DataFrame(meeting_dates)
print(f"\nLoaded {len(df_meetings)} meetings with real dates")
print(f"Missing: {missing_count} meetings")

# Merge back to df_Y
df_Y = df_Y.merge(df_meetings[['meeting_id', 'meeting_date']], on='meeting_id', how='inner')
print(f"Final dataset: {len(df_Y)} meetings with dates")

# ── Step 1: Top 10 companies ───────────────────────────────────────────────────
print("\n" + "=" * 80)
print("Step 1: Top 10 Companies by Meeting Count")
print("=" * 80)

company_counts = df_Y['ticker'].value_counts()
top10 = company_counts.head(10)

print("\nTop 10 companies:")
for i, (ticker, count) in enumerate(top10.items(), 1):
    print(f"  {i:2d}. {ticker:10s} | {count:3d} meetings")

top10_tickers = top10.index.tolist()
df_top10 = df_Y[df_Y['ticker'].isin(top10_tickers)].copy()

# ── Step 2: Temporal coverage ──────────────────────────────────────────────────
print("\n" + "=" * 80)
print("Step 2: Temporal Coverage (Real Dates)")
print("=" * 80)

for ticker in top10_tickers:
    sub = df_top10[df_top10['ticker'] == ticker].sort_values('meeting_date')
    dates = sub['meeting_date'].tolist()

    print(f"\n{ticker:10s} | {len(sub):3d} meetings | "
          f"{dates[0].strftime('%Y-%m-%d')} to {dates[-1].strftime('%Y-%m-%d')}")

    # Check gaps
    gaps = []
    for i in range(len(dates)-1):
        days_diff = (dates[i+1] - dates[i]).days
        if days_diff > 120:
            gaps.append((dates[i], dates[i+1], days_diff))

    if gaps:
        print(f"           Gaps: {len(gaps)} periods > 4 months")

# ── Step 3: Meeting overlap analysis ───────────────────────────────────────────
print("\n" + "=" * 80)
print("Step 3: Meeting Overlap Analysis (5-day window, REAL dates)")
print("=" * 80)

overlap_counts = []

for idx, row in df_top10.iterrows():
    target_ticker = row['ticker']
    target_date = row['meeting_date']

    # Find other companies' meetings in [target_date - 5, target_date - 1]
    window_start = target_date - timedelta(days=5)
    window_end = target_date - timedelta(days=1)

    other_meetings = df_top10[
        (df_top10['ticker'] != target_ticker) &
        (df_top10['meeting_date'] >= window_start) &
        (df_top10['meeting_date'] <= window_end)
    ]

    overlap_counts.append({
        'meeting_id': row['meeting_id'],
        'ticker': target_ticker,
        'date': target_date,
        'n_spillover': len(other_meetings),
        'spillover_tickers': ','.join(other_meetings['ticker'].tolist()) if len(other_meetings) > 0 else ''
    })

df_overlap = pd.DataFrame(overlap_counts)

print(f"\nTotal target meetings: {len(df_overlap)}")
print(f"Meetings with spillover (n>0): {(df_overlap['n_spillover'] > 0).sum()}")
print(f"Meetings with no spillover: {(df_overlap['n_spillover'] == 0).sum()}")

print("\nSpillover count distribution:")
print(df_overlap['n_spillover'].value_counts().sort_index())

print("\nAverage spillover per company:")
for ticker in top10_tickers:
    sub = df_overlap[df_overlap['ticker'] == ticker]
    avg_spillover = sub['n_spillover'].mean()
    pct_with_spillover = (sub['n_spillover'] > 0).mean() * 100
    print(f"  {ticker:10s} | avg={avg_spillover:.2f} | {pct_with_spillover:.1f}% with spillover")

# ── Step 4: Effective sample size ──────────────────────────────────────────────
print("\n" + "=" * 80)
print("Step 4: Effective Sample Size")
print("=" * 80)

effective_sample = df_overlap[df_overlap['n_spillover'] > 0]
print(f"\nEffective sample size: {len(effective_sample)} observations")

if len(effective_sample) > 0:
    print(f"\nBy target company:")
    for ticker in top10_tickers:
        sub = effective_sample[effective_sample['ticker'] == ticker]
        print(f"  {ticker:10s} | {len(sub):3d} observations")

# ── Save results ───────────────────────────────────────────────────────────────
df_overlap.to_csv(OUTPUT_DIR / "meeting_overlap_real_dates.csv", index=False)
print(f"\n✓ Saved meeting_overlap_real_dates.csv")

pd.DataFrame({
    'ticker': top10_tickers,
    'meeting_count': [company_counts[t] for t in top10_tickers]
}).to_csv(OUTPUT_DIR / "top10_companies.csv", index=False)
print(f"✓ Saved top10_companies.csv")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

print(f"""
Top 10 Companies: {', '.join(top10_tickers)}

Sample Size:
  - Total meetings: {len(df_top10)}
  - Effective sample (with spillover): {len(effective_sample)}
  - Coverage: {len(effective_sample)/len(df_top10)*100:.1f}%

Spillover Statistics:
  - Avg spillover per meeting: {df_overlap['n_spillover'].mean():.2f}
  - Max spillover: {df_overlap['n_spillover'].max()}
  - Median spillover: {df_overlap['n_spillover'].median():.0f}
""")

if len(effective_sample) == 0:
    print("⚠ WARNING: No spillover detected with 5-day window!")
    print("   Possible reasons:")
    print("   1. Companies don't have overlapping earnings seasons")
    print("   2. Need to expand window (try 10 or 30 days)")
    print("   3. Need more companies (expand to top 20-50)")

print("=" * 80)
