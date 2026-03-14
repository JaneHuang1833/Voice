#!/usr/bin/env python3
"""
Data Exploration: Spillover Study Feasibility

1. Identify top 10 mega-cap companies by meeting count
2. Check temporal coverage and overlap
3. Estimate effective sample size for spillover analysis
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0305_pca_returns_extended")
OUTPUT_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0315_spillover")
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────────
print("=" * 80)
print("Spillover Study: Data Exploration")
print("=" * 80)

df_Y = pd.read_csv(DATA_DIR / "dataset_Y.csv")
print(f"\nTotal meetings: {len(df_Y)}")

# Parse meeting_id: TICKER_YYYYQQ
df_Y['ticker'] = df_Y['meeting_id'].str.rsplit('_', n=1).str[0]
df_Y['period'] = df_Y['meeting_id'].str.rsplit('_', n=1).str[1]
df_Y['year'] = df_Y['period'].str[:4].astype(int)
df_Y['quarter'] = df_Y['period'].str[5:].astype(int)  # Extract number after 'Q'

# Approximate meeting date (mid-quarter)
def period_to_date(year, quarter):
    """Approximate meeting date: Q1=Feb15, Q2=May15, Q3=Aug15, Q4=Nov15"""
    month_map = {1: 2, 2: 5, 3: 8, 4: 11}
    return datetime(year, month_map[quarter], 15)

df_Y['meeting_date'] = df_Y.apply(lambda r: period_to_date(r['year'], r['quarter']), axis=1)

print(f"Date range: {df_Y['meeting_date'].min()} to {df_Y['meeting_date'].max()}")

# ── Step 1: Top 10 companies by meeting count ─────────────────────────────────
print("\n" + "=" * 80)
print("Step 1: Top Companies by Meeting Count")
print("=" * 80)

company_counts = df_Y['ticker'].value_counts()
top10 = company_counts.head(10)

print("\nTop 10 companies:")
for i, (ticker, count) in enumerate(top10.items(), 1):
    print(f"  {i:2d}. {ticker:10s} | {count:3d} meetings")

top10_tickers = top10.index.tolist()

# ── Step 2: Temporal coverage ──────────────────────────────────────────────────
print("\n" + "=" * 80)
print("Step 2: Temporal Coverage")
print("=" * 80)

df_top10 = df_Y[df_Y['ticker'].isin(top10_tickers)].copy()

for ticker in top10_tickers:
    sub = df_top10[df_top10['ticker'] == ticker]
    print(f"\n{ticker:10s} | {len(sub):3d} meetings | "
          f"{sub['meeting_date'].min().strftime('%Y-%m')} to "
          f"{sub['meeting_date'].max().strftime('%Y-%m')}")

    # Check for gaps
    dates = sorted(sub['meeting_date'].tolist())
    gaps = []
    for i in range(len(dates)-1):
        days_diff = (dates[i+1] - dates[i]).days
        if days_diff > 120:  # More than 4 months
            gaps.append((dates[i], dates[i+1], days_diff))

    if gaps:
        print(f"           Gaps: {len(gaps)} periods > 4 months")
        for start, end, days in gaps[:3]:  # Show first 3 gaps
            print(f"             {start.strftime('%Y-%m')} → {end.strftime('%Y-%m')} ({days} days)")

# ── Step 3: Meeting overlap analysis ───────────────────────────────────────────
print("\n" + "=" * 80)
print("Step 3: Meeting Overlap Analysis (5-day window)")
print("=" * 80)

# For each meeting, count how many other companies had meetings in past 5 days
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
        'ticker': target_ticker,
        'date': target_date,
        'n_spillover': len(other_meetings),
        'spillover_tickers': other_meetings['ticker'].tolist()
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

# ── Step 4: Effective sample size estimation ──────────────────────────────────
print("\n" + "=" * 80)
print("Step 4: Effective Sample Size for Spillover Regression")
print("=" * 80)

effective_sample = df_overlap[df_overlap['n_spillover'] > 0]
print(f"\nEffective sample size: {len(effective_sample)} observations")
print(f"  (meetings where at least 1 other company had a meeting in past 5 days)")

print(f"\nBy target company:")
for ticker in top10_tickers:
    sub = effective_sample[effective_sample['ticker'] == ticker]
    print(f"  {ticker:10s} | {len(sub):3d} observations")

# ── Step 5: Check for market cap data ─────────────────────────────────────────
print("\n" + "=" * 80)
print("Step 5: Market Cap Data Availability")
print("=" * 80)

# Check if we have stock data for these companies
stock_data_dir = Path("/home/ivyhuang/project/earningscall_full/data/sp500")
available_tickers = []
missing_tickers = []

for ticker in top10_tickers:
    ticker_dir = stock_data_dir / ticker
    if ticker_dir.exists():
        available_tickers.append(ticker)
    else:
        missing_tickers.append(ticker)

print(f"\nStock data available: {len(available_tickers)}/{len(top10_tickers)}")
if available_tickers:
    print(f"  Available: {', '.join(available_tickers)}")
if missing_tickers:
    print(f"  Missing: {', '.join(missing_tickers)}")

# ── Save results ───────────────────────────────────────────────────────────────
df_overlap.to_csv(OUTPUT_DIR / "meeting_overlap_analysis.csv", index=False)
print(f"\n✓ Saved meeting_overlap_analysis.csv")

# Save top 10 list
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

Data Availability:
  - Stock data: {len(available_tickers)}/{len(top10_tickers)} companies

Next Steps:
  1. Obtain market cap data for weighting
  2. Compute emotion scores using PLS1 coefficients
  3. Build spillover panel dataset
  4. Run regression analysis
""")

print("=" * 80)
