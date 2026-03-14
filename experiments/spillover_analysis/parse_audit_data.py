#!/usr/bin/env python3
"""
Parse audit_data.txt and build comprehensive meeting database
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import re

# ── Paths ──────────────────────────────────────────────────────────────────────
AUDIT_FILE = Path("/mnt/d/JaneHuang/voice/260126_stock_data/audit_data.txt")
DATA_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0305_pca_returns_extended")
OUTPUT_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0315_spillover")

print("=" * 80)
print("Parsing audit_data.txt for meeting dates")
print("=" * 80)

# ── Parse audit_data.txt ───────────────────────────────────────────────────────
meetings = []

with open(AUDIT_FILE, 'r') as f:
    for line in f:
        # Format: Company: TICKER | Timeline: 2021Q1: 2021-01-272021-01-27 -> ...
        if not line.strip():
            continue

        # Extract company ticker
        match_company = re.search(r'Company: (\w+)', line)
        if not match_company:
            continue
        ticker = match_company.group(1)

        # Extract all period-date pairs
        # Pattern: YYYYQQ: YYYY-MM-DDYYYY-MM-DD
        pattern = r'(\d{4}Q\d): (\d{4}-\d{2}-\d{2})\d{4}-\d{2}-\d{2}'
        matches = re.findall(pattern, line)

        for period, date_str in matches:
            try:
                meeting_date = datetime.strptime(date_str, '%Y-%m-%d')
                meetings.append({
                    'ticker': ticker,
                    'period': period,
                    'meeting_date': meeting_date,
                    'meeting_id': f"{ticker}_{period}"
                })
            except:
                pass

df_all_meetings = pd.DataFrame(meetings)
print(f"\nParsed {len(df_all_meetings)} meetings from {df_all_meetings['ticker'].nunique()} companies")
print(f"Date range: {df_all_meetings['meeting_date'].min()} to {df_all_meetings['meeting_date'].max()}")

# ── Match with dataset_Y ───────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("Matching with dataset_Y")
print("=" * 80)

df_Y = pd.read_csv(DATA_DIR / "dataset_Y.csv")
print(f"dataset_Y: {len(df_Y)} meetings")

# Merge
df_Y_with_dates = df_Y.merge(
    df_all_meetings[['meeting_id', 'meeting_date']],
    on='meeting_id',
    how='inner'
)
print(f"Matched: {len(df_Y_with_dates)} meetings")
print(f"Missing: {len(df_Y) - len(df_Y_with_dates)} meetings")

# Save
df_Y_with_dates.to_csv(OUTPUT_DIR / "dataset_Y_with_dates.csv", index=False)
print(f"\n✓ Saved dataset_Y_with_dates.csv")

# ── Top companies ──────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("Top 30 Companies by Meeting Count")
print("=" * 80)

df_Y_with_dates['ticker'] = df_Y_with_dates['meeting_id'].str.rsplit('_', n=1).str[0]
company_counts = df_Y_with_dates['ticker'].value_counts()
top30 = company_counts.head(30)

print("\nTop 30:")
for i, (ticker, count) in enumerate(top30.items(), 1):
    print(f"  {i:2d}. {ticker:10s} | {count:3d} meetings")

# Save
pd.DataFrame({
    'ticker': top30.index,
    'meeting_count': top30.values
}).to_csv(OUTPUT_DIR / "top30_companies.csv", index=False)

print("\n✓ Saved top30_companies.csv")
print("=" * 80)
