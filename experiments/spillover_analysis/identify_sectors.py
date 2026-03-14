#!/usr/bin/env python3
"""
Sector Analysis: Identify sectors for Top 30 companies
"""

import pandas as pd
from pathlib import Path

OUTPUT_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0315_spillover")

# Top 30 companies
top30 = pd.read_csv(OUTPUT_DIR / "top30_companies.csv")['ticker'].tolist()

# Manual sector classification (based on common knowledge)
# You can verify/update these
sectors = {
    # Technology
    'AAPL': 'Technology',
    'MSFT': 'Technology',
    'META': 'Technology',
    'TSLA': 'Technology',  # or Consumer Discretionary
    'CSCO': 'Technology',
    'SNPS': 'Technology',
    'MU': 'Technology',
    'NDAQ': 'Financials',  # Exchange

    # Financials
    'JPM': 'Financials',
    'MS': 'Financials',
    'BLK': 'Financials',
    'AXP': 'Financials',
    'MA': 'Financials',
    'BEN': 'Financials',

    # Healthcare
    'CI': 'Healthcare',
    'ZTS': 'Healthcare',
    'MDT': 'Healthcare',
    'BSX': 'Healthcare',
    'REGN': 'Healthcare',

    # Consumer
    'MCD': 'Consumer',
    'TJX': 'Consumer',
    'LOW': 'Consumer',
    'DIS': 'Consumer',
    'MDLZ': 'Consumer',
    'PG': 'Consumer',
    'AMZN': 'Consumer',  # or Technology

    # Industrials/Defense
    'LDOS': 'Industrials',
    'LMT': 'Industrials',

    # Real Estate
    'PLD': 'Real Estate',

    # Energy
    'VLO': 'Energy'
}

# Create sector mapping
sector_df = pd.DataFrame({
    'ticker': list(sectors.keys()),
    'sector': list(sectors.values())
})

# Count by sector
sector_counts = sector_df['sector'].value_counts()

print("=" * 80)
print("Sector Classification for Top 30 Companies")
print("=" * 80)

print("\nSector Distribution:")
for sector, count in sector_counts.items():
    tickers = sector_df[sector_df['sector'] == sector]['ticker'].tolist()
    print(f"\n{sector} ({count} companies):")
    print(f"  {', '.join(tickers)}")

# Save
sector_df.to_csv(OUTPUT_DIR / "company_sectors.csv", index=False)
print(f"\n✓ Saved company_sectors.csv")

# Identify sectors with enough companies for analysis
print("\n" + "=" * 80)
print("Sectors for Spillover Analysis")
print("=" * 80)

min_companies = 4  # Need at least 4 companies for meaningful spillover
viable_sectors = sector_counts[sector_counts >= min_companies].index.tolist()

print(f"\nViable sectors (≥{min_companies} companies):")
for sector in viable_sectors:
    count = sector_counts[sector]
    tickers = sector_df[sector_df['sector'] == sector]['ticker'].tolist()
    print(f"  {sector:15s}: {count} companies - {', '.join(tickers)}")

print("\n" + "=" * 80)
