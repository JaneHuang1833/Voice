#!/usr/bin/env python3
"""
Split earnings call audio features into Q&A segments - E Drive Full Dataset
Process all 8219 meetings on E drive
"""

import pandas as pd
from pathlib import Path
import logging
from typing import List, Tuple, Optional
import math
import sys

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('split_qa_segments_full.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Paths - E Drive
METADATA_PATH = Path("/home/ivyhuang/project/earningscall_full/data/sp500")
FEATURES_PATH = Path("/mnt/e/sp500_emotions")
SKIPPED_LOG = Path("skipped_meetings_full.log")


def find_all_meetings() -> List[Tuple[str, str, str]]:
    """
    Scan the E drive features folder and return list of (ticker, year, quarter) tuples.
    """
    meetings = []

    if not FEATURES_PATH.exists():
        logger.error(f"Features path does not exist: {FEATURES_PATH}")
        return meetings

    for ticker_dir in FEATURES_PATH.iterdir():
        if not ticker_dir.is_dir():
            continue
        ticker = ticker_dir.name.upper()

        for period_dir in ticker_dir.iterdir():
            if not period_dir.is_dir():
                continue
            period = period_dir.name  # e.g., "2021Q2"

            # Parse year and quarter
            if len(period) >= 6:  # e.g., "2021Q2"
                year = period[:4]
                quarter = period[4:]  # "Q2"

                # Check if feature CSV exists
                feature_file = period_dir / f"{ticker}_{period}_full_audio_normalized_emotion.csv"
                if feature_file.exists():
                    meetings.append((ticker, year, quarter))

    logger.info(f"Found {len(meetings)} total meetings")
    return meetings


def load_metadata(ticker: str, year: str, quarter: str) -> Optional[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Load _meta.csv and _qa_type.csv for a given meeting.
    Returns (meta_df, qa_df) or None if files are missing.
    """
    period = f"{year}{quarter}"
    meta_dir = METADATA_PATH / ticker / period

    meta_file = meta_dir / f"{ticker}_{period}_meta.csv"
    qa_file = meta_dir / f"{ticker}_{period}_qa_type.csv"

    if not meta_file.exists() or not qa_file.exists():
        return None

    try:
        meta_df = pd.read_csv(meta_file)
        qa_df = pd.read_csv(qa_file, sep='\x01')
        return meta_df, qa_df
    except Exception as e:
        logger.error(f"Error loading metadata for {ticker} {period}: {e}")
        return None


def compute_segments(qa_df: pd.DataFrame, max_end_time: float) -> Tuple[List, List]:
    """
    Compute Q and A segment time ranges.
    Returns (q_segments, a_segments) where each is a list of
    (start_sec, end_sec, speakername, designation) tuples.
    """
    # Filter to Q and A rows only
    qa_filtered = qa_df[qa_df['type'].isin(['q', 'a'])].copy()

    if len(qa_filtered) == 0:
        return [], []

    # Sort by start_time
    qa_filtered = qa_filtered.sort_values('start_time').reset_index(drop=True)

    q_segments = []
    a_segments = []

    for i, row in qa_filtered.iterrows():
        start_sec = row['start_time']

        # End time is the start of the next segment, or max_end_time for the last one
        if i < len(qa_filtered) - 1:
            end_sec = qa_filtered.iloc[i + 1]['start_time']
        else:
            end_sec = max_end_time

        segment = (start_sec, end_sec, row['speakername'], row['designation'])

        if row['type'] == 'q':
            q_segments.append(segment)
        else:  # type == 'a'
            a_segments.append(segment)

    return q_segments, a_segments


def slice_features(feature_df: pd.DataFrame, segments: List,
                   ticker: str, year: str, quarter: str,
                   meeting_date: str, meeting_time: str) -> pd.DataFrame:
    """
    Slice feature data for given segments and add metadata columns.
    """
    all_rows = []

    for start_sec, end_sec, speakername, designation in segments:
        # Filter rows where Start(s) >= floor(start_sec) AND End(s) <= ceil(end_sec)
        start_floor = math.floor(start_sec)
        end_ceil = math.ceil(end_sec)

        mask = (feature_df['Start(s)'] >= start_floor) & (feature_df['End(s)'] <= end_ceil)
        segment_rows = feature_df[mask].copy()

        if len(segment_rows) == 0:
            continue

        # Add metadata columns
        segment_rows['ticker'] = ticker
        segment_rows['year'] = year
        segment_rows['quarter'] = quarter
        segment_rows['meeting_date'] = meeting_date
        segment_rows['meeting_time'] = meeting_time
        segment_rows['speakername'] = speakername
        segment_rows['designation'] = designation
        segment_rows['seg_start_time'] = start_sec
        segment_rows['seg_end_time'] = end_sec

        all_rows.append(segment_rows)

    if len(all_rows) == 0:
        return pd.DataFrame()

    return pd.concat(all_rows, ignore_index=True)


def process_meeting(ticker: str, year: str, quarter: str, skipped_log_file) -> bool:
    """
    Process a single meeting: load data, compute segments, slice features, save outputs.
    Returns True if successful, False if skipped.
    """
    period = f"{year}{quarter}"
    logger.info(f"Processing {ticker} {period}...")

    # Load metadata
    metadata = load_metadata(ticker, year, quarter)
    if metadata is None:
        msg = f"Missing metadata files for {ticker} {period}"
        skipped_log_file.write(msg + "\n")
        return False

    meta_df, qa_df = metadata

    # Check for Q/A rows
    qa_filtered = qa_df[qa_df['type'].isin(['q', 'a'])]
    if len(qa_filtered) == 0:
        msg = f"No Q/A rows in {ticker} {period}"
        skipped_log_file.write(msg + "\n")
        return False

    # Load feature CSV from E drive (uses comma separator)
    feature_file = FEATURES_PATH / ticker / period / f"{ticker}_{period}_full_audio_normalized_emotion.csv"
    if not feature_file.exists():
        msg = f"Missing feature file for {ticker} {period}"
        skipped_log_file.write(msg + "\n")
        return False

    try:
        feature_df = pd.read_csv(feature_file)
    except Exception as e:
        msg = f"Error loading feature file for {ticker} {period}: {e}"
        logger.error(msg)
        skipped_log_file.write(msg + "\n")
        return False

    # Get max end time from features
    max_end_time = feature_df['End(s)'].max()

    # Compute segments
    q_segments, a_segments = compute_segments(qa_df, max_end_time)

    if len(q_segments) == 0 and len(a_segments) == 0:
        msg = f"No valid Q/A segments for {ticker} {period}"
        skipped_log_file.write(msg + "\n")
        return False

    # Get meeting date and time
    meeting_date = meta_df.iloc[0]['meeting_date2']
    meeting_time = meta_df.iloc[0]['time']

    # Slice features for Q segments
    if len(q_segments) > 0:
        q_df = slice_features(feature_df, q_segments, ticker, year, quarter,
                             meeting_date, meeting_time)
        if len(q_df) > 0:
            output_file = FEATURES_PATH / ticker / period / f"{ticker}_{period}_q_segments.csv"
            q_df.to_csv(output_file, index=False)
            logger.info(f"  ✓ Saved {len(q_df)} Q segment rows")

    # Slice features for A segments
    if len(a_segments) > 0:
        a_df = slice_features(feature_df, a_segments, ticker, year, quarter,
                             meeting_date, meeting_time)
        if len(a_df) > 0:
            output_file = FEATURES_PATH / ticker / period / f"{ticker}_{period}_a_segments.csv"
            a_df.to_csv(output_file, index=False)
            logger.info(f"  ✓ Saved {len(a_df)} A segment rows")

    logger.info(f"  ✓ {ticker} {period} completed successfully")
    return True


def main():
    """Main execution function."""
    logger.info("="*80)
    logger.info("Starting Q&A segment extraction - SAMPLED 4000 MEETINGS")
    logger.info("="*80)

    # Find all meetings
    all_meetings = find_all_meetings()

    if len(all_meetings) == 0:
        logger.error("No meetings found")
        return

    # Sample 4000 meetings
    import random
    random.seed(42)
    sample_size = min(4000, len(all_meetings))
    all_meetings = random.sample(all_meetings, sample_size)

    logger.info(f"Processing {sample_size} meetings (sampled from {len(all_meetings)} total)")

    # Process meetings
    processed_count = 0
    skipped_count = 0

    with open(SKIPPED_LOG, 'w') as skipped_log_file:
        for i, (ticker, year, quarter) in enumerate(all_meetings):
            if (i + 1) % 100 == 0:
                logger.info(f"=" * 60)
                logger.info(f"PROGRESS: {i+1}/{len(all_meetings)} meetings ({100*(i+1)/len(all_meetings):.1f}%)")
                logger.info(f"Processed: {processed_count}, Skipped: {skipped_count}")
                logger.info(f"=" * 60)

            success = process_meeting(ticker, year, quarter, skipped_log_file)
            if success:
                processed_count += 1
            else:
                skipped_count += 1

    logger.info("="*80)
    logger.info(f"Processing complete: {processed_count} processed, {skipped_count} skipped")
    logger.info(f"Skipped meetings logged to {SKIPPED_LOG}")
    logger.info("="*80)


if __name__ == "__main__":
    main()
