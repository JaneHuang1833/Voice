#!/usr/bin/env python3
"""
Continue Q&A segment extraction for remaining meetings
Skip meetings that already have output files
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
        logging.FileHandler('/home/ivyhuang/project/earningscall_full/experiment/0301_QA分割/split_qa_segments_full.log', mode='a'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Paths
METADATA_PATH = Path("/home/ivyhuang/project/earningscall_full/data/sp500")
FEATURES_PATH = Path("/mnt/e/sp500_emotions")
SKIPPED_LOG = Path("/home/ivyhuang/project/earningscall_full/experiment/0301_QA分割/skipped_meetings_full.log")


def find_all_meetings() -> List[Tuple[str, str, str]]:
    """Scan E drive and return all meetings."""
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
            period = period_dir.name

            if len(period) >= 6:
                year = period[:4]
                quarter = period[4:]

                feature_file = period_dir / f"{ticker}_{period}_full_audio_normalized_emotion.csv"
                if feature_file.exists():
                    meetings.append((ticker, year, quarter))

    logger.info(f"Found {len(meetings)} total meetings")
    return meetings


def is_already_processed(ticker: str, year: str, quarter: str) -> bool:
    """Check if meeting already has output files."""
    period = f"{year}{quarter}"
    output_dir = FEATURES_PATH / ticker / period

    a_file = output_dir / f"{ticker}_{period}_a_segments.csv"
    q_file = output_dir / f"{ticker}_{period}_q_segments.csv"

    # Consider processed if at least one output file exists
    return a_file.exists() or q_file.exists()


def load_metadata(ticker: str, year: str, quarter: str) -> Optional[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Load metadata files."""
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
    """Compute Q and A segment time ranges."""
    qa_filtered = qa_df[qa_df['type'].isin(['q', 'a'])].copy()

    if len(qa_filtered) == 0:
        return [], []

    qa_filtered = qa_filtered.sort_values('start_time').reset_index(drop=True)

    q_segments = []
    a_segments = []

    for i, row in qa_filtered.iterrows():
        start_sec = row['start_time']

        if i < len(qa_filtered) - 1:
            end_sec = qa_filtered.iloc[i + 1]['start_time']
        else:
            end_sec = max_end_time

        segment = (start_sec, end_sec, row['speakername'], row['designation'])

        if row['type'] == 'q':
            q_segments.append(segment)
        else:
            a_segments.append(segment)

    return q_segments, a_segments


def slice_features(feature_df: pd.DataFrame, segments: List,
                   ticker: str, year: str, quarter: str,
                   meeting_date: str, meeting_time: str) -> pd.DataFrame:
    """Slice feature data for segments."""
    all_rows = []

    for start_sec, end_sec, speakername, designation in segments:
        start_floor = math.floor(start_sec)
        end_ceil = math.ceil(end_sec)

        mask = (feature_df['Start(s)'] >= start_floor) & (feature_df['End(s)'] <= end_ceil)
        segment_rows = feature_df[mask].copy()

        if len(segment_rows) == 0:
            continue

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
    """Process a single meeting."""
    period = f"{year}{quarter}"
    logger.info(f"Processing {ticker} {period}...")

    metadata = load_metadata(ticker, year, quarter)
    if metadata is None:
        msg = f"Missing metadata files for {ticker} {period}"
        skipped_log_file.write(msg + "\n")
        return False

    meta_df, qa_df = metadata

    qa_filtered = qa_df[qa_df['type'].isin(['q', 'a'])]
    if len(qa_filtered) == 0:
        msg = f"No Q/A rows in {ticker} {period}"
        skipped_log_file.write(msg + "\n")
        return False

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

    max_end_time = feature_df['End(s)'].max()
    q_segments, a_segments = compute_segments(qa_df, max_end_time)

    if len(q_segments) == 0 and len(a_segments) == 0:
        msg = f"No valid Q/A segments for {ticker} {period}"
        skipped_log_file.write(msg + "\n")
        return False

    meeting_date = meta_df.iloc[0]['meeting_date2']
    meeting_time = meta_df.iloc[0]['time']

    if len(q_segments) > 0:
        q_df = slice_features(feature_df, q_segments, ticker, year, quarter,
                             meeting_date, meeting_time)
        if len(q_df) > 0:
            output_file = FEATURES_PATH / ticker / period / f"{ticker}_{period}_q_segments.csv"
            q_df.to_csv(output_file, index=False)
            logger.info(f"  ✓ Saved {len(q_df)} Q segment rows")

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
    """Main execution."""
    logger.info("="*80)
    logger.info("Continuing Q&A segment extraction - ALL REMAINING MEETINGS")
    logger.info("="*80)

    all_meetings = find_all_meetings()

    if len(all_meetings) == 0:
        logger.error("No meetings found")
        return

    # Filter to unprocessed meetings
    unprocessed = [(t, y, q) for t, y, q in all_meetings if not is_already_processed(t, y, q)]

    logger.info(f"Total meetings: {len(all_meetings)}")
    logger.info(f"Already processed: {len(all_meetings) - len(unprocessed)}")
    logger.info(f"Remaining to process: {len(unprocessed)}")

    if len(unprocessed) == 0:
        logger.info("All meetings already processed!")
        return

    processed_count = 0
    skipped_count = 0

    with open(SKIPPED_LOG, 'a') as skipped_log_file:
        for i, (ticker, year, quarter) in enumerate(unprocessed):
            if (i + 1) % 100 == 0:
                logger.info(f"=" * 60)
                logger.info(f"PROGRESS: {i+1}/{len(unprocessed)} ({100*(i+1)/len(unprocessed):.1f}%)")
                logger.info(f"Processed: {processed_count}, Skipped: {skipped_count}")
                logger.info(f"=" * 60)

            success = process_meeting(ticker, year, quarter, skipped_log_file)
            if success:
                processed_count += 1
            else:
                skipped_count += 1

    logger.info("="*80)
    logger.info(f"Complete: {processed_count} processed, {skipped_count} skipped")
    logger.info("="*80)


if __name__ == "__main__":
    main()
