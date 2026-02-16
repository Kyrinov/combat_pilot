"""TIRSA incident data parser.

TIRSA (RG330.TIRSA.Y6773.txt) is pipe-delimited data with a header row.
Each row represents a combat incident with date, location, casualties.
"""

from __future__ import annotations

import logging

import pandas as pd

from typing import List, Dict, Any

logger = logging.getLogger(__name__)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from column names.

    Args:
        df: DataFrame with column names possibly containing whitespace.

    Returns:
        DataFrame with cleaned column names.
    """
    df.columns = df.columns.str.strip()
    return df


def coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Convert columns that should be numeric to appropriate types.

    Args:
        df: DataFrame with columns possibly containing numeric strings.

    Returns:
        DataFrame with numeric columns converted to appropriate types.
    """
    numeric_columns = [
        "Message Year and Month",
        "Message Week",
        "Incident Number",
        "Corps Area",
        "Province",
        "District",
        "Village",
        "Hamlet",
        "Year",
        "Month",
        "Day",
        "Time of Day",
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce", downcast="integer")

    return df


def parse_tirsa(file_path: str) -> pd.DataFrame:
    """Parse TIRSA pipe-delimited incident data file.

    TIRSA format:
    - Pipe-delimited (|) fields
    - Header row with column names
    - Numeric conversion for date/time/incident columns

    Args:
        file_path: Path to TIRSA file (e.g., data/raw/RG330.TIRSA.Y6773.txt).

    Returns:
        DataFrame with TIRSA records where each row is one incident.

    Raises:
        FileNotFoundError: If file does not exist.
        pd.errors.EmptyDataError: If file is empty.
        ValueError: If file format is invalid.
    """
    logger.debug(f"Parsing TIRSA file: {file_path}")

    try:
        df = pd.read_csv(
            file_path, sep="|", dtype=str, encoding="ascii", on_bad_lines="skip"
        )
    except FileNotFoundError:
        logger.error(f"TIRSA file not found: {file_path}")
        raise
    except pd.errors.EmptyDataError:
        logger.error(f"TIRSA file is empty: {file_path}")
        raise ValueError(f"File is empty: {file_path}") from None

    if df.empty:
        logger.warning(f"TIRSA file has no records: {file_path}")
        return df

    df = clean_column_names(df)
    df = coerce_numeric(df)

    logger.info(
        f"Loaded {len(df)} TIRSA records from {file_path}. "
        f"Columns: {list(df.columns[:10])}..."
    )

    return df


def get_tirsa_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Get basic statistics from TIRSA data.

    Args:
        df: TIRSA DataFrame.

    Returns:
        Dictionary with summary statistics.
    """
    corps_areas = len(df["Corps Area"].unique())
    provinces = len(df["Province"].unique())

    year_min = df["Year"].min().item() if "Year" in df.columns else 1967
    year_max = df["Year"].max().item() if "Year" in df.columns else 1967

    return {
        "total_incidents": int(len(df)),
        "corps_areas": int(corps_areas),
        "provinces": int(provinces),
        "dates_range": f"{year_min} to {year_max}",
    }
