"""SITRA incident data parser.

SITRA (SITRA.TR.LAY.txt) is fixed-width positional data with a layout file.
Each field is defined in the SITRA.TR.LAY.txt file with column positions.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple, Any

import pandas as pd

logger = logging.getLogger(__name__)


def parse_sitra_layout(layout_path: str) -> List[Tuple[str, int, int]]:
    """Parse the SITRA layout file to extract field specifications.

    Args:
        layout_path: Path to SITRA.TR.LAY.txt file.

    Returns:
        List of tuples: (field_name, start_column, end_column)

    Raises:
        FileNotFoundError: If layout file does not exist.
    """
    logger.debug(f"Parsing SITRA layout file: {layout_path}")

    try:
        with open(layout_path, "r") as f:
            lines = [line.strip() for line in f.readlines()]
    except FileNotFoundError:
        logger.error(f"SITRA layout file not found: {layout_path}")
        raise

    fields = []

    for line in lines:
        if not line or line.startswith("Set") or "Field Name" in line:
            continue

        parts = line.split("\t")
        if len(parts) < 11:
            continue

        field_name = parts[1].strip()

        numeric_vals = []
        # SITRA layout has numeric columns at multiple positions that shift based on line length
        # Pattern: indices 5, 7, 9 for 10-part lines; 6, 8, 10 for 11-part; 7, 9, 11 for 12-part
        possible_indices = [7, 9, 11]  # Default for 12-part lines
        if len(parts) == 11:
            possible_indices = [6, 8, 10]
        elif len(parts) == 10:
            possible_indices = [5, 7, 9]
        elif len(parts) == 13:
            possible_indices = [8, 10, 12]

        for idx in possible_indices:
            if idx < len(parts):
                p = parts[idx]
                if p and p.strip():
                    cleaned = p.strip().rstrip("\t")
                    if cleaned.replace("-", "").isdigit():
                        numeric_vals.append(int(cleaned))
            else:
                numeric_vals.append(None)

        if not numeric_vals:
            logger.debug(f"Skipping {field_name} - no numeric columns found")
            continue

        if len(numeric_vals) >= 2 and numeric_vals[0] is not None:
            start = numeric_vals[0]
            end = numeric_vals[1]
            fields.append((field_name, start, end))

    logger.info(f"Loaded {len(fields)} fields from SITRA layout")
    return fields


def parse_sitra(
    file_path: str, layout_path: str = "SITRA.TR.LAY.txt"
) -> List[Dict[str, str]]:
    """Parse SITRA fixed-width incident data file.

    SITRA format:
    - Fixed-width positional data (no delimiters)
    - Layout defined in SITRA.TR.LAY.txt with column positions
    - Each record is one line of data

    Args:
        file_path: Path to SITRA data file (e.g., SITRA.TR.6668.txt).
        layout_path: Path to SITRA layout file (default: SITRA.TR.LAY.txt).

    Returns:
        List of dictionaries, each representing one SITRA record with field values.

    Raises:
        FileNotFoundError: If data or layout file does not exist.
    """
    logger.debug(f"Parsing SITRA file: {file_path}")

    try:
        layout_fields = parse_sitra_layout(layout_path)
    except FileNotFoundError:
        logger.error(f"SITRA layout file not found: {layout_path}")
        raise

    field_specs = [(name, start - 1, end) for name, start, end in layout_fields]

    records = []

    with open(file_path, "r") as f:
        for line_num, line in enumerate(f, 1):
            line = line.rstrip("\n\r")

            if len(line) < max(end for _, _, end in field_specs):
                logger.warning(
                    f"SITRA record {line_num} too short ({len(line)} chars), skipping"
                )
                continue

            record = {}
            for field_name, start_idx, end_idx in field_specs:
                value = line[start_idx:end_idx]
                if field_name != "CORP":
                    value = value.strip()
                record[field_name] = value if value or value == "" else None

            records.append(record)

            if line_num % 1000 == 0:
                logger.debug(f"Read {line_num} SITRA records so far...")

    logger.info(f"Loaded {len(records)} SITRA records from {file_path}")
    return records


def df_from_sitra_records(records: List[Dict[str, str]]) -> pd.DataFrame:
    """Convert SITRA records to DataFrame.

    Args:
        records: List of SITRA record dictionaries.

    Returns:
        DataFrame with one row per SITRA record and one column per field.
    """
    df = pd.DataFrame(records)

    numeric_columns = []
    for col in ["DATE", "DATAT", "SERAL", "DTEI", "DTET", "NODES", "NODAM", "NOCAP"]:
        if col in df.columns:
            numeric_columns.append(col)

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def get_sitra_summary(records: List[Dict[str, str]]) -> Dict[str, Any]:
    """Get basic statistics from SITRA data.

    Args:
        records: SITRA record list.

    Returns:
        Dictionary with summary statistics.
    """
    unique_dates = len(set(r.get("DATE", None) for r in records))
    unique_provinces = len(
        set(r.get("PRVC1", None) for r in records if r.get("PRVC1", None) is not None)
    )

    date_min = None
    date_max = None
    for r in records:
        date_str = r.get("DATE", None)
        if date_str and len(date_str) == 6:
            try:
                year_code = int(date_str[:2])
                year = 1900 + year_code
                if date_min is None or year < date_min:
                    date_min = year
                if date_max is None or year > date_max:
                    date_max = year
            except (ValueError, TypeError):
                pass

    if date_min is None:
        date_min = 1966
    if date_max is None:
        date_max = 1966

    return {
        "total_records": len(records),
        "unique_dates": unique_dates,
        "unique_provinces": unique_provinces,
        "dates_range": f"{date_min} to {date_max}",
    }
