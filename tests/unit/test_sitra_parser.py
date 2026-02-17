from __future__ import annotations

import tempfile
import os
from unittest.mock import patch

import pytest
from distutils.version import LooseVersion

import pandas as pd

from src.data.parsers.sitra_parser import (
    parse_sitra,
    parse_sitra_layout,
    df_from_sitra_records,
    get_sitra_summary,
)


def test_parse_sitra_layout():
    """Parse the SITRA layout file and extract field specifications."""
    fields = parse_sitra_layout("SITRA.TR.LAY.txt")

    assert len(fields) > 0

    # Check a few known fields
    expected_fields = ["DATE", "DATAT", "SERAL", "CORP", "CNTRY", "PRVC1", "UTM"]
    found_fields = [name for name, _, _ in fields]

    for field in expected_fields:
        assert field in found_fields, f"Missing field: {field}"

    # DATE should be columns 1-6
    date_spec = [spec for spec in fields if spec[0] == "DATE"]
    assert len(date_spec) == 1
    assert date_spec[0][1] == 1
    assert date_spec[0][2] == 6

    # CORP should be column 11
    corp_spec = [spec for spec in fields if spec[0] == "CORP"]
    assert len(corp_spec) == 1
    assert corp_spec[0][1] == 11
    assert corp_spec[0][2] == 11

    print(f"Found {len(fields)} fields in layout")


def test_parse_sitra_sample():
    """Parse the SITRA sample fixture file.

    Should return a list of 5 records with the correct field values.
    """
    records = parse_sitra("tests/fixtures/sitra_sample.txt", "SITRA.TR.LAY.txt")

    assert isinstance(records, list)
    assert len(records) >= 5

    # Check first record has expected fields
    first_record = records[0]
    assert "DATE" in first_record
    assert first_record["DATE"] == "660520"
    assert "DATAT" in first_record
    assert first_record["DATAT"] == "W"
    assert "SERAL" in first_record
    assert first_record["SERAL"] == "003"
    assert "CORP" in first_record
    assert first_record["CORP"] in [" ", "1", "2", "3", ""]
    assert "PRVC1" in first_record
    assert first_record["PRVC1"] in [" ", "1", "2", "3", ""]
    assert "CNTRY" in first_record
    assert first_record["CNTRY"] == "VS"


def test_parse_sitra_has_many_records():
    """Verify the parser can handle many records."""
    records = parse_sitra("tests/fixtures/sitra_sample.txt", "SITRA.TR.LAY.txt")
    assert len(records) >= 5

    total_dates = sum(1 for r in records if r.get("DATE"))
    assert total_dates > 0


def test_df_from_sitra_records():
    """Convert SITRA records to DataFrame and verify types."""
    records = parse_sitra("tests/fixtures/sitra_sample.txt", "SITRA.TR.LAY.txt")
    df = df_from_sitra_records(records)

    assert isinstance(df, pd.DataFrame)
    assert len(df) >= 5

    required_columns = [
        "DATE",
        "DATAT",
        "SERAL",
        "CNTRY",
        "CORP",
        "PRVC1",
        "UTM",
    ]

    for col in required_columns:
        assert col in df.columns, f"Missing required column: {col}"

    assert df["DATE"].dtype in ["int64", "Int64"]


def test_parse_empty_file():
    """Test that parsing empty file returns empty list."""
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
        temp_path = f.name
        f.write("")

    try:
        records = parse_sitra(temp_path, "SITRA.TR.LAY.txt")
        assert records == []
    finally:
        os.unlink(temp_path)


def test_get_sitra_summary():
    """Test get_sitra_summary function."""
    records = parse_sitra("tests/fixtures/sitra_sample.txt", "SITRA.TR.LAY.txt")
    summary = get_sitra_summary(records)

    assert isinstance(summary, dict)
    assert "total_records" in summary
    assert "unique_dates" in summary
    assert "unique_provinces" in summary
    assert "dates_range" in summary

    assert summary["total_records"] >= 5
    assert summary["dates_range"] in ["1966 to 1966", "1966 to 1967", "1967 to 1967"]


def test_parse_sitra_with_missing_layout():
    """Test that FileNotFoundError is raised if layout file is missing."""
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
        temp_path = f.name
        f.write("test content")

    try:
        with pytest.raises(FileNotFoundError):
            parse_sitra(temp_path, "nonexistent_layout.txt")
    finally:
        os.unlink(temp_path)
