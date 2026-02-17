from __future__ import annotations

import io
import tempfile
import os

import pytest
import pandas as pd

from src.data.parsers.tirsa_parser import parse_tirsa


def test_parse_tirsa_sample():
    """Parse the TIRSA sample fixture file.

    Should return a DataFrame with the correct structure after cleaning
    and type coercion.
    """
    df = parse_tirsa("tests/fixtures/tirsa_sample.txt")

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 5

    required_columns = [
        "Year",
        "Month",
        "Day",
        "Time of Day",
        "Means Used Code",
        "Enemy Action Code",
    ]

    for col in required_columns:
        assert col in df.columns, f"Missing required column: {col}"

    assert df["Year"].dtype in ["int8", "int16", "int64", "Int64", "float64"]
    assert df["Month"].dtype in ["int8", "int16", "int64", "Int64", "float64"]
    assert df["Day"].dtype in ["int8", "int16", "int64", "Int64", "float64"]


def test_parse_tirsa_first_row():
    """Parse and verify the first row has correct data values."""
    df = parse_tirsa("tests/fixtures/tirsa_sample.txt")

    first_row = df.iloc[0]
    assert first_row["Year"] == 66
    assert first_row["Month"] == 6
    assert first_row["Day"] == 18
    assert first_row["Time of Day"] == 2200
    assert first_row["Means Used Code"] == "90"
    assert first_row["Enemy Action Code"] == "21"


def test_tirsa_has_many_records():
    """Verify the parser can handle many records."""
    df = parse_tirsa("tests/fixtures/tirsa_sample.txt")
    assert len(df) >= 5
    assert df["Year"].max() == 66 or df["Year"].max() > 1960


def test_parse_empty_file_fails():
    """Test that empty file raises ValueError."""
    import sys

    mock_empty = io.StringIO("")
    import tempfile

    with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
        temp_path = f.name
        f.write("")

    try:
        with pytest.raises(ValueError):
            parse_tirsa(temp_path)
    finally:
        import os

        os.unlink(temp_path)
