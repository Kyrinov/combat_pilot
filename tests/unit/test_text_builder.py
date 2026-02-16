"""Tests for text builder module.

Tests that parsed incident records are converted to natural language text
suitable for embedding.
"""

from __future__ import annotations

import pytest
import pandas as pd
from src.data.processors.text_builder import (
    build_text_from_tirsa_record,
    build_text_from_sitra_record,
    build_text_chunks,
)


class TestBuildTextFromTIRSARecord:
    """Tests for TIRSA record text building."""

    def test_basic_record(self):
        """Test text building from basic TIRSA record."""
        record = {
            "Message Year and Month": "6710",
            "Incident Number": "0001",
            "Corps Area": "1",
            "Province": "02",
            "District": "05",
            "Year": "67",
            "Month": "09",
            "Day": "18",
            "Time of Day": "2200",
            "UTM Coordinates": "YD986057",
            "Means Used Code": "90",
            "Enemy Action Code": "21",
            "Count of Killed, Wounded, Damaged, or Destroyed": "004",
        }

        text = build_text_from_tirsa_record(record)

        assert "On 1967-09-18" in text
        assert "Incident 0001" in text

    def test_record_with_casualties(self):
        """Test text building from TIRSA record with casualties."""
        record = pd.Series(
            {
                "Message Year and Month": "6710",
                "Incident Number": "0002",
                "Year": "67",
                "Month": "09",
                "Day": "19",
                "Time of Day": "2130",
                "UTM Coordinates": "YD646445",
                "Means Used Code": "10",
                "Enemy Action Code": "10",
                "Count of Killed, Wounded, Damaged, or Destroyed": "002",
            }
        )

        text = build_text_from_tirsa_record(record)

        assert "On 1967-09-19" in text
        assert "Casualties reported" in text

    def test_record_with_partial_date(self):
        """Test text building from TIRSA record with only year and month."""
        record = pd.Series(
            {
                "Message Year and Month": "6710",
                "Incident Number": "0003",
                "Year": "67",
                "Month": "09",
            }
        )

        text = build_text_from_tirsa_record(record)

        assert "On 1967-09" in text
        assert "Incident 0003" in text

    def test_record_with_location(self):
        """Test text building from TIRSA record with location details."""
        record = {
            "Message Year and Month": "6710",
            "Incident Number": "0004",
            "Corps Area": "1",
            "Province": "02",
            "District": "05",
            "Year": "67",
            "Month": "09",
            "Day": "21",
            "Time of Day": "0900",
            "UTM Coordinates": "   ",
        }

        text = build_text_from_tirsa_record(record)

        assert "Corps 1" in text
        assert "Province 02" in text
        assert "District 05" in text

    def test_record_without_casualties(self):
        """Test text building from TIRSA record with no casualties."""
        record = {
            "Message Year and Month": "6710",
            "Incident Number": "0005",
            "Year": "67",
            "Month": "09",
            "Day": "22",
            "Time of Day": "2200",
            "UTM Coordinates": "YD988146",
            "Means Used Code": "90",
            "Enemy Action Code": "20",
        }

        text = build_text_from_tirsa_record(record)

        assert "On 1967-09-22" in text
        assert "Incident 0005" in text
        assert "Casualties reported" not in text


class TestBuildTextFromSITRARecord:
    """Tests for SITRA record text building."""

    def test_basic_record(self):
        """Test text building from basic SITRA record."""
        record = {
            "DATE": "660520",
            "CORP": " ",
            "PRVC1": " ",
            "TYPAT": "CB",
            "BNID": "   ",
            "NODES": "00320",
        }

        text = build_text_from_sitra_record(record)

        assert "Date: 66" in text

    def test_record_with_casualties(self):
        """Test text building from SITRA record with casualty info."""
        record = {
            "DATE": "660731",
            "CORP": "2",
            "PRVC1": " ",
            "NODES": "00040",
            "NODAM": "00010",
        }

        text = build_text_from_sitra_record(record)

        assert "Date: 66" in text
        assert "Region: 2" in text

    def test_record_with_unit_info(self):
        """Test text building from SITRA record with unit details."""
        record = {
            "DATE": "660520",
            "CORP": "1",
            "PRVC1": "21",
            "TYPAT": "CB",
            "SMTH": " ",
            "BNID": "10321",
            "BRDES": "  A1B",
        }

        text = build_text_from_sitra_record(record)

        assert "Region: 1" in text
        assert "Action type: CB" in text
        assert "Battalion 10321" in text
        assert "Brigade A1B" in text

    def test_record_with_objective(self):
        """Test text building from SITRA record with objective."""
        record = {
            "DATE": "660731",
            "CORP": " ",
            "TYPAT": "CO",
            "OBJEC": "AB",
            "Objective": "ABC",
        }

        text = build_text_from_sitra_record(record)

        assert "Date: 66" in text
        assert "Action type: CO" in text
        assert "Objective: AB" in text

    def test_record_without_casualties(self):
        """Test text building from SITRA record with no casualties."""
        record = {
            "DATE": "660520",
            "CORP": "3",
            "PRVC1": " ",
            "UTM": "00000000",
        }

        text = build_text_from_sitra_record(record)

        assert "Date: 66" in text
        assert "Region: 3" in text
        assert "Casualties —" not in text


class TestBuildTextChunks:
    """Tests for text chunk building from multiple records."""

    def test_build_tirsa_chunks(self):
        """Test building text chunks from TIRSA records (pandas Series)."""
        tirsa_records = [
            {
                "Message Year and Month": "6710",
                "Incident Number": "0001",
                "Year": "67",
                "Month": "09",
                "Day": "18",
            },
            {
                "Message Year and Month": "6710",
                "Incident Number": "0002",
                "Year": "67",
                "Month": "09",
                "Day": "19",
            },
        ]

        # TIRSA requires pandas Series, not dicts
        tirsa_series_records = [pd.Series(rec) for rec in tirsa_records]
        chunks = build_text_chunks(tirsa_series_records, source_type="TIRSA")

        assert len(chunks) == 2
        assert all("text" in chunk for chunk in chunks)
        assert all("metadata" in chunk for chunk in chunks)
        assert all(chunk["metadata"]["source"] == "TIRSA" for chunk in chunks)

    def test_build_sitra_chunks(self):
        """Test building text chunks from SITRA records."""
        sitra_records = [
            {
                "DATE": "660520",
                "CORP": "1",
                "UTM": "12345678",
            },
            {
                "DATE": "660731",
                "CORP": "2",
                "UTM": "87654321",
            },
        ]

        chunks = build_text_chunks(sitra_records, source_type="SITRA")

        assert len(chunks) == 2
        assert all("text" in chunk for chunk in chunks)
        assert all("metadata" in chunk for chunk in chunks)
        assert all(chunk["metadata"]["source"] == "SITRA" for chunk in chunks)

    def test_build_chunks_with_metadata(self):
        """Test that metadata is correctly populated."""
        tirsa_records = [
            pd.Series(
                {
                    "Message Year and Month": "6710",
                    "Incident Number": "1234",
                    "Year": "67",
                    "Month": "09",
                    "Corps Area": "1",
                    "Province": "02",
                    "UTM Coordinates": "YD123456",
                }
            )
        ]

        chunks = build_text_chunks(tirsa_records, source_type="TIRSA")

        assert len(chunks) == 1
        chunk = chunks[0]
        assert chunk["metadata"]["incident_id"] == "1234"
        assert chunk["metadata"]["corps"] == "1"
        assert chunk["metadata"]["utm"] == "YD123456"

    def test_build_chunks_with_nonexistent_source(self):
        """Test that ValueError is raised for unsupported source type."""
        with pytest.raises(ValueError, match="Unknown source_type"):
            build_text_chunks([{"date": "2021"}], source_type="VIRSA")

    def test_build_chunks_from_mixed_invalid_source(self):
        """Test that build_text_chunks rejects invalid record types."""
        with pytest.raises(ValueError, match="is not a dict or pandas Series"):
            build_text_chunks([42], source_type="TIRSA")

        with pytest.raises(ValueError, match="is not a dict or pandas Series"):
            build_text_chunks(["a bare string"], source_type="SITRA")
