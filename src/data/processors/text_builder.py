"""Text builder for converting parsed incident records into format suitable for embedding.

This module transforms structured data (TIRSA, SITRA) into natural language descriptions
that capture key tactical facts in a readable format. Each record becomes one text chunk.

The text is designed for semantic similarity matching by embedding models.
"""

from __future__ import annotations

from typing import Any, Sequence

import pandas as pd


def build_text_from_tirsa_record(record: Any) -> str:
    """Build natural language text from a TIRSA record.

    Args:
        record: Any parsed TIRSA record object (dict or pandas Series expected).

    Returns:
        Natural language description of the incident suitable for embedding.
    """
    if isinstance(record, pd.Series):
        record = record.to_dict()

    year = record.get("Year", "")
    month = record.get("Month", "")
    day = record.get("Day", "")

    UTM = record.get("UTM Coordinates", "")
    corps = record.get("Corps Area", "")
    province = record.get("Province", "")
    district = record.get("District", "")

    if year and month:
        if day:
            date_str = f"19{year}-{month}-{day}"
        else:
            date_str = f"19{year}-{month}"
    else:
        date_str = f"19{year or 'Unknown'}"

    if corps:
        corps_str = f"Corps {corps}"
    else:
        corps_str = ""

    province_str = f"Province {province}" if province else ""

    location = []
    if corps_str:
        location.append(corps_str)
    if province_str:
        location.append(province_str)
    if district:
        location.append(f"District {district}")

    location_text = " in " + ", ".join(location) if location else ""

    incident_id = record.get("Incident Number", "")
    means_code = record.get("Means Used Code", "")
    action_code = record.get("Enemy Action Code", "")
    casualty_count = record.get("Count of Killed, Wounded, Damaged, or Destroyed", "")

    text = f"On {date_str} at {UTM}{location_text}: Incident {incident_id} — Means code {means_code}, Action code {action_code}."

    if casualty_count and str(casualty_count).strip():
        try:
            casualty_int = int(str(casualty_count).strip())
            if casualty_int > 0:
                text += f" Casualties reported: {casualty_int}."
        except ValueError:
            pass

    return text


def build_text_from_sitra_record(record: Any) -> str:
    """Build natural language text from a SITRA record.

    Args:
        record: Any parsed SITRA record object.

    Returns:
        Natural language description of the incident suitable for embedding.
    """
    date_str = record.get("DATE", "")
    corps = record.get("CORP", "")
    province = record.get("PRVC1", "")

    type_at = record.get("TYPAT", "")
    objective = record.get("OBJEC", "")
    smth = record.get("SMTH", "")
    bnid = record.get("BNID", "")
    brdes = record.get("BRDES", "")

    text_parts = []

    if date_str:
        year = date_str[:2]
        text_parts.append(f"Date: {year}.")

    if corps:
        text_parts.append(f"Region: {corps},")

    if province and province.strip():
        text_parts.append(f"Province {province.strip()}.")

    if type_at:
        text_parts.append(f"Action type: {type_at},")

    if objective:
        text_parts.append(f"Objective: {objective}.")

    if smth:
        text_parts.append(f"Unit: {smth}.")

    if bnid:
        text_parts.append(f"Battalion {bnid},")

    if brdes:
        text_parts.append(f"Brigade {brdes.strip()},")

    text = " ".join(text_parts) + " "

    return text


def build_text_chunks(
    records: Sequence[dict[str, Any] | pd.Series],
    source_type: str = "TIRSA",
) -> list[dict[str, Any]]:
    """Build text chunks from parsed incident records.

    This function transforms parsed data records into natural language descriptions
    suitable for semantic embedding. Each record becomes one text chunk with
    associated metadata.

    Args:
        records: List of parsed records (TIRSA: pandas Series, SITRA: dict).
        source_type: Source type identifier ("TIRSA" or "SITRA").

    Returns:
        List of text chunks, each as a dict with 'text' and 'metadata' keys.

    Raises:
        ValueError: If source_type is not "TIRSA" or "SITRA", or if records contain incorrect types.
    """
    if source_type == "TIRSA":
        # Handle DataFrame directly - convert to list of records
        if isinstance(records, pd.DataFrame):
            records_to_process = records.to_dict("records")
        else:
            records_to_process = records

        for i, record in enumerate(records_to_process):
            if not isinstance(record, (pd.Series, dict)):
                raise ValueError(
                    f"Record {i} (source_type='{source_type}') is not a dict or pandas Series. "
                    f"Expected dict or pandas Series for TIRSA records."
                )

        return [
            {
                "text": build_text_from_tirsa_record(
                    record.to_dict() if isinstance(record, pd.Series) else record
                ),
                "metadata": {
                    "source": "TIRSA",
                    "incident_id": str(
                        (
                            record.to_dict()
                            if isinstance(record, pd.Series)
                            else record
                        ).get("Incident Number", "")
                    ),
                    "date": str(
                        (
                            record.to_dict()
                            if isinstance(record, pd.Series)
                            else record
                        ).get("Year", "")
                    )
                    + "-"
                    + str(
                        (
                            record.to_dict()
                            if isinstance(record, pd.Series)
                            else record
                        ).get("Month", "")
                    ),
                    "corps": str(
                        (
                            record.to_dict()
                            if isinstance(record, pd.Series)
                            else record
                        ).get("Corps Area", "")
                    ),
                    "province": str(
                        (
                            record.to_dict()
                            if isinstance(record, pd.Series)
                            else record
                        ).get("Province", "")
                    ),
                    "utm": str(
                        (
                            record.to_dict()
                            if isinstance(record, pd.Series)
                            else record
                        ).get("UTM Coordinates", "")
                    ),
                },
            }
            for record in records_to_process
        ]

    elif source_type == "SITRA":
        for i, record in enumerate(records):
            if not isinstance(record, (pd.Series, dict)):
                raise ValueError(
                    f"Record {i} (source_type='{source_type}') is not a dict or pandas Series. "
                    f"Expected dict or pandas Series for SITRA records."
                )

        return [
            {
                "text": build_text_from_sitra_record(
                    record.to_dict() if isinstance(record, pd.Series) else record
                ),
                "metadata": {
                    "source": "SITRA",
                    "date": (record.to_dict() if isinstance(record, pd.Series) else record).get("DATE", ""),
                    "corps": (record.to_dict() if isinstance(record, pd.Series) else record).get("CORP", ""),
                    "province": (record.to_dict() if isinstance(record, pd.Series) else record).get("PRVC1", ""),
                    "objective": (record.to_dict() if isinstance(record, pd.Series) else record).get("OBJEC", ""),
                },
            }
            for record in records
        ]

    else:
        raise ValueError(
            f"Unknown source_type: {source_type}. Must be 'TIRSA' or 'SITRA'."
        )
