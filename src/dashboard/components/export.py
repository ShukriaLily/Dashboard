"""CSV export control for prioritization views.

Provides a "Download CSV" button that exports the currently filtered
prioritization view as an RFC 4180 compliant CSV file. Applied filters
are recorded in a comment header line.

Validates: Requirements 19.6, 19.7, 19.8
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import streamlit as st


def render_csv_export(
    df: pd.DataFrame,
    filters_applied: dict[str, Any],
    filename_prefix: str = "prioritized_assets",
) -> None:
    """Render a Download CSV button exporting the filtered DataFrame.

    The exported CSV conforms to RFC 4180:
    - CRLF line endings
    - Fields containing commas, double quotes, or newlines are quoted
    - Double quotes within fields are escaped by doubling

    A comment header line records the applied filter criteria and the
    export timestamp so the provenance of the export is self-documenting.

    Parameters
    ----------
    df : pd.DataFrame
        The currently filtered DataFrame to export. Must already reflect
        the active filter selection — this function does not apply filters.
    filters_applied : dict[str, Any]
        Mapping of filter name to selected value(s). Empty values or empty
        lists indicate no filter was active for that dimension.
    filename_prefix : str
        Prefix for the downloaded filename. The timestamp is appended
        automatically, e.g. ``prioritized_assets_20250101_120000.csv``.
    """
    if df.empty:
        return

    export_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    timestamp_file = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"{filename_prefix}_{timestamp_file}.csv"

    csv_bytes = _build_rfc4180_csv(df, filters_applied, export_timestamp)

    st.download_button(
        label="Download CSV",
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        key=f"export_{filename_prefix}",
    )


def _build_rfc4180_csv(
    df: pd.DataFrame,
    filters_applied: dict[str, Any],
    export_timestamp: str,
) -> bytes:
    """Build an RFC 4180 compliant CSV with a filter-metadata comment header.

    Parameters
    ----------
    df : pd.DataFrame
        Data to export.
    filters_applied : dict[str, Any]
        Active filters to record in the header comment.
    export_timestamp : str
        ISO 8601 UTC timestamp of the export.

    Returns
    -------
    bytes
        UTF-8 encoded CSV content with CRLF line endings.
    """
    output = io.StringIO()

    # Write comment header with filter metadata and timestamp.
    # RFC 4180 does not define comments, but a leading # line is the
    # widely-adopted convention for recording metadata in CSV exports.
    filter_summary = _format_filters(filters_applied)
    comment_line = f"# Export: {export_timestamp} | Filters: {filter_summary}"
    output.write(comment_line + "\r\n")

    # Write CSV body using the csv module which handles quoting per RFC 4180
    writer = csv.writer(
        output,
        dialect="excel",
        lineterminator="\r\n",
        quoting=csv.QUOTE_MINIMAL,
    )

    # Header row
    writer.writerow(df.columns.tolist())

    # Data rows
    for row in df.itertuples(index=False, name=None):
        writer.writerow(row)

    return output.getvalue().encode("utf-8")


def _format_filters(filters_applied: dict[str, Any]) -> str:
    """Format the applied filters into a compact string for the CSV header.

    Parameters
    ----------
    filters_applied : dict[str, Any]
        Filter name to value mapping.

    Returns
    -------
    str
        Human-readable filter summary. Empty or no-op filters are labeled
        as "All".
    """
    parts: list[str] = []
    for name, value in filters_applied.items():
        if value is None or value == [] or value == "" or value == "All":
            parts.append(f"{name}=All")
        elif isinstance(value, list):
            parts.append(f"{name}={','.join(str(v) for v in value)}")
        elif isinstance(value, tuple) and len(value) == 2:
            parts.append(f"{name}={value[0]}-{value[1]}")
        else:
            parts.append(f"{name}={value}")
    if not parts:
        parts.append("none")
    return "; ".join(parts)
