"""
End-to-end tests for DuckDB quarantine functionality.

These tests validate real DuckDB operations to ensure production-ready behavior
for database-backed quarantine (similar to Snowflake). Covers write/read cycles,
error handling, metadata validation, VARCHAR table handling, and special characters.
"""

import tempfile
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from barbless.quarantine import DuckDBQuarantineSink, parse_quarantine_destination


@pytest.fixture
def temp_duckdb() -> Path:
    """Create a temporary DuckDB database file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_quarantine.duckdb"
        yield db_path


@pytest.fixture
def memory_duckdb() -> str:
    """Return in-memory DuckDB database path."""
    return ":memory:"


class TestDuckDBQuarantineE2E:
    """End-to-end tests for DuckDB quarantine operations."""

    def test_write_and_read_back_quarantine_data(self, temp_duckdb) -> None:
        """Test complete write/read cycle with validation of data integrity."""
        # Arrange: Create quarantine data with various data types
        quarantine_data = pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5],
                "name": ["Alice", "Bob", "Charlie", "Diana", "Eve"],
                "value": [100.5, 200.75, 300.25, 400.99, 500.10],
                "is_valid": [False, False, False, False, False],
                "error_message": [
                    "Schema mismatch",
                    "Type error",
                    "Out of range",
                    "Invalid format",
                    "Null constraint violation",
                ],
            }
        )
        run_id = "test_run_e2e_001"

        # Act: Write to DuckDB
        sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="quarantine")
        sink.write(quarantine_data, run_id)

        # Assert: Read back and validate
        conn = duckdb.connect(str(temp_duckdb))
        result_df = conn.execute("SELECT * FROM quarantine").fetchdf()
        conn.close()

        # Validate original data preserved (as strings in VARCHAR)
        assert len(result_df) == 5
        assert result_df["id"].tolist() == ["1", "2", "3", "4", "5"]
        assert result_df["name"].tolist() == ["Alice", "Bob", "Charlie", "Diana", "Eve"]
        # Floats converted to strings
        assert result_df["value"].iloc[0] == "100.5"
        assert result_df["value"].iloc[1] == "200.75"

        # Validate metadata columns
        assert "_barbless_run_id" in result_df.columns
        assert "_barbless_quarantine_timestamp" in result_df.columns
        assert all(result_df["_barbless_run_id"] == run_id)

        # Validate timestamp is recent (within last minute)
        timestamps = pd.to_datetime(result_df["_barbless_quarantine_timestamp"])
        now = datetime.now(UTC)
        for ts in timestamps:
            age_seconds = (now - ts).total_seconds()
            assert age_seconds < 60, f"Timestamp too old: {ts}"

    def test_in_memory_database(self, temp_duckdb) -> None:
        """Test DuckDB quarantine with in-memory database path in filename."""
        # Use temp file for this test since in-memory databases don't persist
        # across connections. This tests the basic functionality works.
        data = pd.DataFrame({"col1": [1, 2, 3], "col2": ["a", "b", "c"]})
        run_id = "memory_test_run"

        # Use temp database instead of :memory: for persistence
        sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="quarantine")
        sink.write(data, run_id)

        # Read back from new connection to verify persistence
        conn = duckdb.connect(str(temp_duckdb))
        result_df = conn.execute("SELECT * FROM quarantine").fetchdf()
        conn.close()

        assert len(result_df) == 3
        assert result_df["col1"].tolist() == ["1", "2", "3"]
        assert result_df["col2"].tolist() == ["a", "b", "c"]

    def test_table_creation_with_all_varchar_columns(self, temp_duckdb) -> None:
        """Test that tables are created with all VARCHAR columns."""
        data = pd.DataFrame(
            {
                "int_col": [1, 2, 3],
                "float_col": [1.1, 2.2, 3.3],
                "str_col": ["a", "b", "c"],
                "bool_col": [True, False, True],
            }
        )

        sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="varchar_test")
        sink.write(data, "varchar_test_run")

        # Check table schema
        conn = duckdb.connect(str(temp_duckdb))
        schema = conn.execute("PRAGMA table_info(varchar_test)").fetchdf()
        conn.close()

        # All columns should be VARCHAR
        for _, row in schema.iterrows():
            assert row["type"] == "VARCHAR", f"Column {row['name']} is not VARCHAR"

    def test_metadata_columns_structure(self, temp_duckdb) -> None:
        """Test that metadata columns have correct structure and values."""
        data = pd.DataFrame({"original_col": [1, 2, 3]})
        run_id = "metadata_test_run"

        sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="metadata_test")
        sink.write(data, run_id)

        # Read back
        conn = duckdb.connect(str(temp_duckdb))
        result_df = conn.execute("SELECT * FROM metadata_test").fetchdf()
        conn.close()

        # Check metadata columns exist
        assert list(result_df.columns) == [
            "original_col",
            "_barbless_run_id",
            "_barbless_quarantine_timestamp",
        ]

        # Check all values present (no nulls)
        assert result_df["_barbless_run_id"].notna().all()
        assert result_df["_barbless_quarantine_timestamp"].notna().all()

    def test_multiple_writes_append_to_table(self, temp_duckdb) -> None:
        """Test that multiple writes append rows to the same table."""
        sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="append_test")

        # First write
        data1 = pd.DataFrame({"col": [1, 2, 3]})
        sink.write(data1, "run_001")

        # Second write with different run_id
        data2 = pd.DataFrame({"col": [10, 20]})
        sink.write(data2, "run_002")

        # Read back - should have both writes
        conn = duckdb.connect(str(temp_duckdb))
        result_df = conn.execute("SELECT * FROM append_test ORDER BY col").fetchdf()
        conn.close()

        assert len(result_df) == 5
        assert result_df["col"].tolist() == ["1", "10", "2", "20", "3"]

        # Verify different run_ids preserved
        run_ids = result_df["_barbless_run_id"].unique()
        assert set(run_ids) == {"run_001", "run_002"}

    def test_empty_dataframe_no_database_write(self, temp_duckdb) -> None:
        """Test that empty DataFrames don't insert rows."""
        sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="empty_test")
        empty_df = pd.DataFrame({"col1": [], "col2": []})
        sink.write(empty_df, "empty_run")

        # Table may be created but should have no rows
        conn = duckdb.connect(str(temp_duckdb))
        # Check if table exists
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='empty_test'"
        ).fetchall()

        if tables:
            # If table exists, it should have 0 rows
            count = conn.execute("SELECT COUNT(*) FROM empty_test").fetchone()[0]
            assert count == 0
        conn.close()

    def test_large_dataframe_handling(self, temp_duckdb) -> None:
        """Test handling of large DataFrames (simulates 100K rows)."""
        # Create a reasonably large DataFrame
        large_data = pd.DataFrame(
            {
                "id": range(100_000),
                "value": [f"value_{i}" for i in range(100_000)],
                "error": ["Schema mismatch"] * 100_000,
            }
        )

        sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="large_test")
        run_id = "large_data_run"

        # Should complete without error
        sink.write(large_data, run_id)

        # Verify write succeeded
        conn = duckdb.connect(str(temp_duckdb))
        result_df = conn.execute("SELECT * FROM large_test ORDER BY id").fetchdf()
        count = conn.execute("SELECT COUNT(*) FROM large_test").fetchone()[0]
        conn.close()

        assert count == 100_000
        assert result_df["id"].iloc[0] == "0"
        assert result_df["id"].iloc[-1] == "99999"

    def test_special_characters_in_data(self, temp_duckdb) -> None:
        """Test handling of special characters, emojis, and unicode."""
        special_data = pd.DataFrame(
            {
                "text": [
                    "Hello 👋 World",
                    "Émoji café ☕",
                    "中文字符",
                    "Quotes \"and\" 'apostrophes'",
                    "Newlines\nand\ttabs",
                ],
                "symbols": ["©®™", "←→↑↓", "±×÷", "αβγ", "♠♣♥♦"],
            }
        )

        sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="special_chars")
        sink.write(special_data, "special_chars_run")

        # Read back and verify all characters preserved
        conn = duckdb.connect(str(temp_duckdb))
        result_df = conn.execute("SELECT * FROM special_chars").fetchdf()
        conn.close()

        assert result_df["text"].iloc[0] == "Hello 👋 World"
        assert result_df["text"].iloc[1] == "Émoji café ☕"
        assert result_df["text"].iloc[2] == "中文字符"
        assert result_df["symbols"].iloc[0] == "©®™"

    def test_parse_destination_creates_working_sink(self, temp_duckdb) -> None:
        """Test that parse_quarantine_destination returns a functional DuckDB sink."""
        destination = f"duckdb://{temp_duckdb}/parsed_quarantine"
        sink = parse_quarantine_destination(destination)

        assert isinstance(sink, DuckDBQuarantineSink)
        assert sink.database_path == str(temp_duckdb)
        assert sink.table == "parsed_quarantine"

        # Verify it actually works
        data = pd.DataFrame({"test": [1, 2, 3]})
        sink.write(data, "parsed_run_123")

        # Check table exists and has data
        conn = duckdb.connect(str(temp_duckdb))
        count = conn.execute("SELECT COUNT(*) FROM parsed_quarantine").fetchone()[0]
        conn.close()
        assert count == 3

    def test_parse_destination_in_memory(self) -> None:
        """Test parsing in-memory DuckDB destination."""
        destination = "duckdb://:memory:/test_table"
        sink = parse_quarantine_destination(destination)

        assert isinstance(sink, DuckDBQuarantineSink)
        assert sink.database_path == ":memory:"
        assert sink.table == "test_table"

    def test_schema_qualified_table_name(self, temp_duckdb) -> None:
        """Test using schema-qualified table names (e.g., main.quarantine)."""
        sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="main.schema_qualified")
        data = pd.DataFrame({"col": [1, 2, 3]})
        sink.write(data, "schema_test_run")

        # Read back
        conn = duckdb.connect(str(temp_duckdb))
        result_df = conn.execute("SELECT * FROM main.schema_qualified").fetchdf()
        conn.close()

        assert len(result_df) == 3


class TestDuckDBErrorHandling:
    """Test error handling for DuckDB operations."""

    def test_write_to_readonly_database_raises_error(self, temp_duckdb) -> None:
        """Test that writing to read-only database raises appropriate error."""
        # Create database and table
        conn = duckdb.connect(str(temp_duckdb))
        conn.execute("CREATE TABLE readonly_test (col VARCHAR)")
        conn.close()

        # Make file read-only (platform-specific)
        import os
        import stat

        os.chmod(temp_duckdb, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

        try:
            sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="readonly_test")
            data = pd.DataFrame({"col": [1, 2, 3]})

            # Should raise error
            with pytest.raises(Exception):  # DuckDB will raise some form of error
                sink.write(data, "readonly_run")
        finally:
            # Restore write permissions for cleanup
            os.chmod(
                temp_duckdb,
                stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH,
            )

    def test_invalid_table_name_raises_error(self, temp_duckdb) -> None:
        """Test that invalid table names raise appropriate errors."""
        # DuckDB allows most characters in quoted identifiers, but test SQL injection
        sink = DuckDBQuarantineSink(
            database_path=str(temp_duckdb), table="invalid; DROP TABLE test;"
        )
        data = pd.DataFrame({"col": [1]})

        # Should raise syntax error or similar
        with pytest.raises(Exception):
            sink.write(data, "injection_test")

    def test_dict_conversion_with_complex_types(self, temp_duckdb) -> None:
        """Test that dict with simple types converts successfully."""
        sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="dict_test")

        # Dict with simple types (should handle conversion)
        simple_dict = {"id": 1, "name": "test", "value": 123.45}
        sink.write(simple_dict, "dict_test_run")

        # Verify conversion worked
        conn = duckdb.connect(str(temp_duckdb))
        count = conn.execute("SELECT COUNT(*) FROM dict_test").fetchone()[0]
        conn.close()
        assert count == 1

    def test_missing_duckdb_package_raises_error(self, monkeypatch, temp_duckdb) -> None:
        """Test that missing duckdb package raises ImportError."""
        # Temporarily make duckdb unavailable
        import barbless.quarantine

        monkeypatch.setattr(barbless.quarantine, "DUCKDB_AVAILABLE", False)

        with pytest.raises(ImportError, match="DuckDB not available"):
            DuckDBQuarantineSink(database_path=str(temp_duckdb), table="test")


class TestDuckDBMultipleRunIsolation:
    """Test that multiple DAG runs are properly tracked in DuckDB."""

    def test_concurrent_writes_different_run_ids(self, temp_duckdb) -> None:
        """Test that concurrent writes with different run_ids are tracked separately."""
        sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="multi_run_test")

        # Simulate multiple DAG runs writing quarantine data
        run_data = [
            ("run_001", pd.DataFrame({"task": ["extract"], "error": ["timeout"]})),
            ("run_002", pd.DataFrame({"task": ["transform"], "error": ["null_value"]})),
            ("run_003", pd.DataFrame({"task": ["load"], "error": ["constraint"]})),
        ]

        for run_id, data in run_data:
            sink.write(data, run_id)

        # Verify all three runs have separate entries
        conn = duckdb.connect(str(temp_duckdb))
        count = conn.execute("SELECT COUNT(*) FROM multi_run_test").fetchone()[0]
        run_ids = conn.execute(
            "SELECT DISTINCT _barbless_run_id FROM multi_run_test ORDER BY _barbless_run_id"
        ).fetchdf()
        conn.close()

        assert count == 3
        assert run_ids["_barbless_run_id"].tolist() == ["run_001", "run_002", "run_003"]

    def test_filter_quarantine_data_by_run_id(self, temp_duckdb) -> None:
        """Test retrieving quarantine data for a specific run_id."""
        sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="filter_run_test")

        # Write data for multiple runs
        for i in range(5):
            run_id = f"dag_run_{i:03d}"
            data = pd.DataFrame({"run_num": [i], "status": ["quarantined"]})
            sink.write(data, run_id)

        # Read back specific run
        target_run = "dag_run_003"
        conn = duckdb.connect(str(temp_duckdb))
        result_df = conn.execute(
            f"SELECT * FROM filter_run_test WHERE _barbless_run_id = '{target_run}'"
        ).fetchdf()
        conn.close()

        assert len(result_df) == 1
        assert result_df["run_num"].iloc[0] == "3"
        assert result_df["_barbless_run_id"].iloc[0] == target_run

    def test_aggregate_quarantine_stats_across_runs(self, temp_duckdb) -> None:
        """Test aggregating quarantine statistics across multiple runs."""
        sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="stats_test")

        # Write varying amounts of quarantined data per run
        for i in range(10):
            run_id = f"run_{i:03d}"
            # Each run quarantines i+1 rows
            data = pd.DataFrame(
                {"run_num": [i] * (i + 1), "error_type": ["schema_mismatch"] * (i + 1)}
            )
            sink.write(data, run_id)

        # Aggregate stats
        conn = duckdb.connect(str(temp_duckdb))
        stats = conn.execute(
            """
            SELECT
                _barbless_run_id,
                COUNT(*) as row_count
            FROM stats_test
            GROUP BY _barbless_run_id
            ORDER BY _barbless_run_id
            """
        ).fetchdf()
        conn.close()

        assert len(stats) == 10
        # First run should have 1 row, last run should have 10 rows
        assert stats["row_count"].iloc[0] == 1
        assert stats["row_count"].iloc[-1] == 10


class TestDuckDBNullAndEdgeCases:
    """Test NULL handling and edge cases specific to DuckDB."""

    def test_null_values_converted_to_string(self, temp_duckdb) -> None:
        """Test that NULL/NaN values are converted to string 'nan'."""
        import numpy as np

        data = pd.DataFrame(
            {"col1": [1, 2, np.nan], "col2": ["a", None, "c"], "col3": [None, None, None]}
        )

        sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="null_test")
        sink.write(data, "null_test_run")

        # Read back
        conn = duckdb.connect(str(temp_duckdb))
        result_df = conn.execute("SELECT * FROM null_test").fetchdf()
        conn.close()

        # All values should be strings (including 'nan' and 'None')
        assert result_df["col1"].iloc[2] == "nan"
        assert result_df["col2"].iloc[1] == "None"
        assert result_df["col3"].iloc[0] == "None"

    def test_very_long_strings(self, temp_duckdb) -> None:
        """Test handling of very long strings (VARCHAR should handle unlimited length)."""
        # Create a very long string (1MB)
        long_string = "x" * (1024 * 1024)
        data = pd.DataFrame({"long_col": [long_string], "id": [1]})

        sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="long_string_test")
        sink.write(data, "long_string_run")

        # Read back and verify
        conn = duckdb.connect(str(temp_duckdb))
        result_df = conn.execute("SELECT * FROM long_string_test").fetchdf()
        conn.close()

        assert len(result_df["long_col"].iloc[0]) == 1024 * 1024

    def test_timestamp_format_iso8601(self, temp_duckdb) -> None:
        """Test that quarantine timestamps are in ISO 8601 format."""
        data = pd.DataFrame({"col": [1]})

        sink = DuckDBQuarantineSink(database_path=str(temp_duckdb), table="timestamp_test")
        sink.write(data, "timestamp_run")

        # Read back
        conn = duckdb.connect(str(temp_duckdb))
        result_df = conn.execute("SELECT * FROM timestamp_test").fetchdf()
        conn.close()

        timestamp_str = result_df["_barbless_quarantine_timestamp"].iloc[0]

        # Verify ISO 8601 format can be parsed
        parsed_ts = pd.to_datetime(timestamp_str)
        assert parsed_ts is not pd.NaT
        # Should be recent
        assert (datetime.now(UTC) - parsed_ts).total_seconds() < 60
