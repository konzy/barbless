"""
End-to-end tests for PostgreSQL quarantine functionality.

These tests validate real PostgreSQL operations to ensure production-ready behavior
for database-backed quarantine. Covers write/read cycles, error handling, metadata
validation, TEXT table handling, and special characters.

Note: These tests use SQLite as a test double for PostgreSQL due to similar SQL semantics
and to avoid requiring a PostgreSQL server for tests. The actual PostgreSQLQuarantineSink
implementation uses psycopg2 with PostgreSQL.
"""

import sqlite3
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pandas as pd
import pytest

from barbless.quarantine import PostgreSQLQuarantineSink, parse_quarantine_destination


@pytest.fixture
def temp_sqlite_db() -> Path:
    """Create a temporary SQLite database file to simulate PostgreSQL."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_postgres.db"
        yield db_path


@pytest.fixture
def mock_postgres_hook():
    """Mock PostgreSQL hook for testing."""
    # Create mock module and class
    mock_mod = MagicMock()
    mock_hook_class = MagicMock()
    mock_mod.PostgresHook = mock_hook_class

    # Create mock connection and cursor
    mock_conn = MagicMock()
    mock_cursor = MagicMock()

    # Set up context managers
    mock_cursor.__enter__ = Mock(return_value=mock_cursor)
    mock_cursor.__exit__ = Mock(return_value=None)
    mock_conn.cursor.return_value = mock_cursor
    mock_conn.__enter__ = Mock(return_value=mock_conn)
    mock_conn.__exit__ = Mock(return_value=None)

    # Configure hook to return mock connection
    mock_hook = MagicMock()
    mock_hook.get_conn.return_value = mock_conn
    mock_hook_class.return_value = mock_hook

    # Store references for assertions
    mock_hook.mock_cursor = mock_cursor
    mock_hook.mock_conn = mock_conn

    # Use patch.dict for clean sys.modules injection
    with patch.dict(
        "sys.modules",
        {
            "airflow.providers.postgres": MagicMock(),
            "airflow.providers.postgres.hooks": MagicMock(),
            "airflow.providers.postgres.hooks.postgres": mock_mod,
        },
    ):
        yield mock_hook


class TestPostgreSQLQuarantineE2E:
    """End-to-end tests for PostgreSQL quarantine operations."""

    def test_write_and_read_back_quarantine_data(self, temp_sqlite_db, mock_postgres_hook) -> None:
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

        # Create SQLite database to simulate PostgreSQL backend
        conn = sqlite3.connect(str(temp_sqlite_db))
        cursor = conn.cursor()

        # Intercept execute calls and run against SQLite
        def execute_side_effect(sql, *args):
            # Replace PostgreSQL-specific syntax with SQLite equivalents
            sql_normalized = sql.replace('"', "").replace("public.", "public_").replace("%s", "?")
            cursor.execute(sql_normalized, *args)

        def executemany_side_effect(sql, data):
            sql_normalized = sql.replace('"', "").replace("public.", "public_").replace("%s", "?")
            cursor.executemany(sql_normalized, data)

        mock_postgres_hook.mock_cursor.execute.side_effect = execute_side_effect
        mock_postgres_hook.mock_cursor.executemany.side_effect = executemany_side_effect
        mock_postgres_hook.mock_conn.commit.side_effect = conn.commit

        # Act: Write to PostgreSQL (mocked)
        sink = PostgreSQLQuarantineSink(
            connection_id="postgres_test", table="public.quarantine", database_type="postgres"
        )
        sink.write(quarantine_data, run_id)

        # Assert: Read back from SQLite and validate
        result_df = pd.read_sql("SELECT * FROM public_quarantine", conn)
        conn.close()

        # Validate original data preserved (as strings in TEXT)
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

    def test_table_creation_with_all_text_columns(self, mock_postgres_hook) -> None:
        """Test that tables are created with all TEXT columns."""
        data = pd.DataFrame(
            {
                "int_col": [1, 2, 3],
                "float_col": [1.1, 2.2, 3.3],
                "str_col": ["a", "b", "c"],
                "bool_col": [True, False, True],
            }
        )

        sink = PostgreSQLQuarantineSink(
            connection_id="postgres_test", table="public.text_test", database_type="postgres"
        )
        sink.write(data, "text_test_run")

        # Check that CREATE TABLE was called with TEXT columns
        create_table_call = mock_postgres_hook.mock_cursor.execute.call_args_list[0][0][0]
        assert "TEXT" in create_table_call
        assert '"int_col" TEXT' in create_table_call
        assert '"float_col" TEXT' in create_table_call
        assert '"str_col" TEXT' in create_table_call
        assert '"bool_col" TEXT' in create_table_call

    def test_metadata_columns_structure(self, mock_postgres_hook) -> None:
        """Test that metadata columns have correct structure and values."""
        data = pd.DataFrame({"original_col": [1, 2, 3]})
        run_id = "metadata_test_run"

        sink = PostgreSQLQuarantineSink(
            connection_id="postgres_test", table="public.metadata_test", database_type="postgres"
        )
        sink.write(data, run_id)

        # Verify INSERT was called with metadata columns
        insert_call = mock_postgres_hook.mock_cursor.executemany.call_args[0]
        insert_sql = insert_call[0]
        insert_data = insert_call[1]

        # Check SQL includes metadata columns
        assert "_barbless_run_id" in insert_sql
        assert "_barbless_quarantine_timestamp" in insert_sql

        # Check data includes metadata values
        assert len(insert_data) == 3  # 3 rows
        for row in insert_data:
            assert len(row) == 3  # original_col + 2 metadata columns
            # Last two columns should be run_id and timestamp
            assert row[-2] == run_id
            assert isinstance(row[-1], str)  # ISO timestamp string

    def test_multiple_writes_append_to_table(self, temp_sqlite_db, mock_postgres_hook) -> None:
        """Test that multiple writes append rows to the same table."""
        # Create SQLite database to simulate PostgreSQL
        conn = sqlite3.connect(str(temp_sqlite_db))
        cursor = conn.cursor()

        def execute_side_effect(sql, *args):
            # Replace PostgreSQL-specific syntax with SQLite equivalents
            sql_normalized = sql.replace('"', "").replace("public.", "public_").replace("%s", "?")
            cursor.execute(sql_normalized, *args)

        def executemany_side_effect(sql, data):
            sql_normalized = sql.replace('"', "").replace("public.", "public_").replace("%s", "?")
            cursor.executemany(sql_normalized, data)

        mock_postgres_hook.mock_cursor.execute.side_effect = execute_side_effect
        mock_postgres_hook.mock_cursor.executemany.side_effect = executemany_side_effect
        mock_postgres_hook.mock_conn.commit.side_effect = conn.commit

        sink = PostgreSQLQuarantineSink(
            connection_id="postgres_test", table="public.append_test", database_type="postgres"
        )

        # First write
        data1 = pd.DataFrame({"col": [1, 2, 3]})
        sink.write(data1, "run_001")

        # Second write with different run_id
        data2 = pd.DataFrame({"col": [10, 20]})
        sink.write(data2, "run_002")

        # Read back from SQLite - should have both writes
        result_df = pd.read_sql("SELECT * FROM public_append_test ORDER BY col", conn)
        conn.close()

        assert len(result_df) == 5
        assert result_df["col"].tolist() == ["1", "10", "2", "20", "3"]

        # Verify different run_ids preserved
        run_ids = result_df["_barbless_run_id"].unique()
        assert set(run_ids) == {"run_001", "run_002"}

    def test_empty_dataframe_no_database_write(self, mock_postgres_hook) -> None:
        """Test that empty DataFrames don't insert rows."""
        sink = PostgreSQLQuarantineSink(
            connection_id="postgres_test", table="public.empty_test", database_type="postgres"
        )
        empty_df = pd.DataFrame({"col1": [], "col2": []})
        sink.write(empty_df, "empty_run")

        # Verify no INSERT was called (only CREATE TABLE if any)
        # The write method returns early for empty DataFrames
        insert_calls = [
            call
            for call in mock_postgres_hook.mock_cursor.executemany.call_args_list
            if "INSERT" in str(call)
        ]
        assert len(insert_calls) == 0

    def test_large_dataframe_handling(self, mock_postgres_hook) -> None:
        """Test handling of large DataFrames (simulates 100K rows)."""
        # Create a reasonably large DataFrame
        large_data = pd.DataFrame(
            {
                "id": range(100_000),
                "value": [f"value_{i}" for i in range(100_000)],
                "error": ["Schema mismatch"] * 100_000,
            }
        )

        sink = PostgreSQLQuarantineSink(
            connection_id="postgres_test", table="public.large_test", database_type="postgres"
        )
        run_id = "large_data_run"

        # Should complete without error
        sink.write(large_data, run_id)

        # Verify executemany was called with 100K rows
        insert_data = mock_postgres_hook.mock_cursor.executemany.call_args[0][1]
        assert len(insert_data) == 100_000

    def test_special_characters_in_data(self, temp_sqlite_db, mock_postgres_hook) -> None:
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

        # Create SQLite database to simulate PostgreSQL
        conn = sqlite3.connect(str(temp_sqlite_db))
        cursor = conn.cursor()

        def execute_side_effect(sql, *args):
            # Replace PostgreSQL-specific syntax with SQLite equivalents
            sql_normalized = sql.replace('"', "").replace("public.", "public_").replace("%s", "?")
            cursor.execute(sql_normalized, *args)

        def executemany_side_effect(sql, data):
            # Replace PostgreSQL-specific syntax with SQLite equivalents
            sql_normalized = sql.replace('"', "").replace("public.", "public_").replace("%s", "?")
            cursor.executemany(sql_normalized, data)

        mock_postgres_hook.mock_cursor.execute.side_effect = execute_side_effect
        mock_postgres_hook.mock_cursor.executemany.side_effect = executemany_side_effect
        mock_postgres_hook.mock_conn.commit.side_effect = conn.commit

        sink = PostgreSQLQuarantineSink(
            connection_id="postgres_test",
            table="public.special_chars",
            database_type="postgres",
        )
        sink.write(special_data, "special_chars_run")

        # Read back from SQLite and verify all characters preserved
        result_df = pd.read_sql("SELECT * FROM public_special_chars", conn)
        conn.close()

        assert result_df["text"].iloc[0] == "Hello 👋 World"
        assert result_df["text"].iloc[1] == "Émoji café ☕"
        assert result_df["text"].iloc[2] == "中文字符"
        assert result_df["symbols"].iloc[0] == "©®™"

    def test_parse_destination_creates_working_sink(self) -> None:
        """Test that parse_quarantine_destination returns a functional PostgreSQL sink."""
        destination = "postgresql://public.parsed_quarantine"
        sink = parse_quarantine_destination(destination)

        assert isinstance(sink, PostgreSQLQuarantineSink)
        assert sink.connection_id == "postgres_default"
        assert sink.table == "public.parsed_quarantine"
        assert sink.database_type == "postgres"

    def test_parse_destination_with_custom_connection_id(self) -> None:
        """Test parsing with custom connection ID."""
        destination = "postgresql://myschema.quarantine"
        sink = parse_quarantine_destination(destination, connection_id="postgres_prod")

        assert isinstance(sink, PostgreSQLQuarantineSink)
        assert sink.connection_id == "postgres_prod"
        assert sink.table == "myschema.quarantine"
        assert sink.database_type == "postgres"

    def test_connection_id_parameter(self) -> None:
        """Test that connection_id is passed to PostgresHook correctly."""
        mock_mod = MagicMock()
        mock_hook = MagicMock()
        mock_mod.PostgresHook = mock_hook

        with patch.dict("sys.modules", {"airflow.providers.postgres.hooks.postgres": mock_mod}):
            sink = PostgreSQLQuarantineSink(
                connection_id="postgres_prod",
                table="public.test",
                database_type="postgres",
            )

            data = pd.DataFrame({"col": [1, 2, 3]})
            sink.write(data, "test_run")

            # Verify PostgresHook was called with correct connection_id
            mock_hook.assert_called_once_with(postgres_conn_id="postgres_prod")


class TestPostgreSQLErrorHandling:
    """Test error handling for PostgreSQL operations."""

    def test_import_error_when_postgres_provider_missing(self, monkeypatch) -> None:
        """Test that missing PostgreSQL provider raises ImportError."""
        from unittest.mock import patch

        # Ensure the module is removed from sys.modules to simulate missing package
        with patch.dict(
            "sys.modules",
            {"airflow.providers.postgres": None, "airflow.providers.postgres.hooks.postgres": None},
        ):
            sink = PostgreSQLQuarantineSink(
                connection_id="postgres_test",
                table="public.test",
                database_type="postgres",
            )
            data = pd.DataFrame({"col": [1, 2, 3]})

            with pytest.raises(ImportError, match="PostgreSQL provider not available"):
                sink.write(data, "test_run")

    def test_invalid_data_type_raises_value_error(self) -> None:
        """Test that invalid data types are rejected."""
        sink = PostgreSQLQuarantineSink(
            connection_id="postgres_test",
            table="public.test",
            database_type="postgres",
        )

        # String is not a supported data type (needs DataFrame or dict)
        with pytest.raises(ValueError, match="Unsupported dataframe type"):
            sink.write("invalid_data_type", "test_run")  # type: ignore[arg-type]

    def test_dict_conversion_with_simple_types(self, mock_postgres_hook) -> None:
        """Test that dict with simple types converts successfully."""
        sink = PostgreSQLQuarantineSink(
            connection_id="postgres_test",
            table="public.dict_test",
            database_type="postgres",
        )

        # Dict with simple types (should handle conversion)
        simple_dict = {"id": 1, "name": "test", "value": 123.45}
        sink.write(simple_dict, "dict_test_run")

        # Verify executemany was called with converted data
        assert mock_postgres_hook.mock_cursor.executemany.called


class TestPostgreSQLMultipleRunIsolation:
    """Test that multiple DAG runs are properly tracked in PostgreSQL."""

    def test_concurrent_writes_different_run_ids(self, temp_sqlite_db, mock_postgres_hook) -> None:
        """Test that concurrent writes with different run_ids are tracked separately."""
        # Create SQLite database to simulate PostgreSQL
        conn = sqlite3.connect(str(temp_sqlite_db))
        cursor = conn.cursor()

        def execute_side_effect(sql, *args):
            # Replace PostgreSQL-specific syntax with SQLite equivalents
            sql_normalized = sql.replace('"', "").replace("public.", "public_").replace("%s", "?")
            cursor.execute(sql_normalized, *args)

        def executemany_side_effect(sql, data):
            # Replace PostgreSQL-specific syntax with SQLite equivalents
            sql_normalized = sql.replace('"', "").replace("public.", "public_").replace("%s", "?")
            cursor.executemany(sql_normalized, data)

        mock_postgres_hook.mock_cursor.execute.side_effect = execute_side_effect
        mock_postgres_hook.mock_cursor.executemany.side_effect = executemany_side_effect
        mock_postgres_hook.mock_conn.commit.side_effect = conn.commit

        sink = PostgreSQLQuarantineSink(
            connection_id="postgres_test",
            table="public.multi_run_test",
            database_type="postgres",
        )

        # Simulate multiple DAG runs writing quarantine data
        run_data = [
            ("run_001", pd.DataFrame({"task": ["extract"], "error": ["timeout"]})),
            ("run_002", pd.DataFrame({"task": ["transform"], "error": ["null_value"]})),
            ("run_003", pd.DataFrame({"task": ["load"], "error": ["constraint"]})),
        ]

        for run_id, data in run_data:
            sink.write(data, run_id)

        # Verify all three runs have separate entries
        result_df = pd.read_sql("SELECT * FROM public_multi_run_test", conn)
        run_ids_df = pd.read_sql(
            "SELECT DISTINCT _barbless_run_id FROM public_multi_run_test ORDER BY _barbless_run_id",
            conn,
        )
        conn.close()

        assert len(result_df) == 3
        assert run_ids_df["_barbless_run_id"].tolist() == ["run_001", "run_002", "run_003"]

    def test_filter_quarantine_data_by_run_id(self, temp_sqlite_db, mock_postgres_hook) -> None:
        """Test retrieving quarantine data for a specific run_id."""
        # Create SQLite database to simulate PostgreSQL
        conn = sqlite3.connect(str(temp_sqlite_db))
        cursor = conn.cursor()

        def execute_side_effect(sql, *args):
            # Replace PostgreSQL-specific syntax with SQLite equivalents
            sql_normalized = sql.replace('"', "").replace("public.", "public_").replace("%s", "?")
            cursor.execute(sql_normalized, *args)

        def executemany_side_effect(sql, data):
            # Replace PostgreSQL-specific syntax with SQLite equivalents
            sql_normalized = sql.replace('"', "").replace("public.", "public_").replace("%s", "?")
            cursor.executemany(sql_normalized, data)

        mock_postgres_hook.mock_cursor.execute.side_effect = execute_side_effect
        mock_postgres_hook.mock_cursor.executemany.side_effect = executemany_side_effect
        mock_postgres_hook.mock_conn.commit.side_effect = conn.commit

        sink = PostgreSQLQuarantineSink(
            connection_id="postgres_test",
            table="public.filter_run_test",
            database_type="postgres",
        )

        # Write data for multiple runs
        for i in range(5):
            run_id = f"dag_run_{i:03d}"
            data = pd.DataFrame({"run_num": [i], "status": ["quarantined"]})
            sink.write(data, run_id)

        # Read back specific run
        target_run = "dag_run_003"
        result_df = pd.read_sql(
            f"SELECT * FROM public_filter_run_test WHERE _barbless_run_id = '{target_run}'", conn
        )
        conn.close()

        assert len(result_df) == 1
        assert result_df["run_num"].iloc[0] == "3"
        assert result_df["_barbless_run_id"].iloc[0] == target_run


class TestPostgreSQLNullAndEdgeCases:
    """Test NULL handling and edge cases specific to PostgreSQL."""

    def test_null_values_converted_to_string(self, temp_sqlite_db, mock_postgres_hook) -> None:
        """Test that NULL/NaN values are converted to string 'nan'."""
        import numpy as np

        # Create SQLite database to simulate PostgreSQL
        conn = sqlite3.connect(str(temp_sqlite_db))
        cursor = conn.cursor()

        def execute_side_effect(sql, *args):
            # Replace PostgreSQL-specific syntax with SQLite equivalents
            sql_normalized = sql.replace('"', "").replace("public.", "public_").replace("%s", "?")
            cursor.execute(sql_normalized, *args)

        def executemany_side_effect(sql, data):
            # Replace PostgreSQL-specific syntax with SQLite equivalents
            sql_normalized = sql.replace('"', "").replace("public.", "public_").replace("%s", "?")
            cursor.executemany(sql_normalized, data)

        mock_postgres_hook.mock_cursor.execute.side_effect = execute_side_effect
        mock_postgres_hook.mock_cursor.executemany.side_effect = executemany_side_effect
        mock_postgres_hook.mock_conn.commit.side_effect = conn.commit

        data = pd.DataFrame(
            {"col1": [1, 2, np.nan], "col2": ["a", None, "c"], "col3": [None, None, None]}
        )

        sink = PostgreSQLQuarantineSink(
            connection_id="postgres_test",
            table="public.null_test",
            database_type="postgres",
        )
        sink.write(data, "null_test_run")

        # Read back from SQLite
        result_df = pd.read_sql("SELECT * FROM public_null_test", conn)
        conn.close()

        # All values should be strings (including 'nan' and 'None')
        assert result_df["col1"].iloc[2] == "nan"
        assert result_df["col2"].iloc[1] == "None"
        assert result_df["col3"].iloc[0] == "None"

    def test_timestamp_format_iso8601(self, mock_postgres_hook) -> None:
        """Test that quarantine timestamps are in ISO 8601 format."""
        data = pd.DataFrame({"col": [1]})

        sink = PostgreSQLQuarantineSink(
            connection_id="postgres_test",
            table="public.timestamp_test",
            database_type="postgres",
        )
        sink.write(data, "timestamp_run")

        # Get the data that was inserted
        insert_data = mock_postgres_hook.mock_cursor.executemany.call_args[0][1]
        timestamp_str = insert_data[0][-1]  # Last column is timestamp

        # Verify ISO 8601 format can be parsed
        parsed_ts = pd.to_datetime(timestamp_str)
        assert parsed_ts is not pd.NaT
        # Should be recent
        assert (datetime.now(UTC) - parsed_ts).total_seconds() < 60

    def test_schema_qualified_table_name(self, mock_postgres_hook) -> None:
        """Test using schema-qualified table names (e.g., public.quarantine)."""
        sink = PostgreSQLQuarantineSink(
            connection_id="postgres_test",
            table="myschema.quarantine",
            database_type="postgres",
        )
        data = pd.DataFrame({"col": [1, 2, 3]})
        sink.write(data, "schema_test_run")

        # Verify CREATE TABLE was called with schema-qualified name
        create_table_call = mock_postgres_hook.mock_cursor.execute.call_args_list[0][0][0]
        assert "myschema.quarantine" in create_table_call
