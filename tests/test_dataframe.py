"""Tests for dataframe adapter layer."""

from datetime import datetime
from unittest.mock import Mock

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from barbless.dataframe import (
    PandasAdapter,
    PolarsAdapter,
    PyArrowAdapter,
    PyFlinkAdapter,
    adapt_dataframe,
    detect_dataframe_type,
)


# Test data for all libraries
@pytest.fixture
def sample_pandas_df() -> pd.DataFrame:
    return pd.DataFrame(
        {"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"], "amount": [100.5, 200.75, 300.0]}
    )


@pytest.fixture
def sample_polars_df() -> pl.DataFrame:
    return pl.DataFrame(
        {"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"], "amount": [100.5, 200.75, 300.0]}
    )


@pytest.fixture
def sample_pyarrow_table() -> pa.Table:
    return pa.Table.from_pydict(
        {"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"], "amount": [100.5, 200.75, 300.0]}
    )


class TestDetectDataFrameType:
    """Test auto-detection of dataframe types."""

    def test_detect_pandas(self, sample_pandas_df: pd.DataFrame) -> None:
        assert detect_dataframe_type(sample_pandas_df) == "pandas"

    def test_detect_polars(self, sample_polars_df: pl.DataFrame) -> None:
        assert detect_dataframe_type(sample_polars_df) == "polars"

    def test_detect_pyarrow(self, sample_pyarrow_table: pa.Table) -> None:
        assert detect_dataframe_type(sample_pyarrow_table) == "pyarrow"

    def test_detect_unsupported_type(self) -> None:
        with pytest.raises(ValueError, match="Unsupported dataframe type"):
            detect_dataframe_type({"not": "a dataframe"})


class TestPandasAdapter:
    """Test PandasAdapter."""

    def test_to_pandas(self, sample_pandas_df: pd.DataFrame) -> None:
        adapter = PandasAdapter(sample_pandas_df)
        result = adapter.to_pandas()
        pd.testing.assert_frame_equal(result, sample_pandas_df)

    def test_get_columns(self, sample_pandas_df: pd.DataFrame) -> None:
        adapter = PandasAdapter(sample_pandas_df)
        assert adapter.get_columns() == ["id", "name", "amount"]

    def test_get_dtypes(self, sample_pandas_df: pd.DataFrame) -> None:
        adapter = PandasAdapter(sample_pandas_df)
        dtypes = adapter.get_dtypes()
        assert dtypes == {"id": int, "name": str, "amount": float}

    def test_filter_rows(self, sample_pandas_df: pd.DataFrame) -> None:
        adapter = PandasAdapter(sample_pandas_df)
        result = adapter.filter_rows([True, False, True])
        assert len(result) == 2
        assert list(result["id"]) == [1, 3]

    def test_add_column(self, sample_pandas_df: pd.DataFrame) -> None:
        adapter = PandasAdapter(sample_pandas_df)
        result = adapter.add_column("status", ["active", "inactive", "active"])
        assert "status" in result.columns
        assert list(result["status"]) == ["active", "inactive", "active"]

    def test_original_type(self, sample_pandas_df: pd.DataFrame) -> None:
        adapter = PandasAdapter(sample_pandas_df)
        assert adapter.original_type == "pandas"

    def test_len(self, sample_pandas_df: pd.DataFrame) -> None:
        adapter = PandasAdapter(sample_pandas_df)
        assert len(adapter) == 3


class TestPolarsAdapter:
    """Test PolarsAdapter."""

    def test_to_pandas(self, sample_polars_df: pl.DataFrame) -> None:
        adapter = PolarsAdapter(sample_polars_df)
        result = adapter.to_pandas()
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["id", "name", "amount"]

    def test_get_columns(self, sample_polars_df: pl.DataFrame) -> None:
        adapter = PolarsAdapter(sample_polars_df)
        assert adapter.get_columns() == ["id", "name", "amount"]

    def test_get_dtypes(self, sample_polars_df: pl.DataFrame) -> None:
        adapter = PolarsAdapter(sample_polars_df)
        dtypes = adapter.get_dtypes()
        assert dtypes == {"id": int, "name": str, "amount": float}

    def test_filter_rows(self, sample_polars_df: pl.DataFrame) -> None:
        adapter = PolarsAdapter(sample_polars_df)
        result = adapter.filter_rows([True, False, True])
        assert len(result) == 2
        assert result["id"].to_list() == [1, 3]

    def test_add_column(self, sample_polars_df: pl.DataFrame) -> None:
        adapter = PolarsAdapter(sample_polars_df)
        result = adapter.add_column("status", ["active", "inactive", "active"])
        assert "status" in result.columns
        assert result["status"].to_list() == ["active", "inactive", "active"]

    def test_original_type(self, sample_polars_df: pl.DataFrame) -> None:
        adapter = PolarsAdapter(sample_polars_df)
        assert adapter.original_type == "polars"

    def test_len(self, sample_polars_df: pl.DataFrame) -> None:
        adapter = PolarsAdapter(sample_polars_df)
        assert len(adapter) == 3


class TestPyArrowAdapter:
    """Test PyArrowAdapter."""

    def test_to_pandas(self, sample_pyarrow_table: pa.Table) -> None:
        adapter = PyArrowAdapter(sample_pyarrow_table)
        result = adapter.to_pandas()
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["id", "name", "amount"]

    def test_get_columns(self, sample_pyarrow_table: pa.Table) -> None:
        adapter = PyArrowAdapter(sample_pyarrow_table)
        assert adapter.get_columns() == ["id", "name", "amount"]

    def test_get_dtypes(self, sample_pyarrow_table: pa.Table) -> None:
        adapter = PyArrowAdapter(sample_pyarrow_table)
        dtypes = adapter.get_dtypes()
        assert dtypes == {"id": int, "name": str, "amount": float}

    def test_filter_rows(self, sample_pyarrow_table: pa.Table) -> None:
        adapter = PyArrowAdapter(sample_pyarrow_table)
        result = adapter.filter_rows([True, False, True])
        assert len(result) == 2
        assert result["id"].to_pylist() == [1, 3]

    def test_add_column(self, sample_pyarrow_table: pa.Table) -> None:
        adapter = PyArrowAdapter(sample_pyarrow_table)
        result = adapter.add_column("status", ["active", "inactive", "active"])
        assert "status" in result.column_names
        assert result["status"].to_pylist() == ["active", "inactive", "active"]

    def test_original_type(self, sample_pyarrow_table: pa.Table) -> None:
        adapter = PyArrowAdapter(sample_pyarrow_table)
        assert adapter.original_type == "pyarrow"

    def test_len(self, sample_pyarrow_table: pa.Table) -> None:
        adapter = PyArrowAdapter(sample_pyarrow_table)
        assert len(adapter) == 3


class TestAdaptDataFrame:
    """Test factory function for creating adapters."""

    def test_adapt_pandas(self, sample_pandas_df: pd.DataFrame) -> None:
        adapter = adapt_dataframe(sample_pandas_df)
        assert isinstance(adapter, PandasAdapter)
        assert adapter.original_type == "pandas"

    def test_adapt_polars(self, sample_polars_df: pl.DataFrame) -> None:
        adapter = adapt_dataframe(sample_polars_df)
        assert isinstance(adapter, PolarsAdapter)
        assert adapter.original_type == "polars"

    def test_adapt_pyarrow(self, sample_pyarrow_table: pa.Table) -> None:
        adapter = adapt_dataframe(sample_pyarrow_table)
        assert isinstance(adapter, PyArrowAdapter)
        assert adapter.original_type == "pyarrow"


class TestDataTypeMapping:
    """Test that type mapping works correctly for each library."""

    def test_pandas_type_mapping(self) -> None:
        df = pd.DataFrame(
            {
                "int_col": [1, 2, 3],
                "float_col": [1.1, 2.2, 3.3],
                "str_col": ["a", "b", "c"],
                "bool_col": [True, False, True],
                "datetime_col": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            }
        )
        adapter = PandasAdapter(df)
        dtypes = adapter.get_dtypes()
        assert dtypes["int_col"] == int
        assert dtypes["float_col"] == float
        assert dtypes["str_col"] == str
        assert dtypes["bool_col"] == bool
        assert dtypes["datetime_col"] == datetime

    def test_polars_type_mapping(self) -> None:
        df = pl.DataFrame(
            {
                "int_col": [1, 2, 3],
                "float_col": [1.1, 2.2, 3.3],
                "str_col": ["a", "b", "c"],
                "bool_col": [True, False, True],
            }
        )
        adapter = PolarsAdapter(df)
        dtypes = adapter.get_dtypes()
        assert dtypes["int_col"] == int
        assert dtypes["float_col"] == float
        assert dtypes["str_col"] == str
        assert dtypes["bool_col"] == bool

    def test_pyarrow_type_mapping(self) -> None:
        table = pa.Table.from_pydict(
            {
                "int_col": [1, 2, 3],
                "float_col": [1.1, 2.2, 3.3],
                "str_col": ["a", "b", "c"],
                "bool_col": [True, False, True],
            }
        )
        adapter = PyArrowAdapter(table)
        dtypes = adapter.get_dtypes()
        assert dtypes["int_col"] == int
        assert dtypes["float_col"] == float
        assert dtypes["str_col"] == str
        assert dtypes["bool_col"] == bool


class TestPyFlinkAdapter:
    """Test PyFlinkAdapter using mocked PyFlink objects."""

    @pytest.fixture
    def mock_flink_table(self) -> Mock:
        """Create a mock PyFlink Table."""
        table = Mock()

        # Mock schema
        schema = Mock()
        schema.get_field_names.return_value = ["id", "name", "amount"]

        # Mock field data types
        def mock_get_field_data_type(field_name: str) -> Mock:
            # In PyFlink 2.x, field_type IS the logical type (no get_logical_type() call)
            field_type = Mock()

            if field_name == "id":
                field_type.__class__.__name__ = "BigIntType"
            elif field_name == "name":
                field_type.__class__.__name__ = "VarCharType"
            elif field_name == "amount":
                field_type.__class__.__name__ = "DoubleType"

            return field_type

        schema.get_field_data_type = mock_get_field_data_type
        table.get_schema.return_value = schema

        # Mock to_pandas
        table.to_pandas.return_value = pd.DataFrame(
            {"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"], "amount": [100.5, 200.75, 300.0]}
        )

        return table

    @pytest.fixture
    def mock_table_env(self) -> Mock:
        """Create a mock PyFlink TableEnvironment."""
        env = Mock()
        # from_pandas should return a new mock table
        env.from_pandas.return_value = Mock()
        return env

    def test_to_pandas(self, mock_flink_table: Mock) -> None:
        adapter = PyFlinkAdapter(mock_flink_table)
        result = adapter.to_pandas()
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["id", "name", "amount"]
        assert len(result) == 3

    def test_get_columns(self, mock_flink_table: Mock) -> None:
        adapter = PyFlinkAdapter(mock_flink_table)
        columns = adapter.get_columns()
        assert columns == ["id", "name", "amount"]

    def test_get_dtypes(self, mock_flink_table: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
        import sys
        from types import ModuleType

        pyflink_table = ModuleType("pyflink.table")
        pyflink_table.DataTypes = Mock()
        # Use monkeypatch to ensure cleanup
        monkeypatch.setitem(sys.modules, "pyflink", ModuleType("pyflink"))
        monkeypatch.setitem(sys.modules, "pyflink.table", pyflink_table)

        adapter = PyFlinkAdapter(mock_flink_table)
        dtypes = adapter.get_dtypes()
        assert dtypes == {"id": int, "name": str, "amount": float}

    def test_get_dtypes_various_types(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test type mapping for various Flink types."""
        import sys
        from types import ModuleType

        pyflink_table = ModuleType("pyflink.table")
        pyflink_table.DataTypes = Mock()
        # Use monkeypatch to ensure cleanup
        monkeypatch.setitem(sys.modules, "pyflink", ModuleType("pyflink"))
        monkeypatch.setitem(sys.modules, "pyflink.table", pyflink_table)

        table = Mock()
        schema = Mock()
        schema.get_field_names.return_value = [
            "tiny_col",
            "small_col",
            "int_col",
            "big_col",
            "float_col",
            "double_col",
            "decimal_col",
            "bool_col",
            "timestamp_col",
            "date_col",
            "char_col",
            "varchar_col",
            "unknown_col",
        ]

        def mock_get_field_data_type(field_name: str) -> Mock:
            # In PyFlink 2.x, field_type IS the logical type (no get_logical_type() call)
            field_type = Mock()

            type_map = {
                "tiny_col": "TinyIntType",
                "small_col": "SmallIntType",
                "int_col": "IntType",
                "big_col": "BigIntType",
                "float_col": "FloatType",
                "double_col": "DoubleType",
                "decimal_col": "DecimalType",
                "bool_col": "BooleanType",
                "timestamp_col": "TimestampType",
                "date_col": "DateType",
                "char_col": "CharType",
                "varchar_col": "VarCharType",
                "unknown_col": "ArrayType",  # Unsupported type
            }

            field_type.__class__.__name__ = type_map[field_name]
            return field_type

        schema.get_field_data_type = mock_get_field_data_type
        table.get_schema.return_value = schema

        adapter = PyFlinkAdapter(table)
        dtypes = adapter.get_dtypes()

        assert dtypes["tiny_col"] == int
        assert dtypes["small_col"] == int
        assert dtypes["int_col"] == int
        assert dtypes["big_col"] == int
        assert dtypes["float_col"] == float
        assert dtypes["double_col"] == float
        assert dtypes["decimal_col"] == float
        assert dtypes["bool_col"] == bool
        assert dtypes["timestamp_col"] == datetime
        assert dtypes["date_col"] == datetime
        assert dtypes["char_col"] == str
        assert dtypes["varchar_col"] == str
        assert dtypes["unknown_col"] == str  # Fallback

    def test_filter_rows(self, mock_flink_table: Mock, mock_table_env: Mock) -> None:
        adapter = PyFlinkAdapter(mock_flink_table, mock_table_env)
        adapter.filter_rows([True, False, True])

        # Verify from_pandas was called with filtered data
        assert mock_table_env.from_pandas.called
        call_args = mock_table_env.from_pandas.call_args[0][0]
        assert len(call_args) == 2
        assert list(call_args["id"]) == [1, 3]

    def test_filter_rows_without_table_env_raises(self, mock_flink_table: Mock) -> None:
        adapter = PyFlinkAdapter(mock_flink_table)  # No table_env
        with pytest.raises(ValueError, match="table_env is required for filter_rows"):
            adapter.filter_rows([True, False, True])

    def test_add_column(self, mock_flink_table: Mock, mock_table_env: Mock) -> None:
        adapter = PyFlinkAdapter(mock_flink_table, mock_table_env)
        adapter.add_column("status", ["active", "inactive", "active"])

        # Verify from_pandas was called with new column
        assert mock_table_env.from_pandas.called
        call_args = mock_table_env.from_pandas.call_args[0][0]
        assert "status" in call_args.columns
        assert list(call_args["status"]) == ["active", "inactive", "active"]

    def test_add_column_without_table_env_raises(self, mock_flink_table: Mock) -> None:
        adapter = PyFlinkAdapter(mock_flink_table)  # No table_env
        with pytest.raises(ValueError, match="table_env is required for add_column"):
            adapter.add_column("status", ["active", "inactive", "active"])

    def test_to_parquet_bytes(self, mock_flink_table: Mock) -> None:
        adapter = PyFlinkAdapter(mock_flink_table)
        parquet_bytes = adapter.to_parquet_bytes()
        assert isinstance(parquet_bytes, bytes)
        assert len(parquet_bytes) > 0

        # Verify we can read it back
        from io import BytesIO

        import pyarrow.parquet as pq

        buffer = BytesIO(parquet_bytes)
        table = pq.read_table(buffer)
        df = table.to_pandas()
        assert list(df.columns) == ["id", "name", "amount"]

    def test_len(self, mock_flink_table: Mock) -> None:
        adapter = PyFlinkAdapter(mock_flink_table)
        assert len(adapter) == 3

    def test_len_with_exception_returns_zero(self) -> None:
        """Test that __len__ returns 0 if materialization fails (e.g., unbounded stream)."""
        table = Mock()
        table.to_pandas.side_effect = Exception("Unbounded stream")

        adapter = PyFlinkAdapter(table)
        assert len(adapter) == 0

    def test_original_type(self, mock_flink_table: Mock) -> None:
        adapter = PyFlinkAdapter(mock_flink_table)
        assert adapter.original_type == "pyflink"

    def test_detect_pyflink(self) -> None:
        """Test that detect_dataframe_type recognizes PyFlink Tables."""
        # Create a mock object with pyflink.table module
        mock_table = Mock()
        mock_table.__class__.__module__ = "pyflink.table.table"

        assert detect_dataframe_type(mock_table) == "pyflink"

    def test_adapt_pyflink(self, mock_flink_table: Mock, mock_table_env: Mock) -> None:
        """Test that adapt_dataframe creates PyFlinkAdapter for Flink Tables."""
        mock_flink_table.__class__.__module__ = "pyflink.table.table"

        adapter = adapt_dataframe(mock_flink_table, table_env=mock_table_env)
        assert isinstance(adapter, PyFlinkAdapter)
        assert adapter.original_type == "pyflink"
        assert adapter.table_env is mock_table_env
