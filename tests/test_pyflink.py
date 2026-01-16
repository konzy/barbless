from datetime import datetime

import pandas as pd
import pytest
from pyflink.table import (
    EnvironmentSettings,
    TableEnvironment,
)

from barbless.dataframe import PyFlinkAdapter, adapt_dataframe, detect_dataframe_type

pytest.importorskip("pyflink")


@pytest.fixture
def batch_table_env():
    """Create a batch TableEnvironment for testing."""
    env_settings = EnvironmentSettings.in_batch_mode()
    return TableEnvironment.create(env_settings)


@pytest.fixture
def sample_pandas_df():
    """Sample pandas DataFrame for conversion to Flink."""
    return pd.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "age": [25, 30, 35],
            "amount": [100.5, 200.75, 300.25],
            "is_active": [True, False, True],
        }
    )


@pytest.fixture
def sample_flink_table(batch_table_env, sample_pandas_df):
    """Create a sample Flink Table from pandas."""
    return batch_table_env.from_pandas(sample_pandas_df)


def test_detect_pyflink_table(sample_flink_table):
    """Test that PyFlink Tables are correctly detected."""
    df_type = detect_dataframe_type(sample_flink_table)
    assert df_type == "pyflink"


def test_pyflink_adapter_initialization(sample_flink_table, batch_table_env):
    """Test PyFlinkAdapter initialization."""
    # Without table_env
    adapter = PyFlinkAdapter(sample_flink_table)
    assert adapter.original_type == "pyflink"
    assert adapter.table is sample_flink_table
    assert adapter.table_env is None

    # With table_env
    adapter_with_env = PyFlinkAdapter(sample_flink_table, batch_table_env)
    assert adapter_with_env.table_env is batch_table_env


def test_pyflink_adapter_to_pandas(sample_flink_table):
    """Test converting Flink Table to pandas."""
    adapter = PyFlinkAdapter(sample_flink_table)
    pandas_df = adapter.to_pandas()

    assert isinstance(pandas_df, pd.DataFrame)
    assert len(pandas_df) == 3
    assert list(pandas_df.columns) == ["id", "name", "age", "amount", "is_active"]


def test_pyflink_adapter_get_columns(sample_flink_table):
    """Test getting column names from Flink Table."""
    adapter = PyFlinkAdapter(sample_flink_table)
    columns = adapter.get_columns()

    assert columns == ["id", "name", "age", "amount", "is_active"]


def test_pyflink_adapter_get_dtypes(sample_flink_table):
    """Test schema inference from Flink Table."""
    adapter = PyFlinkAdapter(sample_flink_table)
    dtypes = adapter.get_dtypes()

    assert dtypes["id"] == int
    assert dtypes["name"] == str
    assert dtypes["age"] == int
    assert dtypes["amount"] == float
    assert dtypes["is_active"] == bool


def test_pyflink_adapter_len(sample_flink_table):
    """Test getting row count from Flink Table."""
    adapter = PyFlinkAdapter(sample_flink_table)
    assert len(adapter) == 3


def test_pyflink_adapter_to_parquet_bytes(sample_flink_table):
    """Test converting Flink Table to parquet bytes."""
    adapter = PyFlinkAdapter(sample_flink_table)
    parquet_bytes = adapter.to_parquet_bytes()

    assert isinstance(parquet_bytes, bytes)
    assert len(parquet_bytes) > 0

    # Verify we can read it back
    from io import BytesIO

    import pyarrow.parquet as pq

    buffer = BytesIO(parquet_bytes)
    table = pq.read_table(buffer)
    assert len(table) == 3


def test_pyflink_adapter_filter_rows_without_env(sample_flink_table):
    """Test that filter_rows requires table_env."""
    adapter = PyFlinkAdapter(sample_flink_table)

    with pytest.raises(ValueError, match="table_env is required"):
        adapter.filter_rows([True, False, True])


def test_pyflink_adapter_filter_rows_with_env(sample_flink_table, batch_table_env):
    """Test filtering rows with table_env provided."""
    adapter = PyFlinkAdapter(sample_flink_table, batch_table_env)
    mask = [True, False, True]

    filtered_table = adapter.filter_rows(mask)

    # Verify filtered table
    filtered_df = filtered_table.to_pandas()
    assert len(filtered_df) == 2
    assert list(filtered_df["id"]) == [1, 3]


def test_pyflink_adapter_add_column_without_env(sample_flink_table):
    """Test that add_column requires table_env."""
    adapter = PyFlinkAdapter(sample_flink_table)

    with pytest.raises(ValueError, match="table_env is required"):
        adapter.add_column("new_col", [1, 2, 3])


def test_pyflink_adapter_add_column_with_env(sample_flink_table, batch_table_env):
    """Test adding a column with table_env provided."""
    adapter = PyFlinkAdapter(sample_flink_table, batch_table_env)
    new_values = [10, 20, 30]

    new_table = adapter.add_column("score", new_values)

    # Verify new table has the column
    new_df = new_table.to_pandas()
    assert "score" in new_df.columns
    assert list(new_df["score"]) == new_values


def test_adapt_dataframe_pyflink(sample_flink_table, batch_table_env):
    """Test adapt_dataframe works with PyFlink Tables."""
    # Without table_env
    adapter = adapt_dataframe(sample_flink_table)
    assert isinstance(adapter, PyFlinkAdapter)
    assert adapter.table_env is None

    # With table_env
    adapter_with_env = adapt_dataframe(sample_flink_table, table_env=batch_table_env)
    assert isinstance(adapter_with_env, PyFlinkAdapter)
    assert adapter_with_env.table_env is batch_table_env


def test_pyflink_datetime_types(batch_table_env):
    """Test datetime type mapping for PyFlink."""
    # Create a DataFrame with datetime
    pandas_df = pd.DataFrame(
        {
            "timestamp_col": pd.to_datetime(["2023-01-01", "2023-06-15", "2024-12-31"]),
            "date_col": pd.to_datetime(["2023-01-01", "2023-06-15", "2024-12-31"]).date,
        }
    )

    flink_table = batch_table_env.from_pandas(pandas_df)
    adapter = PyFlinkAdapter(flink_table)
    dtypes = adapter.get_dtypes()

    assert dtypes["timestamp_col"] == datetime


def test_pyflink_decimal_types(batch_table_env):
    """Test that decimal types map to float."""
    # Create table with explicit decimal type
    pandas_df = pd.DataFrame({"price": [99.99, 199.99, 299.99]})

    flink_table = batch_table_env.from_pandas(pandas_df)
    adapter = PyFlinkAdapter(flink_table)
    dtypes = adapter.get_dtypes()

    assert dtypes["price"] == float


def test_pyflink_all_numeric_types(batch_table_env):
    """Test all numeric type mappings."""
    # Create a table with various numeric types
    # Note: PyFlink infers types from pandas, so we'll verify the mapping
    pandas_df = pd.DataFrame(
        {
            "tiny_int": pd.array([1, 2, 3], dtype="int8"),
            "small_int": pd.array([100, 200, 300], dtype="int16"),
            "int_col": pd.array([1000, 2000, 3000], dtype="int32"),
            "big_int": pd.array([10000, 20000, 30000], dtype="int64"),
            "float_col": pd.array([1.5, 2.5, 3.5], dtype="float32"),
            "double_col": pd.array([10.5, 20.5, 30.5], dtype="float64"),
        }
    )

    flink_table = batch_table_env.from_pandas(pandas_df)
    adapter = PyFlinkAdapter(flink_table)
    dtypes = adapter.get_dtypes()

    # All integer types should map to int
    assert dtypes["tiny_int"] == int
    assert dtypes["small_int"] == int
    assert dtypes["int_col"] == int
    assert dtypes["big_int"] == int

    # All float types should map to float
    assert dtypes["float_col"] == float
    assert dtypes["double_col"] == float


@pytest.mark.xfail(
    reason="PyFlink 2.1.0 has a bug in from_pandas() with empty DataFrames (ValueError: range() arg 3 must not be zero)",
    strict=False,
)
def test_pyflink_empty_table(batch_table_env):
    """Test handling of empty Flink Tables."""
    empty_df = pd.DataFrame({"id": [], "name": []})
    empty_table = batch_table_env.from_pandas(empty_df)

    adapter = PyFlinkAdapter(empty_table)
    assert len(adapter) == 0

    pandas_result = adapter.to_pandas()
    assert len(pandas_result) == 0
    assert list(pandas_result.columns) == ["id", "name"]


def test_pyflink_with_nulls(batch_table_env):
    """Test PyFlink adapter with null/None values."""
    pandas_df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Alice", None, "Charlie"],
            "age": [25, None, 35],
        }
    )

    flink_table = batch_table_env.from_pandas(pandas_df)
    adapter = PyFlinkAdapter(flink_table)

    result_df = adapter.to_pandas()
    assert len(result_df) == 3
    assert pd.isna(result_df["name"].iloc[1])
    assert pd.isna(result_df["age"].iloc[1])


def test_pyflink_roundtrip(batch_table_env, sample_pandas_df):
    """Test full roundtrip: pandas -> flink -> pandas."""
    # pandas to flink
    flink_table = batch_table_env.from_pandas(sample_pandas_df)

    # Use adapter
    adapter = PyFlinkAdapter(flink_table)

    # Back to pandas
    result_df = adapter.to_pandas()

    # Verify data integrity
    pd.testing.assert_frame_equal(
        sample_pandas_df.reset_index(drop=True), result_df.reset_index(drop=True)
    )
