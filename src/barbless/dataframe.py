"""
DataFrame adapter layer for multi-library support.

Provides a unified interface for working with pandas, polars, and pyarrow DataFrames.
The adapter pattern allows Barbless to work seamlessly with any supported library.
"""

from datetime import datetime
from typing import Any, Protocol

import pandas as pd

# Type alias for all supported dataframe types
# polars, pyarrow, and pyflink are optional dependencies, so we use string references
SupportedDataFrame = pd.DataFrame | Any  # Any covers pl.DataFrame, pa.Table, and flink.Table


class DataFrameAdapter(Protocol):
    """Protocol defining common operations across dataframe libraries."""

    def to_pandas(self) -> pd.DataFrame:
        """Convert to pandas DataFrame."""
        ...

    def get_columns(self) -> list[str]:
        """Get list of column names."""
        ...

    def get_dtypes(self) -> dict[str, type]:
        """Get column data types as Python types (int, float, str, bool, datetime)."""
        ...

    def filter_rows(self, mask: list[bool]) -> Any:
        """Filter rows by boolean mask, return same type as input."""
        ...

    def add_column(self, name: str, values: Any) -> Any:
        """Add a column with given values, return same type as input."""
        ...

    def to_parquet_bytes(self) -> bytes:
        """Convert to parquet format as bytes."""
        ...

    def __len__(self) -> int:
        """Get number of rows."""
        ...

    @property
    def original_type(self) -> str:
        """Return the original library type ('pandas', 'polars', 'pyarrow')."""
        ...


class PandasAdapter:
    """Adapter for pandas DataFrames."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df

    def to_pandas(self) -> pd.DataFrame:
        return self.df

    def get_columns(self) -> list[str]:
        return list(self.df.columns)

    def get_dtypes(self) -> dict[str, type]:
        """Map pandas dtypes to Python types."""
        schema: dict[str, type] = {}
        for column in self.df.columns:
            dtype = self.df[column].dtype
            if pd.api.types.is_integer_dtype(dtype):
                schema[column] = int
            elif pd.api.types.is_float_dtype(dtype):
                schema[column] = float
            elif pd.api.types.is_bool_dtype(dtype):
                schema[column] = bool
            elif pd.api.types.is_datetime64_any_dtype(dtype):
                schema[column] = datetime
            elif pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype):
                schema[column] = str
            else:
                schema[column] = str  # Fallback
        return schema

    def filter_rows(self, mask: list[bool]) -> pd.DataFrame:
        return self.df[mask].copy()

    def add_column(self, name: str, values: Any) -> pd.DataFrame:
        df = self.df.copy()
        df[name] = values
        return df

    def to_parquet_bytes(self) -> bytes:
        from io import BytesIO

        buffer = BytesIO()
        self.df.to_parquet(buffer, index=False, engine="pyarrow")
        buffer.seek(0)
        return buffer.getvalue()

    def __len__(self) -> int:
        return len(self.df)

    @property
    def original_type(self) -> str:
        return "pandas"


class PolarsAdapter:
    """Adapter for polars DataFrames."""

    def __init__(self, df: Any) -> None:  # pl.DataFrame
        self.df = df

    def to_pandas(self) -> pd.DataFrame:
        return self.df.to_pandas()  # type: ignore[no-any-return]

    def get_columns(self) -> list[str]:
        return list(self.df.columns)

    def get_dtypes(self) -> dict[str, type]:
        """Map polars dtypes to Python types."""
        # Import polars types dynamically
        try:
            import polars as pl
        except ImportError as e:
            raise ImportError("polars is required for PolarsAdapter") from e

        schema: dict[str, type] = {}
        for column, dtype in self.df.schema.items():
            if dtype in (
                pl.Int8,
                pl.Int16,
                pl.Int32,
                pl.Int64,
                pl.UInt8,
                pl.UInt16,
                pl.UInt32,
                pl.UInt64,
            ):
                schema[column] = int
            elif dtype in (pl.Float32, pl.Float64):
                schema[column] = float
            elif dtype == pl.Boolean:
                schema[column] = bool
            elif dtype in (pl.Datetime, pl.Date):
                schema[column] = datetime
            elif dtype == pl.String:
                schema[column] = str
            else:
                schema[column] = str  # Fallback
        return schema

    def filter_rows(self, mask: list[bool]) -> Any:  # Returns pl.DataFrame
        # Polars uses filter with boolean series
        import polars as pl

        mask_series = pl.Series(mask)
        return self.df.filter(mask_series)

    def add_column(self, name: str, values: Any) -> Any:  # Returns pl.DataFrame
        import polars as pl

        # Convert values to polars Series if needed
        if not isinstance(values, pl.Series):
            values = pl.Series(name, values)
        return self.df.with_columns(values.alias(name))

    def to_parquet_bytes(self) -> bytes:
        from io import BytesIO

        buffer = BytesIO()
        self.df.write_parquet(buffer)
        buffer.seek(0)
        return buffer.getvalue()

    def __len__(self) -> int:
        return len(self.df)

    @property
    def original_type(self) -> str:
        return "polars"


class PyArrowAdapter:
    """Adapter for pyarrow Tables."""

    def __init__(self, table: Any) -> None:  # pa.Table
        self.table = table

    def to_pandas(self) -> pd.DataFrame:
        return self.table.to_pandas()  # type: ignore[no-any-return]

    def get_columns(self) -> list[str]:
        return list(self.table.column_names)

    def get_dtypes(self) -> dict[str, type]:
        """Map pyarrow dtypes to Python types."""
        try:
            import pyarrow as pa
        except ImportError as e:
            raise ImportError("pyarrow is required for PyArrowAdapter") from e

        schema: dict[str, type] = {}
        for field in self.table.schema:
            dtype = field.type
            # Map PyArrow types to Python types
            if pa.types.is_integer(dtype):
                schema[field.name] = int
            elif pa.types.is_floating(dtype):
                schema[field.name] = float
            elif pa.types.is_boolean(dtype):
                schema[field.name] = bool
            elif pa.types.is_timestamp(dtype) or pa.types.is_date(dtype):
                schema[field.name] = datetime
            elif pa.types.is_string(dtype) or pa.types.is_unicode(dtype):
                schema[field.name] = str
            else:
                schema[field.name] = str  # Fallback
        return schema

    def filter_rows(self, mask: list[bool]) -> Any:  # Returns pa.Table
        import pyarrow as pa

        # Convert boolean list to pyarrow array
        mask_array = pa.array(mask)
        return self.table.filter(mask_array)

    def add_column(self, name: str, values: Any) -> Any:  # Returns pa.Table
        import pyarrow as pa

        # Convert values to pyarrow array if needed
        if not isinstance(values, pa.Array):
            values = pa.array(values)

        # Append column to table
        return self.table.append_column(name, values)

    def to_parquet_bytes(self) -> bytes:
        from io import BytesIO

        import pyarrow.parquet as pq

        buffer = BytesIO()
        pq.write_table(self.table, buffer)
        buffer.seek(0)
        return buffer.getvalue()

    def __len__(self) -> int:
        return len(self.table)

    @property
    def original_type(self) -> str:
        return "pyarrow"


class PyFlinkAdapter:
    """
    Adapter for PyFlink Tables (Table API).

    Supports both batch and streaming execution modes. For streaming tables,
    data is materialized to pandas for validation (which triggers execution).
    For batch tables, standard batch execution is used.

    Note: PyFlink uses lazy evaluation, so operations like to_pandas() and
    __len__() trigger actual execution. This adapter is designed for use in
    Airflow batch jobs or bounded streaming windows.
    """

    def __init__(self, table: Any, table_env: Any | None = None) -> None:  # flink.Table
        """
        Initialize PyFlink adapter.

        Args:
            table: PyFlink Table instance
            table_env: Optional TableEnvironment for creating new tables
                      (required for filter_rows and add_column operations)
        """
        self.table = table
        self.table_env = table_env

    def to_pandas(self) -> pd.DataFrame:
        """
        Convert Flink Table to pandas DataFrame.

        This triggers execution of the Flink job. For batch tables, executes
        the complete query. For streaming tables, collects available results
        (typically used with bounded windows or in testing).
        """
        return self.table.to_pandas()  # type: ignore[no-any-return]

    def get_columns(self) -> list[str]:
        """Get column names from Flink Table schema."""
        return list(self.table.get_schema().get_field_names())

    def get_dtypes(self) -> dict[str, type]:
        """Map PyFlink dtypes to Python types."""
        try:
            from pyflink.table import DataTypes  # noqa: F401 (imported for type checking)
        except ImportError as e:
            raise ImportError("pyflink is required for PyFlinkAdapter") from e

        schema: dict[str, type] = {}
        flink_schema = self.table.get_schema()

        for field_name in flink_schema.get_field_names():
            field_type = flink_schema.get_field_data_type(field_name)

            # field_type is already the logical type in PyFlink 2.x
            # Map Flink logical types to Python types
            # Check by type class name to avoid complex type hierarchies
            type_class = field_type.__class__.__name__

            if type_class in ("TinyIntType", "SmallIntType", "IntType", "BigIntType"):
                schema[field_name] = int
            elif type_class in ("FloatType", "DoubleType", "DecimalType"):
                schema[field_name] = float
            elif type_class == "BooleanType":
                schema[field_name] = bool
            elif type_class in (
                "TimestampType",
                "LocalZonedTimestampType",
                "DateType",
                "TimeType",
            ):
                schema[field_name] = datetime
            elif type_class in ("CharType", "VarCharType"):
                schema[field_name] = str
            else:
                schema[field_name] = str  # Fallback for complex types

        return schema

    def filter_rows(self, mask: list[bool]) -> Any:  # Returns flink.Table
        """
        Filter rows by boolean mask.

        This materializes the table to pandas, filters, and converts back to Flink.
        Requires table_env to be provided during initialization.

        For production use: Consider using native Flink WHERE clauses instead
        as they avoid materialization and leverage Flink's distributed processing.
        """
        if self.table_env is None:
            raise ValueError(
                "table_env is required for filter_rows operation. "
                "Pass TableEnvironment when creating PyFlinkAdapter."
            )

        # Materialize to pandas, filter, and convert back
        pandas_df = self.to_pandas()
        filtered_df = pandas_df[mask].copy()

        # Convert back to Flink Table
        return self.table_env.from_pandas(filtered_df)

    def add_column(self, name: str, values: Any) -> Any:  # Returns flink.Table
        """
        Add a column to Flink Table.

        This materializes the table, adds the column in pandas, and converts back.
        Requires table_env to be provided during initialization.

        For production use: Consider using Flink SQL expressions or Table API's
        .add_columns() / .add_or_replace_columns() for better performance.
        """
        if self.table_env is None:
            raise ValueError(
                "table_env is required for add_column operation. "
                "Pass TableEnvironment when creating PyFlinkAdapter."
            )

        # Materialize to pandas, add column, and convert back
        pandas_df = self.to_pandas()
        pandas_df[name] = values

        # Convert back to Flink Table
        return self.table_env.from_pandas(pandas_df)

    def to_parquet_bytes(self) -> bytes:
        """
        Convert to parquet format via pandas.

        This triggers Flink execution to materialize the table.
        """
        from io import BytesIO

        # Materialize to pandas first, then convert to parquet
        pandas_df = self.to_pandas()
        buffer = BytesIO()
        pandas_df.to_parquet(buffer, index=False, engine="pyarrow")
        buffer.seek(0)
        return buffer.getvalue()

    def __len__(self) -> int:
        """
        Get number of rows by materializing to pandas.

        This triggers Flink execution. For streaming tables with unbounded
        sources, this may wait indefinitely. Use only with batch tables or
        bounded streaming windows.
        """
        try:
            # Materialize and count
            pandas_df = self.to_pandas()
            return len(pandas_df)
        except Exception:
            # If materialization fails (e.g., unbounded stream), return 0
            # Callers should handle this case
            return 0

    @property
    def original_type(self) -> str:
        return "pyflink"


def detect_dataframe_type(data: Any) -> str:
    """
    Auto-detect which dataframe library the data is from.

    Args:
        data: DataFrame object (pandas, polars, pyarrow, or pyflink)

    Returns:
        Library name: "pandas", "polars", "pyarrow", or "pyflink"

    Raises:
        ValueError: If dataframe type is not supported
    """
    if isinstance(data, pd.DataFrame):
        return "pandas"

    # Check for polars (without importing if not available)
    if "polars" in str(type(data).__module__):
        return "polars"

    # Check for pyarrow (without importing if not available)
    if "pyarrow" in str(type(data).__module__):
        return "pyarrow"

    # Check for pyflink Table (without importing if not available)
    if "pyflink.table" in str(type(data).__module__):
        return "pyflink"

    raise ValueError(
        f"Unsupported dataframe type: {type(data)}. "
        "Barbless supports pandas.DataFrame, polars.DataFrame, pyarrow.Table, and pyflink.Table"
    )


def adapt_dataframe(data: Any, table_env: Any | None = None) -> DataFrameAdapter:
    """
    Convert any supported dataframe to an adapter.

    Args:
        data: DataFrame object (pandas, polars, pyarrow, or pyflink)
        table_env: Optional PyFlink TableEnvironment (only needed for PyFlink tables
                  if you need filter_rows or add_column operations)

    Returns:
        Adapter instance for the dataframe

    Raises:
        ValueError: If dataframe type is not supported
    """
    df_type = detect_dataframe_type(data)

    if df_type == "pandas":
        return PandasAdapter(data)
    elif df_type == "polars":
        return PolarsAdapter(data)
    elif df_type == "pyarrow":
        return PyArrowAdapter(data)
    elif df_type == "pyflink":
        return PyFlinkAdapter(data, table_env)
    else:
        raise ValueError(f"Unknown dataframe type: {df_type}")
