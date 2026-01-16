"""Integration tests for multi-library support with the guard decorator."""

import tempfile
from pathlib import Path

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from barbless.guard import guard
from barbless.schema import SchemaInferrer, SchemaValidator


@pytest.fixture
def temp_schema_dir() -> Path:
    """Create temporary directory for schema files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def temp_s3_dir() -> str:
    """S3 path for quarantine (will be mocked in integration tests)."""
    return "s3://test-bucket/quarantine/"


# Parametrize tests across all three dataframe libraries
DATAFRAME_LIBRARIES = [
    ("pandas", pd.DataFrame({"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"]})),
    ("polars", pl.DataFrame({"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"]})),
    (
        "pyarrow",
        pa.Table.from_pydict({"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"]}),
    ),
]


class TestSchemaInferenceMultiLibrary:
    """Test schema inference works with all dataframe libraries."""

    @pytest.mark.parametrize("lib_name,df", DATAFRAME_LIBRARIES)
    def test_infer_schema(self, lib_name: str, df: pd.DataFrame | pl.DataFrame | pa.Table) -> None:
        """Test that schema inference works for pandas, polars, and pyarrow."""
        inferrer = SchemaInferrer()
        schema = inferrer.infer(df)

        assert "id" in schema
        assert "name" in schema
        assert schema["id"] == int
        assert schema["name"] == str


class TestSchemaValidationMultiLibrary:
    """Test schema validation works with all dataframe libraries."""

    @pytest.mark.parametrize("lib_name,df", DATAFRAME_LIBRARIES)
    def test_validate_valid_data(
        self, lib_name: str, df: pd.DataFrame | pl.DataFrame | pa.Table
    ) -> None:
        """Test validation passes for valid data in all libraries."""
        schema = {"id": int, "name": str}
        validator = SchemaValidator(schema)

        valid_data, invalid_data = validator.validate(df)

        # All rows should be valid
        assert len(valid_data) == 3
        assert len(invalid_data) == 0

        # Check that output type matches input type
        if lib_name == "pandas":
            assert isinstance(valid_data, pd.DataFrame)
        elif lib_name == "polars":
            assert isinstance(valid_data, pl.DataFrame)
        elif lib_name == "pyarrow":
            assert isinstance(valid_data, pa.Table)

    def test_validate_invalid_data_pandas(self) -> None:
        """Test validation quarantines invalid rows (pandas)."""
        df = pd.DataFrame({"id": [1, "invalid", 3], "name": ["Alice", "Bob", "Charlie"]})
        schema = {"id": int, "name": str}
        validator = SchemaValidator(schema)

        valid_data, invalid_data = validator.validate(df)

        assert len(valid_data) == 2  # Rows 0 and 2
        assert len(invalid_data) == 1  # Row 1
        assert isinstance(valid_data, pd.DataFrame)
        assert isinstance(invalid_data, pd.DataFrame)

    def test_validate_invalid_data_polars(self) -> None:
        """Test validation quarantines invalid rows (polars)."""
        # Create polars DataFrame with mixed types (force object type)
        df = pl.DataFrame({"id": ["1", "invalid", "3"], "name": ["Alice", "Bob", "Charlie"]})
        schema = {"id": int, "name": str}
        validator = SchemaValidator(schema)

        valid_data, invalid_data = validator.validate(df)

        # Row with "invalid" should fail int validation
        assert len(valid_data) == 2
        assert len(invalid_data) == 1
        assert isinstance(valid_data, pl.DataFrame)
        assert isinstance(invalid_data, pl.DataFrame)

    def test_validate_invalid_data_pyarrow(self) -> None:
        """Test validation quarantines invalid rows (pyarrow)."""
        # Create pyarrow Table with mixed types
        table = pa.Table.from_pydict(
            {"id": ["1", "invalid", "3"], "name": ["Alice", "Bob", "Charlie"]}
        )
        schema = {"id": int, "name": str}
        validator = SchemaValidator(schema)

        valid_data, invalid_data = validator.validate(table)

        # Row with "invalid" should fail int validation
        assert len(valid_data) == 2
        assert len(invalid_data) == 1
        assert isinstance(valid_data, pa.Table)
        assert isinstance(invalid_data, pa.Table)

    @pytest.mark.parametrize("lib_name,df", DATAFRAME_LIBRARIES)
    def test_type_preservation(
        self, lib_name: str, df: pd.DataFrame | pl.DataFrame | pa.Table
    ) -> None:
        """Test that output type matches input type for all libraries."""
        schema = {"id": int, "name": str}
        validator = SchemaValidator(schema)

        valid_data, invalid_data = validator.validate(df)

        # Verify type preservation
        if lib_name == "pandas":
            assert isinstance(valid_data, pd.DataFrame)
            assert isinstance(invalid_data, pd.DataFrame)
        elif lib_name == "polars":
            assert isinstance(valid_data, pl.DataFrame)
            assert isinstance(invalid_data, pl.DataFrame)
        elif lib_name == "pyarrow":
            assert isinstance(valid_data, pa.Table)
            assert isinstance(invalid_data, pa.Table)


class TestGuardDecoratorMultiLibrary:
    """Test guard decorator works with all dataframe libraries."""

    @pytest.mark.parametrize("lib_name,df", DATAFRAME_LIBRARIES)
    def test_guard_passthrough_without_quarantine(
        self, lib_name: str, df: pd.DataFrame | pl.DataFrame | pa.Table
    ) -> None:
        """Test that guard passes through data when no quarantine destination is set."""

        @guard(schema="auto")
        def process_data() -> pd.DataFrame | pl.DataFrame | pa.Table:
            return df

        result = process_data()

        # Without quarantine_to, data passes through unchanged
        if lib_name == "pandas":
            assert isinstance(result, pd.DataFrame)
            pd.testing.assert_frame_equal(result, df)
        elif lib_name == "polars":
            assert isinstance(result, pl.DataFrame)
            assert result.equals(df)
        elif lib_name == "pyarrow":
            assert isinstance(result, pa.Table)
            assert result.equals(df)

    @pytest.mark.parametrize("lib_name,df", DATAFRAME_LIBRARIES)
    def test_guard_with_explicit_schema(
        self, lib_name: str, df: pd.DataFrame | pl.DataFrame | pa.Table, temp_schema_dir: Path
    ) -> None:
        """Test guard with explicit schema (no auto-inference)."""
        schema = {"id": int, "name": str}

        @guard(schema=schema)
        def process_data() -> pd.DataFrame | pl.DataFrame | pa.Table:
            return df

        result = process_data()

        # Verify type preservation
        if lib_name == "pandas":
            assert isinstance(result, pd.DataFrame)
        elif lib_name == "polars":
            assert isinstance(result, pl.DataFrame)
        elif lib_name == "pyarrow":
            assert isinstance(result, pa.Table)

    def test_guard_with_dict_input_and_output(self) -> None:
        """Test that guard works with dict input/output (edge case)."""
        schema = {"id": int, "name": str}

        @guard(schema=schema)
        def process_data() -> dict[str, int | str]:
            return {"id": 1, "name": "Alice"}

        result = process_data()

        # Dict input should return dict output
        assert isinstance(result, dict)
        assert result == {"id": 1, "name": "Alice"}


class TestCrossLibraryConversion:
    """Test that data can be validated and converted across libraries."""

    def test_pandas_to_polars_conversion(self) -> None:
        """Test pandas DataFrame validated and returned as polars."""
        df = pd.DataFrame({"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"]})
        schema = {"id": int, "name": str}
        validator = SchemaValidator(schema)

        valid_data, _ = validator.validate(df)

        # Convert valid pandas data to polars
        polars_data = pl.from_pandas(valid_data)
        assert isinstance(polars_data, pl.DataFrame)
        assert len(polars_data) == 3

    def test_polars_to_pandas_conversion(self) -> None:
        """Test polars DataFrame validated and returned as pandas."""
        df = pl.DataFrame({"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"]})
        schema = {"id": int, "name": str}
        validator = SchemaValidator(schema)

        valid_data, _ = validator.validate(df)

        # polars output can be converted to pandas
        pandas_data = valid_data.to_pandas()
        assert isinstance(pandas_data, pd.DataFrame)
        assert len(pandas_data) == 3

    def test_pyarrow_to_pandas_conversion(self) -> None:
        """Test pyarrow Table validated and returned as pandas."""
        table = pa.Table.from_pydict({"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"]})
        schema = {"id": int, "name": str}
        validator = SchemaValidator(schema)

        valid_data, _ = validator.validate(table)

        # pyarrow output can be converted to pandas
        pandas_data = valid_data.to_pandas()
        assert isinstance(pandas_data, pd.DataFrame)
        assert len(pandas_data) == 3
