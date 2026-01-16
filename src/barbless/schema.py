"""
Schema inference, validation, and versioning.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, cast

import boto3
import pandas as pd
import yaml

from barbless.constraints import (
    DateTimeConstraints,
    NumericConstraints,
    StringConstraints,
)
from barbless.dataframe import SupportedDataFrame, adapt_dataframe


class SchemaInferrer:
    """Infer schemas from any supported DataFrame library."""

    def infer(self, data: SupportedDataFrame | dict[str, Any]) -> dict[str, type]:
        """
        Infer schema from data.

        Works with pandas, polars, and pyarrow DataFrames.

        Args:
            data: DataFrame (pandas/polars/pyarrow) or dict to infer schema from

        Returns:
            Dictionary mapping column names to Python types

        Raises:
            ValueError: If data is not a supported DataFrame or dict
        """
        if isinstance(data, dict):
            # Convert dict to pandas DataFrame for uniform processing
            data = pd.DataFrame([data])

        # Use adapter to get schema from any dataframe type
        adapter = adapt_dataframe(data)
        return adapter.get_dtypes()


class SchemaValidator:
    """Validate data against schemas."""

    def __init__(self, schema: dict[str, type | dict[str, Any]]) -> None:
        """
        Initialize validator with a schema.

        Args:
            schema: Dictionary mapping column names to types or constraint dicts.
                   Simple format: {"col": int}
                   Enhanced format: {"col": {"type": int, "precision": 38, "scale": 2}}
        """
        self.schema = schema
        # Parse schema to extract types and constraints
        self._parse_schema()

    def _parse_schema(self) -> None:
        """
        Parse schema into types and constraints.

        Populates:
            self.types: dict[str, type] - Column types
            self.constraints: dict[str, NumericConstraints | StringConstraints | DateTimeConstraints]
            self.nullable: dict[str, bool] - Whether column can be null/NaN
            self.required: dict[str, bool] - Whether column is required (must be present)
        """
        self.types: dict[str, type] = {}
        self.constraints: dict[
            str, NumericConstraints | StringConstraints | DateTimeConstraints | None
        ] = {}
        self.nullable: dict[str, bool] = {}
        self.required: dict[str, bool] = {}

        for column, spec in self.schema.items():
            if isinstance(spec, type):
                # Simple format: {"col": int}
                # Defaults: nullable=True, required=True
                self.types[column] = spec
                self.constraints[column] = None
                self.nullable[column] = True
                self.required[column] = True
            elif isinstance(spec, dict):
                # Enhanced format: {"col": {"type": int, "precision": 38, "nullable": False}}
                if "type" not in spec:
                    raise ValueError(f"Enhanced schema for '{column}' must include 'type' key")

                col_type = spec["type"]
                self.types[column] = col_type

                # Extract nullable and required flags (defaults: nullable=True, required=True)
                self.nullable[column] = spec.get("nullable", True)
                self.required[column] = spec.get("required", True)

                # Build constraints based on type
                if col_type in (int, float):
                    # Numeric constraints
                    self.constraints[column] = NumericConstraints(
                        precision=spec.get("precision"),
                        scale=spec.get("scale"),
                        min_value=spec.get("min"),
                        max_value=spec.get("max"),
                    )
                elif col_type is str:
                    # String constraints
                    self.constraints[column] = StringConstraints(
                        max_length=spec.get("max_length"),
                        forbidden_chars=spec.get("forbidden_chars"),
                        strip_whitespace=spec.get("strip_whitespace", False),
                    )
                elif col_type is datetime:
                    # DateTime constraints
                    self.constraints[column] = DateTimeConstraints(
                        min_date=spec.get("min_date"),
                        max_date=spec.get("max_date"),
                        require_timezone=spec.get("require_timezone", False),
                    )
                else:
                    self.constraints[column] = None
            else:
                raise ValueError(
                    f"Invalid schema spec for '{column}': must be type or dict, got {type(spec)}"
                )

    def validate(
        self, data: SupportedDataFrame | dict[str, Any]
    ) -> tuple[SupportedDataFrame, SupportedDataFrame]:
        """
        Validate data against schema.

        Performs row-level validation - each row either passes completely or is quarantined.
        A row is invalid if:
        - Missing required columns
        - Extra columns (schema drift)
        - Type mismatches (value cannot be coerced to expected type)

        Works with pandas, polars, and pyarrow DataFrames. Returns same type as input.

        Args:
            data: Data to validate (pandas/polars/pyarrow DataFrame or dict)

        Returns:
            Tuple of (valid_data, invalid_data) in the same format as input

        Raises:
            ValueError: If data is not a supported DataFrame or dict
        """
        # Remember if input was dict for later conversion back
        input_was_dict = isinstance(data, dict)

        if isinstance(data, dict):
            data = pd.DataFrame([data])

        # Use adapter for multi-library support
        adapter = adapt_dataframe(data)
        original_type = adapter.original_type

        # Convert to pandas for validation (internal format)
        pandas_data = adapter.to_pandas()

        # Check for schema drift - missing or extra columns
        data_columns = set(pandas_data.columns)
        schema_columns = set(self.types.keys())

        missing_columns = schema_columns - data_columns
        extra_columns = data_columns - schema_columns

        # Check if any missing columns are required
        required_missing = {col for col in missing_columns if self.required.get(col, True)}

        # If required columns are missing or there are extra columns, all rows are invalid
        if required_missing or extra_columns:
            empty_df = pd.DataFrame(columns=pandas_data.columns)
            return (
                self._convert_to_original_type(empty_df, original_type, input_was_dict),
                self._convert_to_original_type(pandas_data, original_type, input_was_dict),
            )

        # Validate each row's types and constraints
        # Use numpy boolean array to avoid pandas compatibility issues
        import numpy as np

        valid_mask = np.array([True] * len(pandas_data), dtype=bool)

        for i, idx in enumerate(pandas_data.index):
            for column, expected_type in self.types.items():
                # Skip columns not present in data (already handled above for required columns)
                if column not in pandas_data.columns:
                    continue

                value = pandas_data.loc[idx, column]

                # Handle None/NaN with nullable check
                if pd.isna(value):
                    # Check if this column allows null values
                    if not self.nullable.get(column, True):
                        # Null value in non-nullable column - invalid row
                        valid_mask[i] = False
                        break
                    # Null is allowed, skip to next column
                    continue

                # Validate type
                if not self._is_valid_type(value, expected_type):
                    valid_mask[i] = False
                    break  # Row is invalid, skip remaining columns

                # Validate constraints (if any)
                constraint = self.constraints.get(column)
                if constraint is not None:
                    is_valid, _error_msg = constraint.validate(value)
                    if not is_valid:
                        valid_mask[i] = False
                        # Log the constraint violation for debugging
                        # (In production, this would be in the quarantine metadata)
                        break  # Row is invalid, skip remaining columns

        valid_data = pandas_data[valid_mask].copy()
        invalid_data = pandas_data[~valid_mask].copy()

        # Convert back to original dataframe type
        return (
            self._convert_to_original_type(valid_data, original_type, input_was_dict),
            self._convert_to_original_type(invalid_data, original_type, input_was_dict),
        )

    def _convert_to_original_type(
        self, pandas_df: pd.DataFrame, original_type: str, as_dict: bool = False
    ) -> Any:
        """
        Convert pandas DataFrame back to original dataframe type.

        Args:
            pandas_df: Pandas DataFrame to convert
            original_type: Original library type ("pandas", "polars", "pyarrow")
            as_dict: If True, return first row as dict (for dict inputs)

        Returns:
            DataFrame in original type, or dict if as_dict=True
        """
        if as_dict:
            # Return first row as dict if data exists
            return pandas_df.to_dict(orient="records")[0] if len(pandas_df) > 0 else {}

        if original_type == "pandas":
            return pandas_df

        elif original_type == "polars":
            try:
                import polars as pl

                return pl.from_pandas(pandas_df)
            except ImportError as e:
                raise ImportError(
                    "polars is required to return polars DataFrames. "
                    "Install with: pip install 'barbless[polars]'"
                ) from e

        elif original_type == "pyarrow":
            try:
                import pyarrow as pa

                return pa.Table.from_pandas(pandas_df)
            except ImportError as e:
                raise ImportError(
                    "pyarrow is required to return pyarrow Tables. "
                    "Install with: pip install 'barbless[pyarrow]'"
                ) from e

        else:
            raise ValueError(f"Unknown original type: {original_type}")

    def _is_valid_type(self, value: Any, expected_type: type) -> bool:
        """
        Check if a value matches the expected type.

        Allows for reasonable type coercion (e.g., int can be float).

        Args:
            value: The value to check
            expected_type: The expected Python type

        Returns:
            True if value is valid for the type, False otherwise
        """
        # Direct instance check
        if isinstance(value, expected_type):
            return True

        # Special case: int values can satisfy float type
        if expected_type is float and isinstance(value, int):
            return True

        # Try to convert/validate string representations
        if expected_type is int:
            try:
                int(value)
                return True
            except (ValueError, TypeError):
                return False

        if expected_type is float:
            try:
                float(value)
                return True
            except (ValueError, TypeError):
                return False

        if expected_type is bool:
            # Only accept actual booleans, not truthy values
            return isinstance(value, bool)

        if expected_type is datetime:
            # Accept datetime objects or valid datetime strings
            if isinstance(value, datetime):
                return True
            try:
                pd.to_datetime(value)
                return True
            except (ValueError, TypeError):
                return False

        # str type is permissive - most things can be strings
        return expected_type is str


def serialize_schema(schema: dict[str, type]) -> dict[str, str]:
    """
    Convert schema to YAML-serializable format.

    Args:
        schema: Schema dict mapping column names to Python types

    Returns:
        Dict mapping column names to type names (as strings)
    """
    type_to_name = {
        int: "int",
        float: "float",
        str: "str",
        bool: "bool",
        datetime: "datetime",
    }

    serialized: dict[str, str] = {}
    for column, col_type in schema.items():
        if col_type not in type_to_name:
            # Fallback for unknown types
            serialized[column] = str(col_type)
        else:
            serialized[column] = type_to_name[col_type]

    return serialized


def deserialize_schema(serialized: dict[str, str]) -> dict[str, type]:
    """
    Convert serialized schema back to Python types.

    Args:
        serialized: Dict mapping column names to type names (as strings)

    Returns:
        Schema dict mapping column names to Python types

    Raises:
        ValueError: If a type name is not recognized
    """
    name_to_type = {
        "int": int,
        "float": float,
        "str": str,
        "bool": bool,
        "datetime": datetime,
    }

    schema: dict[str, type] = {}
    for column, type_name in serialized.items():
        if type_name not in name_to_type:
            raise ValueError(f"Unknown type name: {type_name}")
        schema[column] = name_to_type[type_name]

    return schema


def save_schema(schema: dict[str, type], path: str | Path) -> None:
    """
    Save schema to YAML file (local or S3).

    Args:
        schema: Schema to save
        path: File path (local path or s3://bucket/key)
    """
    serialized = serialize_schema(schema)
    yaml_content = yaml.safe_dump(serialized, default_flow_style=False, sort_keys=False)

    path_str = str(path)
    if path_str.startswith("s3://"):
        # S3 path - write to S3
        _save_to_s3(yaml_content, path_str)
    else:
        # Local path
        local_path = Path(path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        with local_path.open("w") as f:
            f.write(yaml_content)


def load_schema(path: str | Path) -> dict[str, type]:
    """
    Load schema from YAML file (local or S3).

    Args:
        path: File path (local path or s3://bucket/key)

    Returns:
        Loaded schema

    Raises:
        FileNotFoundError: If schema file doesn't exist
    """
    path_str = str(path)
    if path_str.startswith("s3://"):
        # S3 path - load from S3
        yaml_content = _load_from_s3(path_str)
    else:
        # Local path
        local_path = Path(path)
        if not local_path.exists():
            raise FileNotFoundError(f"Schema file not found: {local_path}")
        with local_path.open("r") as f:
            yaml_content = f.read()

    serialized = yaml.safe_load(yaml_content)
    return deserialize_schema(serialized)


def _save_to_s3(content: str, s3_path: str) -> None:
    """
    Save content to S3.

    Args:
        content: YAML content to save
        s3_path: S3 path in format s3://bucket/key

    Raises:
        ValueError: If S3 path format is invalid
    """
    if not s3_path.startswith("s3://"):
        raise ValueError(f"Invalid S3 path: {s3_path}")

    # Parse s3://bucket/key
    parts = s3_path[5:].split("/", 1)
    if len(parts) < 2:
        raise ValueError(f"Invalid S3 path (missing key): {s3_path}")

    bucket = parts[0]
    key = parts[1]

    s3_client = boto3.client("s3")
    s3_client.put_object(Bucket=bucket, Key=key, Body=content.encode("utf-8"))


def _load_from_s3(s3_path: str) -> str:
    """
    Load content from S3.

    Args:
        s3_path: S3 path in format s3://bucket/key

    Returns:
        Content as string

    Raises:
        FileNotFoundError: If object doesn't exist in S3
        ValueError: If S3 path format is invalid
    """
    if not s3_path.startswith("s3://"):
        raise ValueError(f"Invalid S3 path: {s3_path}")

    # Parse s3://bucket/key
    parts = s3_path[5:].split("/", 1)
    if len(parts) < 2:
        raise ValueError(f"Invalid S3 path (missing key): {s3_path}")

    bucket = parts[0]
    key = parts[1]

    s3_client = boto3.client("s3")
    try:
        response = s3_client.get_object(Bucket=bucket, Key=key)
        body = cast("bytes", response["Body"].read())
        return body.decode("utf-8")
    except s3_client.exceptions.NoSuchKey as e:
        raise FileNotFoundError(f"Schema file not found in S3: {s3_path}") from e
