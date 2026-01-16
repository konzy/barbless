"""Tests for schema inference and validation."""

from datetime import datetime
from pathlib import Path

import boto3
import pandas as pd
import pytest
from moto import mock_aws

from barbless.schema import (
    SchemaInferrer,
    SchemaValidator,
    deserialize_schema,
    load_schema,
    save_schema,
    serialize_schema,
)


class TestSchemaInferrer:
    """Tests for SchemaInferrer."""

    def test_infer_from_dataframe(self) -> None:
        """Test schema inference from DataFrame."""
        df = pd.DataFrame(
            {
                "id": [1, 2, 3],
                "name": ["Alice", "Bob", "Charlie"],
                "amount": [10.5, 20.3, 30.1],
                "active": [True, False, True],
                "created_at": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            }
        )

        inferrer = SchemaInferrer()
        schema = inferrer.infer(df)

        assert schema == {
            "id": int,
            "name": str,
            "amount": float,
            "active": bool,
            "created_at": datetime,
        }

    def test_infer_from_dict(self) -> None:
        """Test schema inference from dict."""
        data = {"id": 1, "name": "Alice", "amount": 10.5}

        inferrer = SchemaInferrer()
        schema = inferrer.infer(data)

        assert schema == {"id": int, "name": str, "amount": float}

    def test_infer_invalid_input(self) -> None:
        """Test that invalid input raises ValueError."""
        inferrer = SchemaInferrer()

        with pytest.raises(ValueError, match="Unsupported dataframe type"):
            inferrer.infer([1, 2, 3])  # type: ignore[arg-type]


class TestSchemaValidator:
    """Tests for SchemaValidator."""

    def test_validate_all_valid(self) -> None:
        """Test validation when all rows are valid."""
        schema = {"id": int, "name": str, "amount": float}
        df = pd.DataFrame({"id": [1, 2, 3], "name": ["A", "B", "C"], "amount": [1.0, 2.0, 3.0]})

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        assert len(valid) == 3
        assert len(invalid) == 0

    def test_validate_some_invalid(self) -> None:
        """Test validation when some rows have type mismatches."""
        schema = {"id": int, "name": str}
        df = pd.DataFrame({"id": [1, "invalid", 3], "name": ["A", "B", "C"]})

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        assert len(valid) == 2
        assert len(invalid) == 1
        assert invalid.iloc[0]["id"] == "invalid"

    def test_validate_schema_drift_missing_column(self) -> None:
        """Test validation when data is missing a required column."""
        schema = {"id": int, "name": str, "email": str}
        df = pd.DataFrame({"id": [1, 2], "name": ["A", "B"]})  # Missing 'email'

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # All rows should be invalid due to schema drift
        assert len(valid) == 0
        assert len(invalid) == 2

    def test_validate_schema_drift_extra_column(self) -> None:
        """Test validation when data has extra columns."""
        schema = {"id": int, "name": str}
        df = pd.DataFrame({"id": [1, 2], "name": ["A", "B"], "extra": ["X", "Y"]})

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # All rows should be invalid due to schema drift
        assert len(valid) == 0
        assert len(invalid) == 2

    def test_validate_with_none_values(self) -> None:
        """Test that None/NaN values are considered valid."""
        schema = {"id": int, "name": str}
        df = pd.DataFrame({"id": [1, None, 3], "name": ["A", "B", None]})

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # All rows should be valid (None is acceptable)
        assert len(valid) == 3
        assert len(invalid) == 0

    def test_validate_dict_input(self) -> None:
        """Test validation with dict input."""
        schema = {"id": int, "name": str}
        data = {"id": 1, "name": "Alice"}

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(data)

        # Dict input returns dict output
        assert isinstance(valid, dict)
        assert isinstance(invalid, dict)
        assert valid == {"id": 1, "name": "Alice"}
        assert invalid == {}


class TestSchemaSerialization:
    """Tests for schema serialization functions."""

    def test_serialize_schema(self) -> None:
        """Test serializing schema to string format."""
        schema = {"id": int, "name": str, "amount": float, "active": bool, "created_at": datetime}

        serialized = serialize_schema(schema)

        assert serialized == {
            "id": "int",
            "name": "str",
            "amount": "float",
            "active": "bool",
            "created_at": "datetime",
        }

    def test_deserialize_schema(self) -> None:
        """Test deserializing schema from string format."""
        serialized = {"id": "int", "name": "str", "amount": "float", "active": "bool"}

        schema = deserialize_schema(serialized)

        assert schema == {"id": int, "name": str, "amount": float, "active": bool}

    def test_deserialize_unknown_type(self) -> None:
        """Test that unknown type names raise ValueError."""
        serialized = {"id": "unknown_type"}

        with pytest.raises(ValueError, match="Unknown type name"):
            deserialize_schema(serialized)

    def test_save_and_load_schema(self, tmp_path: Path) -> None:
        """Test saving and loading schema to/from file."""
        schema = {"id": int, "name": str, "amount": float}
        schema_file = tmp_path / "schemas" / "test_schema.yaml"

        # Save schema
        save_schema(schema, schema_file)
        assert schema_file.exists()

        # Load schema
        loaded_schema = load_schema(schema_file)
        assert loaded_schema == schema

    def test_load_nonexistent_schema(self, tmp_path: Path) -> None:
        """Test that loading nonexistent schema raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_schema(tmp_path / "nonexistent.yaml")


class TestS3SchemaStorage:
    """Tests for S3 schema storage functionality."""

    @mock_aws
    def test_save_and_load_schema_from_s3(self) -> None:
        """Test saving and loading schema to/from S3."""
        # Create mock S3 bucket
        s3_client = boto3.client("s3", region_name="us-east-1")
        bucket_name = "test-barbless-schemas"
        s3_client.create_bucket(Bucket=bucket_name)

        # Save schema to S3
        schema = {"id": int, "name": str, "amount": float}
        s3_path = f"s3://{bucket_name}/schemas/orders/v2024-01-01.yaml"
        save_schema(schema, s3_path)

        # Verify object exists in S3
        response = s3_client.list_objects_v2(Bucket=bucket_name, Prefix="schemas/")
        assert response["KeyCount"] == 1
        assert response["Contents"][0]["Key"] == "schemas/orders/v2024-01-01.yaml"

        # Load schema from S3
        loaded_schema = load_schema(s3_path)
        assert loaded_schema == schema

    @mock_aws
    def test_load_nonexistent_s3_schema(self) -> None:
        """Test that loading nonexistent S3 schema raises FileNotFoundError."""
        # Create mock S3 bucket
        s3_client = boto3.client("s3", region_name="us-east-1")
        bucket_name = "test-barbless-schemas"
        s3_client.create_bucket(Bucket=bucket_name)

        s3_path = f"s3://{bucket_name}/schemas/nonexistent.yaml"
        with pytest.raises(FileNotFoundError, match="Schema file not found in S3"):
            load_schema(s3_path)

    @mock_aws
    def test_save_schema_to_s3_with_nested_path(self) -> None:
        """Test saving schema to S3 with deeply nested path."""
        # Create mock S3 bucket
        s3_client = boto3.client("s3", region_name="us-east-1")
        bucket_name = "test-barbless-schemas"
        s3_client.create_bucket(Bucket=bucket_name)

        # Save schema with nested path
        schema = {"id": int, "active": bool}
        s3_path = f"s3://{bucket_name}/production/schemas/2024/01/orders.yaml"
        save_schema(schema, s3_path)

        # Verify saved correctly
        loaded_schema = load_schema(s3_path)
        assert loaded_schema == schema

    def test_save_schema_invalid_s3_path(self) -> None:
        """Test that invalid S3 path raises ValueError."""
        schema = {"id": int}
        # S3 path without key (just bucket)
        with pytest.raises(ValueError, match="Invalid S3 path"):
            save_schema(schema, "s3://just-bucket")

    def test_load_schema_invalid_s3_path(self) -> None:
        """Test that loading with invalid S3 path raises ValueError."""
        # S3 path without key (just bucket)
        with pytest.raises(ValueError, match="Invalid S3 path"):
            load_schema("s3://just-bucket")


class TestSchemaValidatorEdgeCases:
    """Tests for SchemaValidator edge cases and type coercion."""

    def test_validate_int_as_float(self) -> None:
        """Test that int values are accepted for float type."""
        schema = {"amount": float}
        df = pd.DataFrame({"amount": [1, 2, 3]})  # Integers

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # All should be valid (int can satisfy float)
        assert len(valid) == 3
        assert len(invalid) == 0

    def test_validate_string_convertible_to_int(self) -> None:
        """Test that string numbers can be validated as int."""
        schema = {"id": int}
        df = pd.DataFrame({"id": ["1", "2", "3"]})

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # String numbers should be valid for int
        assert len(valid) == 3
        assert len(invalid) == 0

    def test_validate_string_convertible_to_float(self) -> None:
        """Test that string numbers can be validated as float."""
        schema = {"amount": float}
        df = pd.DataFrame({"amount": ["1.5", "2.5", "3.5"]})

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # String numbers should be valid for float
        assert len(valid) == 3
        assert len(invalid) == 0

    def test_validate_datetime_string(self) -> None:
        """Test that datetime strings are validated correctly."""
        schema = {"created_at": datetime}
        df = pd.DataFrame({"created_at": ["2024-01-01", "2024-01-02", "not-a-date"]})

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # First two should be valid, last should be invalid
        assert len(valid) == 2
        assert len(invalid) == 1

    def test_validate_bool_strict(self) -> None:
        """Test that bool validation is strict (not just truthy)."""
        schema = {"active": bool}
        df = pd.DataFrame({"active": [True, False, 1]})  # 1 is truthy but not bool

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # Only True and False should be valid
        assert len(valid) == 2
        assert len(invalid) == 1

    def test_validate_str_accepts_most_types(self) -> None:
        """Test that str type accepts most values."""
        schema = {"value": str}
        df = pd.DataFrame({"value": ["text", 123, 45.6]})

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # All should be valid (str is permissive)
        assert len(valid) == 3
        assert len(invalid) == 0

    def test_validate_invalid_type_conversion(self) -> None:
        """Test that invalid type conversions are caught."""
        schema = {"id": int}
        df = pd.DataFrame({"id": [1, "not_a_number", 3]})

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        assert len(valid) == 2
        assert len(invalid) == 1
        assert invalid.iloc[0]["id"] == "not_a_number"


class TestSerializationEdgeCases:
    """Tests for schema serialization edge cases."""

    def test_serialize_unknown_type(self) -> None:
        """Test serializing schema with unknown type falls back to str()."""

        class CustomType:
            pass

        schema = {"custom": CustomType}
        serialized = serialize_schema(schema)

        # Should convert to string representation
        assert "custom" in serialized
        assert isinstance(serialized["custom"], str)


class TestSchemaValidatorWithConstraints:
    """Tests for SchemaValidator with enhanced constraint support."""

    def test_validate_with_precision_constraint(self) -> None:
        """Test validation with numeric precision constraint."""
        schema = {"amount": {"type": float, "precision": 10, "scale": 2}}
        df = pd.DataFrame(
            {
                "amount": [
                    123.45,  # Valid
                    12345678.12,  # Valid - 10 total digits
                    12345678901.12,  # Invalid - 13 total digits
                ]
            }
        )

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        assert len(valid) == 2
        assert len(invalid) == 1
        # Third row should be invalid
        assert invalid.iloc[0]["amount"] == 12345678901.12

    def test_validate_with_scale_constraint(self) -> None:
        """Test validation with numeric scale constraint."""
        schema = {"price": {"type": float, "scale": 2}}
        df = pd.DataFrame(
            {
                "price": [
                    10.99,  # Valid - 2 decimal places
                    20.5,  # Valid - 1 decimal place
                    30.123,  # Invalid - 3 decimal places
                ]
            }
        )

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        assert len(valid) == 2
        assert len(invalid) == 1

    def test_validate_with_forbidden_chars(self) -> None:
        """Test validation with string forbidden characters."""
        schema = {"name": {"type": str, "forbidden_chars": ["\x00", "\x1a"]}}
        df = pd.DataFrame(
            {
                "name": [
                    "John Doe",  # Valid
                    "Jane\x00Smith",  # Invalid - NULL byte
                    "Bob\x1aJones",  # Invalid - EOF character
                ]
            }
        )

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        assert len(valid) == 1
        assert len(invalid) == 2

    def test_validate_with_max_length(self) -> None:
        """Test validation with string max length."""
        schema = {"code": {"type": str, "max_length": 5}}
        df = pd.DataFrame({"code": ["ABC", "12345", "TOOLONG"]})

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        assert len(valid) == 2
        assert len(invalid) == 1

    def test_validate_with_datetime_constraints(self) -> None:
        """Test validation with datetime constraints."""
        from datetime import UTC

        min_date = datetime(2024, 1, 1, tzinfo=UTC)
        max_date = datetime(2024, 12, 31, tzinfo=UTC)
        schema = {
            "event_date": {
                "type": datetime,
                "min_date": min_date,
                "max_date": max_date,
                "require_timezone": True,
            }
        }

        df = pd.DataFrame(
            {
                "event_date": [
                    datetime(2024, 6, 1, tzinfo=UTC),  # Valid
                    datetime(2023, 12, 1, tzinfo=UTC),  # Invalid - too early
                    datetime(2025, 1, 1, tzinfo=UTC),  # Invalid - too late
                ]
            }
        )

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        assert len(valid) == 1
        assert len(invalid) == 2

    def test_validate_with_min_max_value(self) -> None:
        """Test validation with min/max value constraints."""
        schema = {"quantity": {"type": int, "min": 0, "max": 100}}
        df = pd.DataFrame({"quantity": [50, -5, 150]})

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        assert len(valid) == 1  # Only 50 is valid
        assert len(invalid) == 2

    def test_validate_mixed_simple_and_enhanced_schema(self) -> None:
        """Test validation with both simple and enhanced schema formats."""
        schema = {
            "id": int,  # Simple format
            "amount": {"type": float, "precision": 10, "scale": 2},  # Enhanced
            "name": str,  # Simple format
            "code": {"type": str, "max_length": 10},  # Enhanced
        }

        df = pd.DataFrame(
            {
                "id": [1, 2],
                "amount": [100.50, 200.75],
                "name": ["Alice", "Bob"],
                "code": ["A123", "B456"],
            }
        )

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        assert len(valid) == 2
        assert len(invalid) == 0

    def test_validate_enhanced_schema_missing_type_key(self) -> None:
        """Test that enhanced schema without 'type' key raises ValueError."""
        schema = {"amount": {"precision": 10}}  # Missing 'type' key

        with pytest.raises(ValueError, match="must include 'type' key"):
            SchemaValidator(schema)

    def test_validate_enhanced_schema_invalid_spec(self) -> None:
        """Test that invalid schema spec raises ValueError."""
        schema = {"amount": [1, 2, 3]}  # Invalid spec type (list)

        with pytest.raises(ValueError, match="must be type or dict"):
            SchemaValidator(schema)


class TestSchemaValidatorNullableRequired:
    """Tests for nullable and required field support."""

    def test_validate_nullable_true_allows_none(self) -> None:
        """Test that nullable=True allows None/NaN values."""
        schema = {"id": int, "name": {"type": str, "nullable": True}}
        df = pd.DataFrame({"id": [1, 2, 3], "name": ["Alice", None, "Charlie"]})

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # All rows should be valid (None is allowed)
        assert len(valid) == 3
        assert len(invalid) == 0

    def test_validate_nullable_false_rejects_none(self) -> None:
        """Test that nullable=False rejects None/NaN values."""
        schema = {"id": int, "name": {"type": str, "nullable": False}}
        df = pd.DataFrame({"id": [1, 2, 3], "name": ["Alice", None, "Charlie"]})

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # Row with None should be invalid
        assert len(valid) == 2
        assert len(invalid) == 1
        # The invalid row should be index 1 (second row)
        assert pd.isna(invalid.iloc[0]["name"])

    def test_validate_required_true_rejects_missing_column(self) -> None:
        """Test that required=True rejects data missing the column."""
        schema = {"id": int, "email": {"type": str, "required": True}}
        df = pd.DataFrame({"id": [1, 2, 3]})  # Missing 'email' column

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # All rows should be invalid due to missing required column
        assert len(valid) == 0
        assert len(invalid) == 3

    def test_validate_required_false_allows_missing_column(self) -> None:
        """Test that required=False allows missing columns."""
        schema = {
            "id": int,
            "email": {"type": str, "required": False},
        }
        df = pd.DataFrame({"id": [1, 2, 3]})  # Missing 'email' column

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # All rows should be valid (email is not required)
        assert len(valid) == 3
        assert len(invalid) == 0

    def test_validate_non_nullable_and_required(self) -> None:
        """Test combination of nullable=False and required=True."""
        schema = {
            "id": int,
            "name": {"type": str, "nullable": False, "required": True},
        }
        df = pd.DataFrame({"id": [1, 2, 3], "name": ["Alice", None, "Charlie"]})

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # Row with None should be invalid
        assert len(valid) == 2
        assert len(invalid) == 1

    def test_validate_nullable_false_with_nan(self) -> None:
        """Test that nullable=False rejects NaN values from pandas."""
        schema = {"amount": {"type": float, "nullable": False}}
        df = pd.DataFrame({"amount": [10.5, float("nan"), 20.3]})

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # Row with NaN should be invalid
        assert len(valid) == 2
        assert len(invalid) == 1

    def test_validate_simple_schema_defaults_to_nullable_required(self) -> None:
        """Test that simple schema format defaults to nullable=True, required=True."""
        schema = {"id": int, "name": str}
        df = pd.DataFrame({"id": [1, None, 3], "name": ["Alice", "Bob", None]})

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # All rows should be valid (default nullable=True)
        assert len(valid) == 3
        assert len(invalid) == 0

    def test_validate_simple_schema_missing_required_column(self) -> None:
        """Test that simple schema rejects missing columns (default required=True)."""
        schema = {"id": int, "name": str, "email": str}
        df = pd.DataFrame({"id": [1, 2], "name": ["Alice", "Bob"]})  # Missing email

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # All rows invalid due to missing required column
        assert len(valid) == 0
        assert len(invalid) == 2

    def test_validate_mixed_nullable_constraints(self) -> None:
        """Test mixed nullable constraints across multiple columns."""
        schema = {
            "id": int,  # Simple format: nullable=True (default)
            "name": {"type": str, "nullable": False},  # Not nullable
            "email": {"type": str, "nullable": True},  # Nullable
        }
        df = pd.DataFrame(
            {
                "id": [1, 2, 3, 4],
                "name": ["Alice", None, "Charlie", "David"],  # Row 1 has None
                "email": [
                    "a@example.com",
                    "b@example.com",
                    None,
                    "d@example.com",
                ],  # Row 2 has None (OK)
            }
        )

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # Only row with None in 'name' should be invalid
        assert len(valid) == 3
        assert len(invalid) == 1
        assert pd.isna(invalid.iloc[0]["name"])

    def test_validate_all_columns_non_nullable(self) -> None:
        """Test schema where all columns are non-nullable."""
        schema = {
            "id": {"type": int, "nullable": False},
            "name": {"type": str, "nullable": False},
            "amount": {"type": float, "nullable": False},
        }
        df = pd.DataFrame(
            {
                "id": [1, None, 3],
                "name": ["Alice", "Bob", None],
                "amount": [10.5, 20.3, 30.1],
            }
        )

        validator = SchemaValidator(schema)
        valid, invalid = validator.validate(df)

        # Rows 1 and 2 have None values in non-nullable columns
        assert len(valid) == 1  # Only first row is fully valid
        assert len(invalid) == 2
