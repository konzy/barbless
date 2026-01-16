"""Tests for the guard decorator."""

from pathlib import Path

import boto3
import pandas as pd
import pytest
from moto import mock_aws

from barbless import guard


def test_guard_decorator_basic() -> None:
    """Test that guard decorator can be applied to a function."""

    @guard()
    def sample_task() -> str:
        return "data"

    result = sample_task()
    assert result == "data"


def test_guard_with_schema_auto() -> None:
    """Test guard with auto schema inference."""

    @guard(schema="auto", quarantine_to="s3://test-bucket/quarantine/")
    def sample_task() -> dict[str, str]:
        return {"id": "1", "name": "test"}

    result = sample_task()
    assert result == {"id": "1", "name": "test"}


def test_guard_with_explicit_schema_no_quarantine() -> None:
    """Test guard with explicit schema but no quarantine destination."""

    @guard(schema={"id": int, "name": str})
    def sample_task() -> pd.DataFrame:
        return pd.DataFrame({"id": [1, 2, 3], "name": ["A", "B", "C"]})

    result = sample_task()
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 3


def test_guard_skips_non_dataframe_non_dict() -> None:
    """Test that guard skips validation for non-DataFrame/dict results."""

    @guard(schema="auto", quarantine_to="s3://test-bucket/quarantine/")
    def sample_task() -> list[int]:
        return [1, 2, 3]

    result = sample_task()
    assert result == [1, 2, 3]  # Should pass through unchanged


@mock_aws
def test_guard_with_valid_data_and_s3_quarantine(tmp_path: Path) -> None:
    """Test guard with all valid data and S3 quarantine."""
    # Create mock S3 bucket
    s3_client = boto3.client("s3", region_name="us-east-1")
    bucket_name = "test-quarantine"
    s3_client.create_bucket(Bucket=bucket_name)

    # Create schema file
    schema_file = tmp_path / "schema.yaml"

    @guard(
        schema="auto",
        schema_path=str(schema_file),
        quarantine_to=f"s3://{bucket_name}/quarantine/{{run_id}}/",
    )
    def sample_task() -> pd.DataFrame:
        return pd.DataFrame(
            {"id": [1, 2, 3], "name": ["A", "B", "C"], "amount": [10.0, 20.0, 30.0]}
        )

    # First run - should infer schema
    result = sample_task()
    assert len(result) == 3
    assert schema_file.exists()

    # Second run - should validate against schema
    result = sample_task()
    assert len(result) == 3

    # No quarantine should have happened (all data valid)
    response = s3_client.list_objects_v2(Bucket=bucket_name)
    assert response.get("KeyCount", 0) == 0


@mock_aws
def test_guard_with_invalid_data_quarantines_to_s3(tmp_path: Path) -> None:
    """Test that invalid data gets quarantined to S3."""
    # Create mock S3 bucket
    s3_client = boto3.client("s3", region_name="us-east-1")
    bucket_name = "test-quarantine"
    s3_client.create_bucket(Bucket=bucket_name)

    # Create schema file with known schema
    schema_file = tmp_path / "schema.yaml"

    @guard(
        schema={"id": int, "name": str, "amount": float},
        schema_path=str(schema_file),
        quarantine_to=f"s3://{bucket_name}/bad-data/{{run_id}}/",
    )
    def sample_task() -> pd.DataFrame:
        # Mix of valid and invalid rows
        return pd.DataFrame(
            {"id": [1, "invalid", 3], "name": ["A", "B", "C"], "amount": [10.0, 20.0, 30.0]}
        )

    result = sample_task()

    # Should return only valid rows (1 and 3, skipping "invalid" at index 1)
    assert len(result) == 2
    assert result["id"].tolist() == [1, 3]

    # Invalid row should be quarantined
    response = s3_client.list_objects_v2(Bucket=bucket_name, Prefix="bad-data/")
    assert response["KeyCount"] == 1


@mock_aws
def test_guard_with_schema_drift_extra_columns(tmp_path: Path) -> None:
    """Test guard behavior when data has extra columns (schema drift)."""
    # Create mock S3 bucket
    s3_client = boto3.client("s3", region_name="us-east-1")
    bucket_name = "test-quarantine"
    s3_client.create_bucket(Bucket=bucket_name)

    schema_file = tmp_path / "schema.yaml"

    @guard(
        schema={"id": int, "name": str},  # Schema only has id and name
        schema_path=str(schema_file),
        on_drift="quarantine",
        quarantine_to=f"s3://{bucket_name}/drift/{{run_id}}/",
    )
    def sample_task() -> pd.DataFrame:
        # Data has extra 'amount' column
        return pd.DataFrame({"id": [1, 2], "name": ["A", "B"], "amount": [10.0, 20.0]})

    result = sample_task()

    # All rows should be quarantined due to schema drift
    assert len(result) == 0

    # Data should be in quarantine
    response = s3_client.list_objects_v2(Bucket=bucket_name, Prefix="drift/")
    assert response["KeyCount"] == 1


@mock_aws
def test_guard_with_schema_drift_fail_mode(tmp_path: Path) -> None:
    """Test guard raises error with on_drift='fail'."""
    s3_client = boto3.client("s3", region_name="us-east-1")
    bucket_name = "test-quarantine"
    s3_client.create_bucket(Bucket=bucket_name)

    schema_file = tmp_path / "schema.yaml"

    @guard(
        schema={"id": int, "name": str},
        schema_path=str(schema_file),
        on_drift="fail",
        quarantine_to=f"s3://{bucket_name}/drift/{{run_id}}/",
    )
    def sample_task() -> pd.DataFrame:
        # Data has extra column - drift!
        return pd.DataFrame({"id": [1], "name": ["A"], "extra": ["X"]})

    with pytest.raises(ValueError, match="Schema drift detected"):
        sample_task()


@mock_aws
def test_guard_with_dict_input_and_quarantine(tmp_path: Path) -> None:
    """Test guard with dict input that gets quarantined."""
    s3_client = boto3.client("s3", region_name="us-east-1")
    bucket_name = "test-quarantine"
    s3_client.create_bucket(Bucket=bucket_name)

    @guard(
        schema={"id": int, "name": str},
        quarantine_to=f"s3://{bucket_name}/bad-dict/{{run_id}}/",
    )
    def sample_task() -> dict[str, str | int]:
        # Invalid: id should be int but is string
        return {"id": "invalid", "name": "Test"}

    result = sample_task()

    # Should return empty dict (invalid row quarantined)
    assert result == {}

    # Data should be quarantined
    response = s3_client.list_objects_v2(Bucket=bucket_name, Prefix="bad-dict/")
    assert response["KeyCount"] == 1


@mock_aws
def test_guard_auto_schema_without_schema_path(tmp_path: Path) -> None:
    """Test that auto schema without schema_path just passes through."""
    s3_client = boto3.client("s3", region_name="us-east-1")
    bucket_name = "test-quarantine"
    s3_client.create_bucket(Bucket=bucket_name)

    @guard(
        schema="auto",  # Auto without schema_path
        quarantine_to=f"s3://{bucket_name}/quarantine/{{run_id}}/",
    )
    def sample_task() -> pd.DataFrame:
        return pd.DataFrame({"id": [1, 2, 3]})

    result = sample_task()
    # Should pass through without validation
    assert len(result) == 3


@mock_aws
def test_guard_with_s3_schema_storage(tmp_path: Path) -> None:
    """Test guard with S3 schema storage."""
    s3_client = boto3.client("s3", region_name="us-east-1")
    schema_bucket = "test-schemas"
    quarantine_bucket = "test-quarantine"
    s3_client.create_bucket(Bucket=schema_bucket)
    s3_client.create_bucket(Bucket=quarantine_bucket)

    @guard(
        schema="auto",
        schema_path=f"s3://{schema_bucket}/schemas/orders/v2024-01-01.yaml",
        quarantine_to=f"s3://{quarantine_bucket}/bad-data/{{run_id}}/",
    )
    def sample_task() -> pd.DataFrame:
        return pd.DataFrame({"id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]})

    # First run - infer and save schema to S3
    result = sample_task()
    assert len(result) == 3

    # Verify schema was saved to S3
    response = s3_client.list_objects_v2(Bucket=schema_bucket, Prefix="schemas/")
    assert response["KeyCount"] == 1
    assert response["Contents"][0]["Key"] == "schemas/orders/v2024-01-01.yaml"

    # Second run - should load schema from S3 and validate
    result = sample_task()
    assert len(result) == 3


@mock_aws
def test_guard_with_schema_drift_warn_mode(tmp_path: Path) -> None:
    """Test guard logs warning with on_drift='warn' but continues."""
    s3_client = boto3.client("s3", region_name="us-east-1")
    bucket_name = "test-quarantine"
    s3_client.create_bucket(Bucket=bucket_name)

    schema_file = tmp_path / "schema.yaml"

    @guard(
        schema={"id": int, "name": str},
        schema_path=str(schema_file),
        on_drift="warn",  # Just warn, don't fail
        quarantine_to=f"s3://{bucket_name}/drift/{{run_id}}/",
    )
    def sample_task() -> pd.DataFrame:
        # Data has extra column - drift!
        return pd.DataFrame({"id": [1], "name": ["A"], "extra": ["X"]})

    # Should not raise error, just log warning
    result = sample_task()

    # All rows quarantined due to drift, but function continues
    assert len(result) == 0


def test_guard_with_airflow_run_id() -> None:
    """Test that guard extracts run_id from Airflow context."""

    class MockTaskInstance:
        """Mock Airflow TaskInstance."""

        run_id = "scheduled__2024-01-01T00:00:00+00:00"

    @guard(schema={"id": int})
    def sample_task(**kwargs: object) -> pd.DataFrame:
        return pd.DataFrame({"id": [1, 2, 3]})

    # Pass mock Airflow context
    ti = MockTaskInstance()
    result = sample_task(ti=ti)
    assert len(result) == 3


@mock_aws
def test_guard_with_valid_dict_returns_dict(tmp_path: Path) -> None:
    """Test that guard returns dict when input is valid dict."""
    s3_client = boto3.client("s3", region_name="us-east-1")
    bucket_name = "test-quarantine"
    s3_client.create_bucket(Bucket=bucket_name)

    @guard(
        schema={"id": int, "name": str},
        quarantine_to=f"s3://{bucket_name}/bad-dict/{{run_id}}/",
    )
    def sample_task() -> dict[str, str | int]:
        # Valid dict
        return {"id": 123, "name": "Test"}

    result = sample_task()

    # Should return the valid dict
    assert result == {"id": 123, "name": "Test"}

    # Nothing quarantined
    response = s3_client.list_objects_v2(Bucket=bucket_name)
    assert response.get("KeyCount", 0) == 0


@mock_aws
def test_guard_with_database_profile_snowflake(tmp_path: Path) -> None:
    """Test guard with Snowflake database profile and explicit schema."""
    s3_client = boto3.client("s3", region_name="us-east-1")
    bucket_name = "test-quarantine"
    s3_client.create_bucket(Bucket=bucket_name)

    from decimal import Decimal

    @guard(
        schema={"id": int, "amount": float, "name": str},  # Explicit schema
        database_profile="snowflake",  # Apply Snowflake constraints
        quarantine_to=f"s3://{bucket_name}/quarantine/{{run_id}}/",
    )
    def sample_task() -> pd.DataFrame:
        # Data with numeric values that would exceed Snowflake precision
        return pd.DataFrame(
            {
                "id": [1, 2],
                "amount": [
                    Decimal("123.45"),
                    Decimal("1234567890123456789012345678901234567890"),
                ],  # 40 digits - exceeds DECIMAL(38)
                "name": ["A", "B"],
            }
        )

    # Run with explicit schema and database profile
    result = sample_task()
    assert len(result) == 1  # Only first row valid, second exceeds precision

    # Invalid row should be quarantined
    response = s3_client.list_objects_v2(Bucket=bucket_name, Prefix="quarantine/")
    assert response["KeyCount"] == 1


@mock_aws
def test_guard_with_database_profile_detects_eof_character(tmp_path: Path) -> None:
    """Test that database profile detects EOF character in strings."""
    from barbless.constraints import EOF_CHAR

    s3_client = boto3.client("s3", region_name="us-east-1")
    bucket_name = "test-quarantine"
    s3_client.create_bucket(Bucket=bucket_name)

    @guard(
        schema={"id": int, "name": str},
        database_profile="snowflake",  # Snowflake forbids EOF chars
        quarantine_to=f"s3://{bucket_name}/quarantine/{{run_id}}/",
    )
    def sample_task() -> pd.DataFrame:
        # Include EOF character in one row
        return pd.DataFrame(
            {
                "id": [1, 2, 3],
                "name": ["Valid", f"Bad{EOF_CHAR}Data", "Good"],
            }
        )

    result = sample_task()

    # Should quarantine the row with EOF character
    assert len(result) == 2
    assert "Bad" not in result["name"].values

    # Invalid row should be quarantined
    response = s3_client.list_objects_v2(Bucket=bucket_name, Prefix="quarantine/")
    assert response["KeyCount"] == 1


@mock_aws
def test_guard_with_database_profile_detects_null_byte(tmp_path: Path) -> None:
    """Test that database profile detects NULL byte in strings."""
    from barbless.constraints import NULL_BYTE

    s3_client = boto3.client("s3", region_name="us-east-1")
    bucket_name = "test-quarantine"
    s3_client.create_bucket(Bucket=bucket_name)

    @guard(
        schema={"id": int, "data": str},
        database_profile="bigquery",  # BigQuery forbids NULL bytes
        quarantine_to=f"s3://{bucket_name}/quarantine/{{run_id}}/",
    )
    def sample_task() -> pd.DataFrame:
        # Include NULL byte in one row
        return pd.DataFrame(
            {
                "id": [1, 2, 3],
                "data": ["Clean", f"Has{NULL_BYTE}Null", "Good"],
            }
        )

    result = sample_task()

    # Should quarantine the row with NULL byte
    assert len(result) == 2
    assert "Has" not in result["data"].values

    # Invalid row should be quarantined
    response = s3_client.list_objects_v2(Bucket=bucket_name, Prefix="quarantine/")
    assert response["KeyCount"] == 1


@mock_aws
def test_guard_with_explicit_schema_and_database_profile(tmp_path: Path) -> None:
    """Test guard with explicit schema and database profile."""
    s3_client = boto3.client("s3", region_name="us-east-1")
    bucket_name = "test-quarantine"
    s3_client.create_bucket(Bucket=bucket_name)

    @guard(
        schema={"amount": float, "description": str},  # Explicit schema
        database_profile="redshift",  # Apply Redshift constraints
        quarantine_to=f"s3://{bucket_name}/quarantine/{{run_id}}/",
    )
    def sample_task() -> pd.DataFrame:
        # Create data that would exceed Redshift VARCHAR limit
        long_string = "x" * 70000  # Exceeds Redshift VARCHAR(65535)
        return pd.DataFrame(
            {
                "amount": [10.5, 20.5],
                "description": ["Short", long_string],
            }
        )

    result = sample_task()

    # Should quarantine the row with string exceeding max length
    assert len(result) == 1
    assert result["description"].tolist() == ["Short"]

    # Invalid row should be quarantined
    response = s3_client.list_objects_v2(Bucket=bucket_name, Prefix="quarantine/")
    assert response["KeyCount"] == 1


@mock_aws
def test_guard_with_enhanced_schema_and_database_profile(tmp_path: Path) -> None:
    """Test that user-provided constraints override database profile constraints."""
    s3_client = boto3.client("s3", region_name="us-east-1")
    bucket_name = "test-quarantine"
    s3_client.create_bucket(Bucket=bucket_name)

    @guard(
        schema={
            "amount": {"type": float, "precision": 10, "scale": 2},  # User constraint
            "name": str,
        },
        database_profile="snowflake",  # Would normally be precision=38
        quarantine_to=f"s3://{bucket_name}/quarantine/{{run_id}}/",
    )
    def sample_task() -> pd.DataFrame:
        from decimal import Decimal

        # Amount with 15 total digits - exceeds user's precision=10 but not Snowflake's 38
        return pd.DataFrame(
            {
                "amount": [Decimal("12345.67"), Decimal("123456789012.34")],
                "name": ["A", "B"],
            }
        )

    result = sample_task()

    # Should quarantine based on user's precision=10, not Snowflake's 38
    assert len(result) == 1

    # Invalid row should be quarantined
    response = s3_client.list_objects_v2(Bucket=bucket_name, Prefix="quarantine/")
    assert response["KeyCount"] == 1


@mock_aws
def test_guard_with_invalid_database_profile() -> None:
    """Test that invalid database profile raises error."""
    with pytest.raises(ValueError, match="Unknown database profile"):

        @guard(
            schema={"id": int},
            database_profile="invalid_db",
            quarantine_to="s3://bucket/quarantine/",
        )
        def sample_task() -> pd.DataFrame:
            return pd.DataFrame({"id": [1, 2, 3]})

        sample_task()


@mock_aws
def test_guard_with_auto_schema_loads_and_applies_profile(tmp_path: Path) -> None:
    """Test that auto schema loads saved schema and applies database profile."""
    s3_client = boto3.client("s3", region_name="us-east-1")
    bucket_name = "test-quarantine"
    s3_client.create_bucket(Bucket=bucket_name)

    schema_file = tmp_path / "schema.yaml"

    @guard(
        schema="auto",
        schema_path=str(schema_file),
        database_profile="snowflake",
        quarantine_to=f"s3://{bucket_name}/quarantine/{{run_id}}/",
    )
    def sample_task(include_bad: bool = False) -> pd.DataFrame:
        from barbless.constraints import EOF_CHAR

        if include_bad:
            return pd.DataFrame({"id": [1, 2], "name": ["Good", f"Bad{EOF_CHAR}"]})
        else:
            return pd.DataFrame({"id": [1, 2], "name": ["A", "B"]})

    # First run - infer schema (all valid)
    result = sample_task(include_bad=False)
    assert len(result) == 2
    assert schema_file.exists()

    # Second run - load schema and apply Snowflake constraints
    result = sample_task(include_bad=True)
    assert len(result) == 1  # Bad row quarantined

    # Invalid row should be quarantined
    response = s3_client.list_objects_v2(Bucket=bucket_name, Prefix="quarantine/")
    assert response["KeyCount"] == 1
