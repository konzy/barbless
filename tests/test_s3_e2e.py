"""
End-to-end tests for S3 quarantine functionality.

These tests validate real S3 operations using moto to ensure production-ready behavior.
Covers write/read cycles, error handling, metadata validation, and large file handling.
"""

from datetime import UTC, datetime
from io import BytesIO

import boto3
import pandas as pd
import pytest
from botocore.exceptions import ClientError
from moto import mock_aws

from barbless.quarantine import S3QuarantineSink, parse_quarantine_destination


@pytest.fixture
def s3_client():
    """Create a mock S3 client with moto."""
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        yield client


@pytest.fixture
def s3_bucket(s3_client):
    """Create a mock S3 bucket for testing."""
    bucket_name = "test-barbless-quarantine"
    s3_client.create_bucket(Bucket=bucket_name)
    return bucket_name


class TestS3QuarantineE2E:
    """End-to-end tests for S3 quarantine operations."""

    def test_write_and_read_back_quarantine_data(self, s3_client, s3_bucket) -> None:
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

        # Act: Write to S3
        sink = S3QuarantineSink(bucket=s3_bucket, prefix="quarantine/{run_id}/")
        sink.write(quarantine_data, run_id)

        # Assert: Read back and validate
        expected_key = "quarantine/test_run_e2e_001/quarantine.parquet"
        obj = s3_client.get_object(Bucket=s3_bucket, Key=expected_key)
        result_df = pd.read_parquet(BytesIO(obj["Body"].read()))

        # Validate original data preserved (all columns converted to strings in quarantine)
        assert len(result_df) == 5
        assert result_df["id"].tolist() == ["1", "2", "3", "4", "5"]
        assert result_df["name"].tolist() == ["Alice", "Bob", "Charlie", "Diana", "Eve"]
        assert result_df["value"].tolist() == ["100.5", "200.75", "300.25", "400.99", "500.1"]
        assert result_df["is_valid"].tolist() == ["False", "False", "False", "False", "False"]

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

    def test_run_id_path_formatting(self, s3_client, s3_bucket) -> None:
        """Test that {run_id} placeholder is correctly replaced in S3 paths."""
        # Test multiple run IDs to ensure isolation
        run_ids = ["dag_run_2024_01_15", "dag_run_2024_01_16", "dag_run_2024_01_17"]
        data = pd.DataFrame({"col1": [1], "col2": ["test"]})

        sink = S3QuarantineSink(bucket=s3_bucket, prefix="data/{run_id}/errors/")

        for run_id in run_ids:
            sink.write(data, run_id)

        # Verify each run_id has its own path
        response = s3_client.list_objects_v2(Bucket=s3_bucket, Prefix="data/")
        keys = [obj["Key"] for obj in response.get("Contents", [])]

        assert len(keys) == 3
        assert "data/dag_run_2024_01_15/errors/quarantine.parquet" in keys
        assert "data/dag_run_2024_01_16/errors/quarantine.parquet" in keys
        assert "data/dag_run_2024_01_17/errors/quarantine.parquet" in keys

    def test_metadata_columns_structure(self, s3_client, s3_bucket) -> None:
        """Test that metadata columns have correct types and values."""
        data = pd.DataFrame({"original_col": [1, 2, 3]})
        run_id = "metadata_test_run"

        sink = S3QuarantineSink(bucket=s3_bucket, prefix="test/")
        sink.write(data, run_id)

        # Read back
        obj = s3_client.get_object(Bucket=s3_bucket, Key="test/quarantine.parquet")
        result_df = pd.read_parquet(BytesIO(obj["Body"].read()))

        # Check metadata columns exist and are in the right order (at the end)
        assert list(result_df.columns) == [
            "original_col",
            "_barbless_run_id",
            "_barbless_quarantine_timestamp",
        ]

        # Check types (all columns converted to strings in quarantine)
        assert result_df["_barbless_run_id"].dtype == object  # string
        assert result_df["_barbless_quarantine_timestamp"].dtype == object  # string (ISO format)

        # Check all values present (no nulls)
        assert result_df["_barbless_run_id"].notna().all()
        assert result_df["_barbless_quarantine_timestamp"].notna().all()

    def test_parquet_file_structure_and_readability(self, s3_client, s3_bucket) -> None:
        """Test that Parquet files are well-formed and readable by multiple tools."""
        data = pd.DataFrame(
            {
                "int_col": [1, 2, 3],
                "float_col": [1.1, 2.2, 3.3],
                "str_col": ["a", "b", "c"],
                "bool_col": [True, False, True],
            }
        )
        run_id = "parquet_test"

        sink = S3QuarantineSink(bucket=s3_bucket, prefix="parquet/")
        sink.write(data, run_id)

        # Read with pandas
        obj = s3_client.get_object(Bucket=s3_bucket, Key="parquet/quarantine.parquet")
        df_pandas = pd.read_parquet(BytesIO(obj["Body"].read()))
        assert len(df_pandas) == 3

        # Read with pyarrow directly
        import pyarrow.parquet as pq

        obj = s3_client.get_object(Bucket=s3_bucket, Key="parquet/quarantine.parquet")
        parquet_file = pq.read_table(BytesIO(obj["Body"].read()))
        df_from_arrow = parquet_file.to_pandas()
        assert len(df_from_arrow) == 3

        # Verify all data types are strings (quarantine converts everything to strings)
        assert df_pandas["int_col"].dtype == object
        assert df_pandas["float_col"].dtype == object
        assert df_pandas["str_col"].dtype == object
        assert df_pandas["bool_col"].dtype == object

    def test_multiple_writes_same_run_id_overwrites(self, s3_client, s3_bucket) -> None:
        """Test that writing to same run_id path overwrites (last write wins)."""
        run_id = "overwrite_test"
        sink = S3QuarantineSink(bucket=s3_bucket, prefix="data/{run_id}/")

        # First write
        data1 = pd.DataFrame({"col": [1, 2, 3]})
        sink.write(data1, run_id)

        # Second write with different data
        data2 = pd.DataFrame({"col": [10, 20]})
        sink.write(data2, run_id)

        # Read back - should only have second write
        obj = s3_client.get_object(Bucket=s3_bucket, Key="data/overwrite_test/quarantine.parquet")
        result_df = pd.read_parquet(BytesIO(obj["Body"].read()))
        assert len(result_df) == 2
        assert result_df["col"].tolist() == ["10", "20"]  # Strings in quarantine

    def test_empty_dataframe_no_s3_write(self, s3_client, s3_bucket) -> None:
        """Test that empty DataFrames don't create S3 objects."""
        sink = S3QuarantineSink(bucket=s3_bucket, prefix="empty/")
        empty_df = pd.DataFrame({"col1": [], "col2": []})
        sink.write(empty_df, "empty_run")

        # Verify no objects created
        response = s3_client.list_objects_v2(Bucket=s3_bucket, Prefix="empty/")
        assert response.get("KeyCount", 0) == 0

    def test_large_dataframe_handling(self, s3_client, s3_bucket) -> None:
        """Test handling of large DataFrames (simulates 100K rows)."""
        # Create a reasonably large DataFrame
        large_data = pd.DataFrame(
            {
                "id": range(100_000),
                "value": [f"value_{i}" for i in range(100_000)],
                "error": ["Schema mismatch"] * 100_000,
            }
        )

        sink = S3QuarantineSink(bucket=s3_bucket, prefix="large/")
        run_id = "large_data_run"

        # Should complete without error
        sink.write(large_data, run_id)

        # Verify write succeeded
        obj = s3_client.get_object(Bucket=s3_bucket, Key="large/quarantine.parquet")
        result_df = pd.read_parquet(BytesIO(obj["Body"].read()))
        assert len(result_df) == 100_000
        assert result_df["id"].iloc[0] == "0"  # String in quarantine
        assert result_df["id"].iloc[-1] == "99999"  # String in quarantine

    def test_special_characters_in_data(self, s3_client, s3_bucket) -> None:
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

        sink = S3QuarantineSink(bucket=s3_bucket, prefix="special/")
        sink.write(special_data, "special_chars_run")

        # Read back and verify all characters preserved
        obj = s3_client.get_object(Bucket=s3_bucket, Key="special/quarantine.parquet")
        result_df = pd.read_parquet(BytesIO(obj["Body"].read()))

        assert result_df["text"].iloc[0] == "Hello 👋 World"
        assert result_df["text"].iloc[1] == "Émoji café ☕"
        assert result_df["text"].iloc[2] == "中文字符"
        assert result_df["symbols"].iloc[0] == "©®™"

    def test_parse_destination_creates_working_sink(self, s3_client, s3_bucket) -> None:
        """Test that parse_quarantine_destination returns a functional S3 sink."""
        destination = f"s3://{s3_bucket}/parsed/{{run_id}}/"
        sink = parse_quarantine_destination(destination)

        assert isinstance(sink, S3QuarantineSink)
        assert sink.bucket == s3_bucket
        assert sink.prefix == "parsed/{run_id}/"

        # Verify it actually works
        data = pd.DataFrame({"test": [1, 2, 3]})
        sink.write(data, "parsed_run_123")

        # Check object exists
        response = s3_client.list_objects_v2(Bucket=s3_bucket, Prefix="parsed/")
        assert response["KeyCount"] == 1
        assert response["Contents"][0]["Key"] == "parsed/parsed_run_123/quarantine.parquet"


class TestS3ErrorHandling:
    """Test error handling for S3 operations."""

    @mock_aws
    def test_write_to_nonexistent_bucket_raises_error(self) -> None:
        """Test that writing to non-existent bucket raises appropriate error."""
        sink = S3QuarantineSink(bucket="nonexistent-bucket", prefix="data/")
        data = pd.DataFrame({"col": [1, 2, 3]})

        with pytest.raises(ClientError) as exc_info:
            sink.write(data, "test_run")

        assert exc_info.value.response["Error"]["Code"] == "NoSuchBucket"

    @mock_aws
    def test_bucket_access_denied_simulation(self) -> None:
        """Test behavior when S3 access is denied (simulated)."""
        # Note: moto doesn't fully simulate IAM permissions, but we can test
        # the error handling path by using a malformed bucket name
        sink = S3QuarantineSink(bucket="", prefix="data/")
        data = pd.DataFrame({"col": [1, 2, 3]})

        # Should raise some form of boto3 error
        with pytest.raises((ClientError, Exception)):
            sink.write(data, "test_run")

    @mock_aws
    def test_invalid_s3_key_characters_handled(self, s3_client, s3_bucket) -> None:
        """Test that invalid characters in S3 keys are handled properly."""
        # S3 keys should handle most characters, but let's test edge cases
        sink = S3QuarantineSink(bucket=s3_bucket, prefix="path/with spaces/{run_id}/")
        data = pd.DataFrame({"col": [1]})

        # Should succeed - S3 allows spaces in keys
        sink.write(data, "run_with_special_chars")

        # Verify key was created (URL encoded if necessary)
        response = s3_client.list_objects_v2(Bucket=s3_bucket, Prefix="path/")
        assert response["KeyCount"] == 1

    @mock_aws
    def test_dict_conversion_with_complex_types(self, s3_client, s3_bucket) -> None:
        """Test that dict with complex nested types raises appropriate error or converts."""
        sink = S3QuarantineSink(bucket=s3_bucket, prefix="complex/")

        # Dict with nested structures (should handle simple conversion)
        simple_dict = {"id": 1, "name": "test", "value": 123.45}
        sink.write(simple_dict, "dict_test")

        # Verify conversion worked
        response = s3_client.list_objects_v2(Bucket=s3_bucket, Prefix="complex/")
        assert response["KeyCount"] == 1


class TestS3PathFormatting:
    """Test various S3 path formatting scenarios."""

    @mock_aws
    def test_prefix_without_trailing_slash(self, s3_client, s3_bucket) -> None:
        """Test prefix without trailing slash gets .parquet appended correctly."""
        sink = S3QuarantineSink(bucket=s3_bucket, prefix="no_slash")
        data = pd.DataFrame({"col": [1]})
        sink.write(data, "test")

        response = s3_client.list_objects_v2(Bucket=s3_bucket)
        assert response["Contents"][0]["Key"] == "no_slash.parquet"

    @mock_aws
    def test_prefix_with_trailing_slash(self, s3_client, s3_bucket) -> None:
        """Test prefix with trailing slash creates subdirectory structure."""
        sink = S3QuarantineSink(bucket=s3_bucket, prefix="with_slash/")
        data = pd.DataFrame({"col": [1]})
        sink.write(data, "test")

        response = s3_client.list_objects_v2(Bucket=s3_bucket)
        assert response["Contents"][0]["Key"] == "with_slash/quarantine.parquet"

    @mock_aws
    def test_prefix_already_has_parquet_extension(self, s3_client, s3_bucket) -> None:
        """Test that if prefix already ends with .parquet, no duplicate extension."""
        sink = S3QuarantineSink(bucket=s3_bucket, prefix="data/file.parquet")
        data = pd.DataFrame({"col": [1]})
        sink.write(data, "test")

        response = s3_client.list_objects_v2(Bucket=s3_bucket)
        key = response["Contents"][0]["Key"]
        assert key == "data/file.parquet"
        assert key.count(".parquet") == 1

    @mock_aws
    def test_nested_path_with_run_id(self, s3_client, s3_bucket) -> None:
        """Test deeply nested paths with run_id placeholder."""
        sink = S3QuarantineSink(bucket=s3_bucket, prefix="prod/quarantine/{run_id}/errors/schema/")
        data = pd.DataFrame({"col": [1]})
        sink.write(data, "run_2024_01_15_12_00")

        response = s3_client.list_objects_v2(Bucket=s3_bucket)
        expected_key = "prod/quarantine/run_2024_01_15_12_00/errors/schema/quarantine.parquet"
        assert response["Contents"][0]["Key"] == expected_key


class TestS3MultipleRunIsolation:
    """Test that multiple DAG runs are properly isolated in S3."""

    @mock_aws
    def test_concurrent_writes_different_run_ids(self, s3_client, s3_bucket) -> None:
        """Test that concurrent writes with different run_ids don't interfere."""
        sink = S3QuarantineSink(bucket=s3_bucket, prefix="concurrent/{run_id}/")

        # Simulate multiple DAG runs writing quarantine data
        run_data = [
            ("run_001", pd.DataFrame({"task": ["extract"], "error": ["timeout"]})),
            ("run_002", pd.DataFrame({"task": ["transform"], "error": ["null_value"]})),
            ("run_003", pd.DataFrame({"task": ["load"], "error": ["constraint"]})),
        ]

        for run_id, data in run_data:
            sink.write(data, run_id)

        # Verify all three runs have separate files
        response = s3_client.list_objects_v2(Bucket=s3_bucket, Prefix="concurrent/")
        assert response["KeyCount"] == 3

        keys = sorted([obj["Key"] for obj in response["Contents"]])
        assert keys == [
            "concurrent/run_001/quarantine.parquet",
            "concurrent/run_002/quarantine.parquet",
            "concurrent/run_003/quarantine.parquet",
        ]

        # Verify each file has correct data
        for run_id, _original_data in run_data:
            key = f"concurrent/{run_id}/quarantine.parquet"
            obj = s3_client.get_object(Bucket=s3_bucket, Key=key)
            result_df = pd.read_parquet(BytesIO(obj["Body"].read()))
            assert result_df["_barbless_run_id"].iloc[0] == run_id  # run_id preserved as string

    @mock_aws
    def test_read_specific_run_quarantine_data(self, s3_client, s3_bucket) -> None:
        """Test retrieving quarantine data for a specific run_id."""
        sink = S3QuarantineSink(bucket=s3_bucket, prefix="runs/{run_id}/")

        # Write data for multiple runs
        for i in range(5):
            run_id = f"dag_run_{i:03d}"
            data = pd.DataFrame({"run_num": [i], "status": ["quarantined"]})
            sink.write(data, run_id)

        # Read back specific run
        target_run = "dag_run_003"
        key = f"runs/{target_run}/quarantine.parquet"
        obj = s3_client.get_object(Bucket=s3_bucket, Key=key)
        result_df = pd.read_parquet(BytesIO(obj["Body"].read()))

        assert len(result_df) == 1
        assert result_df["run_num"].iloc[0] == "3"  # String in quarantine
        assert result_df["_barbless_run_id"].iloc[0] == target_run
