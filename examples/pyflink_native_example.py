"""
Example: Native PyFlink Integration (No Airflow Required)

Demonstrates using Barbless with PyFlink in standalone jobs, Jupyter notebooks,
or other frameworks outside of Airflow.
"""

import pandas as pd
from pyflink.table import EnvironmentSettings, TableEnvironment

# Import Barbless PyFlink native classes
from barbless import FlinkUDFValidator, PyFlinkGuard, validate_table
from barbless.flink import FlinkFilesystemSink, FlinkJDBCSink


def example_1_pandas_based_validation():
    """
    Example 1: Pandas-based validation (default, easier).

    Best for:
    - Small to medium datasets (MB-GB range)
    - Schema auto-inference
    - Quick prototyping
    """
    print("\n" + "=" * 70)
    print("Example 1: Pandas-Based Validation")
    print("=" * 70 + "\n")

    # Create batch environment
    env_settings = EnvironmentSettings.in_batch_mode()
    table_env = TableEnvironment.create(env_settings)

    # Create sample data with bad rows
    sample_data = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5],
            "amount": [
                100.50,
                999999999999999999999999999999999999999.99,  # DECIMAL overflow!
                -50.00,
                200.75,
                300.25,
            ],
            "customer_name": [
                "Alice",
                "Bob",
                "Charlie\x00",  # NULL byte (forbidden)
                "David",
                "Eve" * 1000000,  # Too long!
            ],
        }
    )

    # Convert to Flink Table
    source_table = table_env.from_pandas(sample_data)

    # Create guard with Snowflake profile
    guard = PyFlinkGuard(
        table_env,
        schema="auto",  # Auto-infer schema
        database_profile="snowflake",  # Apply Snowflake constraints
    )

    # Validate - returns (valid_table, invalid_table)
    valid_table, invalid_table = guard.validate(source_table)

    # Materialize results
    valid_df = valid_table.to_pandas()
    invalid_df = invalid_table.to_pandas()

    print(f"✅ Valid rows: {len(valid_df)}")
    print(valid_df)
    print(f"\n❌ Invalid rows (quarantined): {len(invalid_df)}")
    print(invalid_df)


def example_2_udf_based_validation():
    """
    Example 2: UDF-based validation (faster for large datasets).

    Best for:
    - Large datasets (GB-TB range)
    - Distributed validation
    - No materialization needed
    - Explicit schema required
    """
    print("\n" + "=" * 70)
    print("Example 2: UDF-Based Validation (Distributed)")
    print("=" * 70 + "\n")

    # Create batch environment
    env_settings = EnvironmentSettings.in_batch_mode()
    table_env = TableEnvironment.create(env_settings)

    # Create sample data
    sample_data = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "name": ["Alice", "Bob", "Charlie" * 100, "David", "Eve"],  # Charlie too long
            "score": [95.5, 88.2, 1e40, 92.1, 87.3],  # score=1e40 exceeds precision
        }
    )

    source_table = table_env.from_pandas(sample_data)

    # Create UDF validator
    validator = FlinkUDFValidator(table_env, database_profile="snowflake")

    # Define explicit schema with constraints
    schema = {
        "id": {"type": int},
        "name": {"type": str, "max_length": 255},
        "score": {"type": float, "precision": 10},
    }

    # Validate using UDFs (no materialization!)
    valid_table, invalid_table = validator.validate(source_table, schema)

    # Results stay in Flink - only materialize when needed
    print(f"✅ Valid rows: {len(valid_table.to_pandas())}")
    print(f"❌ Invalid rows: {len(invalid_table.to_pandas())}")


def example_3_convenience_function():
    """
    Example 3: Using the convenience function.

    Easiest way to validate a table without creating guard objects.
    """
    print("\n" + "=" * 70)
    print("Example 3: Convenience Function")
    print("=" * 70 + "\n")

    env_settings = EnvironmentSettings.in_batch_mode()
    table_env = TableEnvironment.create(env_settings)

    sample_data = pd.DataFrame({"id": [1, 2, 3], "value": [10, 20, 30]})

    source_table = table_env.from_pandas(sample_data)

    # Simple one-liner validation
    valid, invalid = validate_table(
        source_table,
        table_env,
        schema="auto",
        database_profile="snowflake",
    )

    print(f"✅ Valid: {len(valid.to_pandas())} rows")
    print(f"❌ Invalid: {len(invalid.to_pandas())} rows")


def example_4_filesystem_quarantine():
    """
    Example 4: Quarantine to filesystem (S3, HDFS, local).

    Uses Flink's native filesystem connector for distributed writes.
    """
    print("\n" + "=" * 70)
    print("Example 4: Filesystem Quarantine")
    print("=" * 70 + "\n")

    env_settings = EnvironmentSettings.in_batch_mode()
    table_env = TableEnvironment.create(env_settings)

    sample_data = pd.DataFrame(
        {"id": [1, 2, 3], "name": ["Alice", "Bob\x00", "Charlie"]}  # Bob has NULL byte
    )

    source_table = table_env.from_pandas(sample_data)

    # Validate
    guard = PyFlinkGuard(table_env, schema="auto", database_profile="snowflake")
    _valid_table, invalid_table = guard.validate(source_table)

    # Write invalid data to filesystem
    sink = FlinkFilesystemSink(
        table_env,
        path="/tmp/quarantine/{run_id}/",  # Can be S3: s3://bucket/quarantine/{run_id}/
        format="parquet",
    )

    run_id = "20250126_120000"
    sink.write(invalid_table, run_id)

    print(f"✅ Quarantined data written to /tmp/quarantine/{run_id}/")


def example_5_jdbc_quarantine():
    """
    Example 5: Quarantine to database via JDBC.

    Supports Postgres, MySQL, Snowflake, etc. - any JDBC-compatible database.
    """
    print("\n" + "=" * 70)
    print("Example 5: JDBC Quarantine")
    print("=" * 70 + "\n")

    env_settings = EnvironmentSettings.in_batch_mode()
    table_env = TableEnvironment.create(env_settings)

    sample_data = pd.DataFrame({"id": [1, 2, 3], "status": ["ok", "bad\x1a", "ok"]})  # EOF char

    source_table = table_env.from_pandas(sample_data)

    # Validate
    guard = PyFlinkGuard(table_env, schema="auto", database_profile="snowflake")
    _valid_table, _invalid_table = guard.validate(source_table)

    # Write to database
    # Note: Requires JDBC driver in Flink classpath
    FlinkJDBCSink(
        table_env,
        jdbc_url="jdbc:postgresql://localhost:5432/mydb",
        table_name="quarantine_data",
        username="user",
        password="pass",
    )

    # sink.write(invalid_table, run_id)  # Uncomment to actually write

    print("✅ JDBC sink configured (commented out to avoid actual DB write)")


def example_6_streaming_with_windows():
    """
    Example 6: Streaming validation with bounded windows.

    Demonstrates validating streaming data using tumbling windows.
    """
    print("\n" + "=" * 70)
    print("Example 6: Streaming with Bounded Windows")
    print("=" * 70 + "\n")

    # Create streaming environment
    env_settings = EnvironmentSettings.in_streaming_mode()
    table_env = TableEnvironment.create(env_settings)

    # Simulate streaming data with timestamps
    stream_data = pd.DataFrame(
        {
            "event_id": [1, 2, 3, 4, 5],
            "user_id": [100, 200, 300, 400, 500],
            "value": [10.5, 1e50, 30.2, 40.1, 50.3],  # value=1e50 is invalid
            "event_time": pd.to_datetime(
                [
                    "2024-01-01 10:00:00",
                    "2024-01-01 10:15:00",
                    "2024-01-01 10:30:00",
                    "2024-01-01 10:45:00",
                    "2024-01-01 11:00:00",
                ]
            ),
        }
    )

    # Convert to Flink Table
    # Note: In production, you'd read from Kafka, file source, etc.
    source_table = table_env.from_pandas(stream_data)

    # Register as temporary view
    table_env.create_temporary_view("events", source_table)

    # Create bounded window query
    # In production, you'd use watermarks and tumbling windows
    bounded_table = table_env.sql_query(
        """
        SELECT event_id, user_id, value
        FROM events
        WHERE event_time BETWEEN
            TIMESTAMP '2024-01-01 10:00:00'
            AND TIMESTAMP '2024-01-01 11:00:00'
    """
    )

    # Validate the bounded window
    guard = PyFlinkGuard(
        table_env,
        schema={
            "event_id": {"type": int},
            "user_id": {"type": int},
            "value": {"type": float, "precision": 10},
        },
        database_profile="snowflake",
    )

    valid_table, invalid_table = guard.validate(bounded_table)

    print(f"✅ Valid events: {len(valid_table.to_pandas())}")
    print(f"❌ Invalid events: {len(invalid_table.to_pandas())}")


def example_7_manual_schema():
    """
    Example 7: Manual schema definition with custom constraints.

    Full control over validation rules.
    """
    print("\n" + "=" * 70)
    print("Example 7: Manual Schema with Custom Constraints")
    print("=" * 70 + "\n")

    env_settings = EnvironmentSettings.in_batch_mode()
    table_env = TableEnvironment.create(env_settings)

    sample_data = pd.DataFrame(
        {
            "product_id": [1, 2, 3],
            "price": [99.99, 199.99, 299.99],
            "description": ["Short", "Medium description", "Very long " * 1000],
        }
    )

    source_table = table_env.from_pandas(sample_data)

    # Define explicit schema with custom constraints
    schema = {
        "product_id": {"type": int, "min": 1, "max": 1000000},
        "price": {"type": float, "precision": 10, "scale": 2, "min": 0, "max": 999999.99},
        "description": {
            "type": str,
            "max_length": 500,
            "forbidden_chars": ["\x00", "\x1a"],  # NULL byte, EOF
        },
    }

    guard = PyFlinkGuard(table_env, schema=schema)
    valid_table, invalid_table = guard.validate(source_table)

    print(f"✅ Valid products: {len(valid_table.to_pandas())}")
    print(f"❌ Invalid products: {len(invalid_table.to_pandas())}")


if __name__ == "__main__":
    print("\n🎣 Barbless Native PyFlink Examples 🎣\n")
    print("Demonstrating data quarantine without Airflow\n")

    # Run all examples
    example_1_pandas_based_validation()
    example_2_udf_based_validation()
    example_3_convenience_function()
    example_4_filesystem_quarantine()
    example_5_jdbc_quarantine()
    example_6_streaming_with_windows()
    example_7_manual_schema()

    print("\n" + "=" * 70)
    print("✅ All examples completed successfully!")
    print("=" * 70 + "\n")
