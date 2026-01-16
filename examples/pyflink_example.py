"""
Example: Using Barbless with PyFlink Table API

This example demonstrates how to use Barbless to validate and quarantine
bad data in PyFlink pipelines, supporting both batch and streaming modes.
"""

from datetime import datetime

from airflow.decorators import dag, task
from pyflink.table import EnvironmentSettings, TableEnvironment

import barbless


@dag(
    dag_id="pyflink_barbless_example",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
)
def pyflink_barbless_pipeline():
    """
    Example DAG showing Barbless integration with PyFlink.

    Demonstrates:
    - Batch mode validation
    - Streaming mode with bounded windows
    - Database profile validation (Snowflake)
    - Quarantine to S3
    """

    @barbless.guard(
        schema="auto",
        schema_path="s3://schemas/orders/flink-{date}.yaml",
        database_profile="snowflake",
        quarantine_to="s3://quarantine/orders/{run_id}/",
    )
    @task
    def extract_and_validate_batch():
        """
        Extract data using PyFlink batch mode and validate with Barbless.

        Bad rows (DECIMAL overflow, VARCHAR too long, forbidden chars) are
        automatically quarantined to S3.
        """
        # Create batch table environment
        env_settings = EnvironmentSettings.in_batch_mode()
        table_env = TableEnvironment.create(env_settings)

        # Example: Read from CSV
        table_env.execute_sql(
            """
            CREATE TABLE source_orders (
                order_id BIGINT,
                customer_name STRING,
                amount DECIMAL(38, 2),
                created_at TIMESTAMP(3)
            ) WITH (
                'connector' = 'filesystem',
                'path' = 's3://raw-data/orders/',
                'format' = 'csv'
            )
        """
        )

        # Read and transform
        orders = table_env.from_path("source_orders")
        result = orders.select("order_id, customer_name, amount, created_at").where("amount > 0")

        # Barbless validates against Snowflake constraints:
        # - DECIMAL(38,37) precision
        # - VARCHAR(16MB) length
        # - Forbidden chars (NULL byte, EOF, control chars)
        return result

    @barbless.guard(
        schema="auto",
        quarantine_to="s3://quarantine/events/{run_id}/",
    )
    @task
    def process_streaming_window():
        """
        Process bounded streaming window with Barbless validation.

        Uses tumbling windows to create bounded datasets from streams.
        """
        env_settings = EnvironmentSettings.in_streaming_mode()
        table_env = TableEnvironment.create(env_settings)

        # Example: Read from Kafka with watermarks
        table_env.execute_sql(
            """
            CREATE TABLE kafka_events (
                event_id STRING,
                user_id BIGINT,
                event_type STRING,
                event_time TIMESTAMP(3),
                WATERMARK FOR event_time AS event_time - INTERVAL '5' SECOND
            ) WITH (
                'connector' = 'kafka',
                'topic' = 'user-events',
                'properties.bootstrap.servers' = 'kafka:9092',
                'format' = 'json'
            )
        """
        )

        # Process 1-hour tumbling window (bounded)
        windowed_events = table_env.sql_query(
            """
            SELECT
                event_id,
                user_id,
                event_type,
                TUMBLE_END(event_time, INTERVAL '1' HOUR) as window_end
            FROM kafka_events
            WHERE event_time BETWEEN
                CURRENT_TIMESTAMP - INTERVAL '1' HOUR
                AND CURRENT_TIMESTAMP
            GROUP BY
                TUMBLE(event_time, INTERVAL '1' HOUR),
                event_id,
                user_id,
                event_type
        """
        )

        # Barbless materializes the window and validates
        return windowed_events

    @task
    def load_to_warehouse(validated_data):
        """
        Load validated data to Snowflake.

        All bad data has been quarantined, so this load should never fail
        due to data quality issues.
        """
        # Convert Flink Table to pandas for Snowflake load

        df = validated_data.to_pandas() if hasattr(validated_data, "to_pandas") else validated_data

        # Load to Snowflake (using SnowflakeHook or similar)
        print(f"Loading {len(df)} validated rows to Snowflake")
        # snowflake_hook.load_dataframe(df, 'ANALYTICS.CLEAN.ORDERS')

        return df

    # Pipeline flow
    batch_data = extract_and_validate_batch()
    stream_data = process_streaming_window()

    # Load both datasets
    load_to_warehouse(batch_data)
    load_to_warehouse(stream_data)


# Instantiate the DAG
dag_instance = pyflink_barbless_pipeline()


# Standalone example (not in Airflow)
def standalone_batch_example():
    """
    Run PyFlink + Barbless validation outside Airflow.

    Useful for local testing or non-Airflow pipelines.
    """
    import pandas as pd

    # Create sample data with some bad rows
    sample_data = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5],
            "amount": [
                100.50,
                999999999999999999999999999999999999999.99,  # DECIMAL overflow!
                -50.00,  # Negative amount
                200.75,
                300.25,
            ],
            "customer_name": [
                "Alice",
                "Bob",
                "Charlie" + "\x00",  # NULL byte! (forbidden)
                "David",
                "Eve" * 1000000,  # Too long! (exceeds VARCHAR limits)
            ],
        }
    )

    # Create Flink batch environment
    env_settings = EnvironmentSettings.in_batch_mode()
    table_env = TableEnvironment.create(env_settings)
    flink_table = table_env.from_pandas(sample_data)

    # Apply Barbless validation
    # Infer and apply Snowflake profile
    from barbless.dataframe import PyFlinkAdapter
    from barbless.guard import _apply_database_profile
    from barbless.schema import SchemaValidator

    adapter = PyFlinkAdapter(flink_table, table_env)
    dtypes = adapter.get_dtypes()

    # Apply Snowflake constraints
    enhanced_schema = _apply_database_profile(dtypes, "snowflake")

    # Validate
    validator = SchemaValidator(enhanced_schema)
    pandas_df = adapter.to_pandas()
    valid_data, invalid_data = validator.validate(pandas_df)

    print("\nValidation Results:")
    print(f"Valid rows: {len(valid_data)}")
    print(f"Invalid rows: {len(invalid_data)}")

    if len(invalid_data) > 0:
        print("\nInvalid rows (would be quarantined):")
        print(invalid_data)

    return valid_data, invalid_data


if __name__ == "__main__":
    # Run standalone example
    print("Running PyFlink + Barbless standalone example...")
    valid, invalid = standalone_batch_example()
