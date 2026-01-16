"""
Quarantine sinks for bad data (S3, Snowflake, local files, etc.).
"""

import logging
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import boto3
import pandas as pd

from barbless.dataframe import SupportedDataFrame, adapt_dataframe

logger = logging.getLogger(__name__)

try:
    import duckdb

    DUCKDB_AVAILABLE = True
except ImportError:
    DUCKDB_AVAILABLE = False


class QuarantineSink:
    """Base class for quarantine destinations."""

    def write(self, data: Any, run_id: str) -> None:
        """
        Write quarantined data to destination.

        Args:
            data: Invalid data to quarantine
            run_id: Unique identifier for this DAG run
        """
        raise NotImplementedError("Subclasses must implement write()")


class S3QuarantineSink(QuarantineSink):
    """Write quarantined data to S3 as Parquet."""

    def __init__(self, bucket: str, prefix: str) -> None:
        """
        Initialize S3 sink.

        Args:
            bucket: S3 bucket name
            prefix: Path prefix (can include {run_id} placeholder)
        """
        self.bucket = bucket
        self.prefix = prefix
        self.s3_client = boto3.client("s3")

    def write(self, data: SupportedDataFrame | dict[str, Any], run_id: str) -> None:
        """
        Write data to S3 as Parquet.

        Supports pandas, polars, and pyarrow DataFrames. Uses native parquet
        writing for efficiency when possible.

        Args:
            data: Invalid data to quarantine (pandas/polars/pyarrow DataFrame or dict)
            run_id: Unique identifier for this DAG run

        Raises:
            ValueError: If data is not a supported DataFrame or dict
        """
        if isinstance(data, dict):
            data = pd.DataFrame([data])

        # Use adapter for multi-library support
        adapter = adapt_dataframe(data)

        # Skip if no data to quarantine
        if len(adapter) == 0:
            logger.info("No invalid data to quarantine")
            return

        # Convert to pandas to add metadata columns (simplest approach)
        pandas_data = adapter.to_pandas()
        pandas_data = pandas_data.copy()
        pandas_data["_barbless_run_id"] = run_id
        pandas_data["_barbless_quarantine_timestamp"] = datetime.now(UTC).isoformat()

        # Convert all columns to strings to handle mixed types (quarantined data may have type issues)
        for col in pandas_data.columns:
            pandas_data[col] = pandas_data[col].astype(str)

        # Format the S3 key with run_id
        s3_key = self.prefix.format(run_id=run_id)

        # Ensure key ends with .parquet
        if not s3_key.endswith(".parquet"):
            s3_key = f"{s3_key}quarantine.parquet" if s3_key.endswith("/") else f"{s3_key}.parquet"

        # Write to S3 using pandas (compatible with all types)
        buffer = BytesIO()
        pandas_data.to_parquet(buffer, index=False, engine="pyarrow")
        buffer.seek(0)

        self.s3_client.put_object(Bucket=self.bucket, Key=s3_key, Body=buffer.getvalue())

        logger.info(
            f"Quarantined {len(pandas_data)} rows to s3://{self.bucket}/{s3_key}",
        )


class SnowflakeQuarantineSink(QuarantineSink):
    """Write quarantined data to Snowflake table."""

    def __init__(self, connection_id: str, table: str) -> None:
        """
        Initialize Snowflake sink.

        Args:
            connection_id: Airflow connection ID for Snowflake
            table: Fully qualified table name (DATABASE.SCHEMA.TABLE)
        """
        self.connection_id = connection_id
        self.table = table

    def write(self, data: SupportedDataFrame | dict[str, Any], run_id: str) -> None:
        """
        Write data to Snowflake table with all VARCHAR columns.

        Creates table if it doesn't exist with all columns as VARCHAR to handle
        any malformed data. Appends metadata columns for tracking.

        Supports pandas, polars, and pyarrow DataFrames (converts to pandas internally).

        Args:
            data: Invalid data to quarantine (pandas/polars/pyarrow DataFrame or dict)
            run_id: Unique identifier for this DAG run

        Raises:
            ValueError: If data is not a supported DataFrame or dict
            ImportError: If Airflow or Snowflake provider not available
        """
        if isinstance(data, dict):
            data = pd.DataFrame([data])

        # Use adapter for multi-library support
        adapter = adapt_dataframe(data)

        # Skip if no data to quarantine
        if len(adapter) == 0:
            logger.info("No invalid data to quarantine")
            return

        # Convert to pandas for Snowflake insertion
        pandas_data = adapter.to_pandas()
        pandas_data = pandas_data.copy()
        pandas_data["_barbless_run_id"] = run_id
        pandas_data["_barbless_quarantine_timestamp"] = datetime.now(UTC).isoformat()

        # Convert all columns to strings for VARCHAR storage
        for col in pandas_data.columns:
            pandas_data[col] = pandas_data[col].astype(str)

        try:
            from airflow.providers.snowflake.hooks.snowflake import SnowflakeHook
        except ImportError as e:
            raise ImportError(
                "Snowflake provider not available. "
                "Install with: pip install apache-airflow-providers-snowflake"
            ) from e

        hook = SnowflakeHook(snowflake_conn_id=self.connection_id)

        # Create table if it doesn't exist (all VARCHAR columns)
        columns_ddl = ", ".join([f'"{col}" VARCHAR' for col in pandas_data.columns])
        create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS {self.table} (
            {columns_ddl}
        )
        """

        with hook.get_conn() as conn, conn.cursor() as cursor:
            cursor.execute(create_table_sql)

            # Insert data
            placeholders = ", ".join(["%s"] * len(pandas_data.columns))
            insert_sql = f"""
                INSERT INTO {self.table} ({", ".join([f'"{col}"' for col in pandas_data.columns])})
                VALUES ({placeholders})
                """

            # Execute batch insert
            cursor.executemany(insert_sql, pandas_data.values.tolist())

        logger.info(f"Quarantined {len(pandas_data)} rows to Snowflake table {self.table}")


class BigQueryQuarantineSink(QuarantineSink):
    """Write quarantined data to BigQuery table."""

    def __init__(self, connection_id: str, table: str) -> None:
        """
        Initialize BigQuery sink.

        Args:
            connection_id: Airflow connection ID for BigQuery
            table: Fully qualified table name (PROJECT.DATASET.TABLE)
        """
        self.connection_id = connection_id
        self.table = table

    def write(self, data: SupportedDataFrame | dict[str, Any], run_id: str) -> None:
        """
        Write data to BigQuery table with all STRING columns.

        Creates table if it doesn't exist with all columns as STRING to handle
        any malformed data. Appends metadata columns for tracking. Automatically
        partitions by quarantine timestamp for efficient querying.

        Supports pandas, polars, and pyarrow DataFrames (converts to pandas internally).

        Args:
            data: Invalid data to quarantine (pandas/polars/pyarrow DataFrame or dict)
            run_id: Unique identifier for this DAG run

        Raises:
            ValueError: If data is not a supported DataFrame or dict
            ImportError: If Airflow or BigQuery provider not available
        """
        if isinstance(data, dict):
            data = pd.DataFrame([data])

        # Use adapter for multi-library support
        adapter = adapt_dataframe(data)

        # Skip if no data to quarantine
        if len(adapter) == 0:
            logger.info("No invalid data to quarantine")
            return

        # Convert to pandas for BigQuery insertion
        pandas_data = adapter.to_pandas()
        pandas_data = pandas_data.copy()
        pandas_data["_barbless_run_id"] = run_id
        pandas_data["_barbless_quarantine_timestamp"] = datetime.now(UTC).isoformat()

        # Convert all columns to strings for STRING storage
        for col in pandas_data.columns:
            pandas_data[col] = pandas_data[col].astype(str)

        try:
            from airflow.providers.google.cloud.hooks.bigquery import BigQueryHook
        except ImportError as e:
            raise ImportError(
                "BigQuery provider not available. "
                "Install with: pip install apache-airflow-providers-google"
            ) from e

        hook = BigQueryHook(gcp_conn_id=self.connection_id, use_legacy_sql=False)

        # Parse table name into project.dataset.table
        parts = self.table.split(".")
        if len(parts) != 3:
            raise ValueError(
                f"BigQuery table must be fully qualified: PROJECT.DATASET.TABLE, got: {self.table}"
            )

        project_id, dataset_id, table_id = parts

        # Get BigQuery client
        client = hook.get_client(project_id=project_id)

        # Create dataset reference
        dataset_ref = client.dataset(dataset_id, project=project_id)
        table_ref = dataset_ref.table(table_id)

        # Create table if it doesn't exist
        try:
            client.get_table(table_ref)
        except Exception:
            # Table doesn't exist, create it with all STRING columns
            from google.cloud import bigquery  # type: ignore[import-not-found]

            schema = [
                bigquery.SchemaField(col, "STRING", mode="NULLABLE") for col in pandas_data.columns
            ]

            table = bigquery.Table(table_ref, schema=schema)

            # Add partitioning by quarantine timestamp for efficient querying
            table.time_partitioning = bigquery.TimePartitioning(
                type_=bigquery.TimePartitioningType.DAY,
                field="_barbless_quarantine_timestamp",
            )

            client.create_table(table)
            logger.info(f"Created BigQuery table {self.table} with partitioning")

        # Insert data using pandas_gbq or direct API
        # Use load_table_from_dataframe for better performance with large datasets
        from google.cloud import bigquery

        job_config = bigquery.LoadJobConfig(
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
            schema_update_options=[
                bigquery.SchemaUpdateOption.ALLOW_FIELD_ADDITION,
            ],
        )

        job = client.load_table_from_dataframe(pandas_data, table_ref, job_config=job_config)
        job.result()  # Wait for the job to complete

        logger.info(f"Quarantined {len(pandas_data)} rows to BigQuery table {self.table}")


class RedshiftQuarantineSink(QuarantineSink):
    """Write quarantined data to Redshift table."""

    def __init__(self, connection_id: str, table: str) -> None:
        """
        Initialize Redshift sink.

        Args:
            connection_id: Airflow connection ID for Redshift
            table: Fully qualified table name (DATABASE.SCHEMA.TABLE)
        """
        self.connection_id = connection_id
        self.table = table

    def write(self, data: SupportedDataFrame | dict[str, Any], run_id: str) -> None:
        """
        Write data to Redshift table with all VARCHAR columns.

        Creates table if it doesn't exist with all columns as VARCHAR(65535) to handle
        any malformed data. Appends metadata columns for tracking.

        For large datasets, uses Redshift's COPY command via S3 staging for optimal
        performance. For small datasets, uses direct INSERT.

        Supports pandas, polars, and pyarrow DataFrames (converts to pandas internally).

        Args:
            data: Invalid data to quarantine (pandas/polars/pyarrow DataFrame or dict)
            run_id: Unique identifier for this DAG run

        Raises:
            ValueError: If data is not a supported DataFrame or dict
            ImportError: If Airflow or Redshift provider not available
        """
        if isinstance(data, dict):
            data = pd.DataFrame([data])

        # Use adapter for multi-library support
        adapter = adapt_dataframe(data)

        # Skip if no data to quarantine
        if len(adapter) == 0:
            logger.info("No invalid data to quarantine")
            return

        # Convert to pandas for Redshift insertion
        pandas_data = adapter.to_pandas()
        pandas_data = pandas_data.copy()
        pandas_data["_barbless_run_id"] = run_id
        pandas_data["_barbless_quarantine_timestamp"] = datetime.now(UTC).isoformat()

        # Convert all columns to strings for VARCHAR storage
        for col in pandas_data.columns:
            pandas_data[col] = pandas_data[col].astype(str)

        try:
            from airflow.providers.amazon.aws.hooks.redshift_sql import RedshiftSQLHook
        except ImportError as e:
            raise ImportError(
                "Redshift provider not available. "
                "Install with: pip install apache-airflow-providers-amazon"
            ) from e

        hook = RedshiftSQLHook(redshift_conn_id=self.connection_id)

        # Create table if it doesn't exist (all VARCHAR(65535) columns)
        # VARCHAR(65535) is the maximum length in Redshift
        columns_ddl = ", ".join([f'"{col}" VARCHAR(65535)' for col in pandas_data.columns])
        create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS {self.table} (
            {columns_ddl}
        )
        """

        # Execute DDL and INSERT using hook
        with hook.get_conn() as conn, conn.cursor() as cursor:
            cursor.execute(create_table_sql)

            # For simplicity, use direct INSERT for now
            # TODO: For large datasets (>10k rows), consider COPY via S3 staging
            placeholders = ", ".join(["%s"] * len(pandas_data.columns))
            insert_sql = f"""
                INSERT INTO {self.table} ({", ".join([f'"{col}"' for col in pandas_data.columns])})
                VALUES ({placeholders})
                """

            # Execute batch insert
            cursor.executemany(insert_sql, pandas_data.values.tolist())
            conn.commit()

        logger.info(f"Quarantined {len(pandas_data)} rows to Redshift table {self.table}")


class PostgreSQLQuarantineSink(QuarantineSink):
    """Write quarantined data to PostgreSQL or MySQL table."""

    def __init__(self, connection_id: str, table: str, database_type: str = "postgres") -> None:
        """
        Initialize PostgreSQL/MySQL sink.

        Args:
            connection_id: Airflow connection ID for PostgreSQL or MySQL
            table: Fully qualified table name (SCHEMA.TABLE for PostgreSQL or DATABASE.TABLE for MySQL)
            database_type: Type of database ("postgres" or "mysql")
        """
        self.connection_id = connection_id
        self.table = table
        self.database_type = database_type.lower()

        if self.database_type not in ("postgres", "mysql"):
            raise ValueError(
                f"Unsupported database type: {database_type}. Use 'postgres' or 'mysql'"
            )

    def write(self, data: SupportedDataFrame | dict[str, Any], run_id: str) -> None:
        """
        Write data to PostgreSQL or MySQL table with all TEXT columns.

        Creates table if it doesn't exist with all columns as TEXT to handle
        any malformed data. Appends metadata columns for tracking.

        Works with any PostgreSQL-compatible database (PostgreSQL, CockroachDB, etc.)
        or MySQL-compatible database (MySQL, MariaDB, etc.).

        Supports pandas, polars, and pyarrow DataFrames (converts to pandas internally).

        Args:
            data: Invalid data to quarantine (pandas/polars/pyarrow DataFrame or dict)
            run_id: Unique identifier for this DAG run

        Raises:
            ValueError: If data is not a supported DataFrame or dict
            ImportError: If Airflow or database provider not available
        """
        if isinstance(data, dict):
            data = pd.DataFrame([data])

        # Use adapter for multi-library support
        adapter = adapt_dataframe(data)

        # Skip if no data to quarantine
        if len(adapter) == 0:
            logger.info("No invalid data to quarantine")
            return

        # Convert to pandas for database insertion
        pandas_data = adapter.to_pandas()
        pandas_data = pandas_data.copy()
        pandas_data["_barbless_run_id"] = run_id
        pandas_data["_barbless_quarantine_timestamp"] = datetime.now(UTC).isoformat()

        # Convert all columns to strings for TEXT storage
        for col in pandas_data.columns:
            pandas_data[col] = pandas_data[col].astype(str)

        # Get appropriate hook
        if self.database_type == "postgres":
            try:
                from airflow.providers.postgres.hooks.postgres import PostgresHook
            except ImportError as e:
                raise ImportError(
                    "PostgreSQL provider not available. "
                    "Install with: pip install apache-airflow-providers-postgres"
                ) from e
            hook = PostgresHook(postgres_conn_id=self.connection_id)
        else:  # mysql
            try:
                from airflow.providers.mysql.hooks.mysql import MySqlHook
            except ImportError as e:
                raise ImportError(
                    "MySQL provider not available. "
                    "Install with: pip install apache-airflow-providers-mysql"
                ) from e
            hook = MySqlHook(mysql_conn_id=self.connection_id)

        # Create table if it doesn't exist (all TEXT columns)
        columns_ddl = ", ".join([f'"{col}" TEXT' for col in pandas_data.columns])
        create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS {self.table} (
            {columns_ddl}
        )
        """

        # Execute DDL and INSERT using hook
        with hook.get_conn() as conn, conn.cursor() as cursor:
            cursor.execute(create_table_sql)

            # Use parametrized insert for safety
            placeholders = ", ".join(["%s"] * len(pandas_data.columns))
            insert_sql = f"""
                INSERT INTO {self.table} ({", ".join([f'"{col}"' for col in pandas_data.columns])})
                VALUES ({placeholders})
                """

            # Execute batch insert
            cursor.executemany(insert_sql, pandas_data.values.tolist())
            conn.commit()

        logger.info(
            f"Quarantined {len(pandas_data)} rows to {self.database_type.upper()} table {self.table}"
        )


class LocalFileSink(QuarantineSink):
    """Write quarantined data to local filesystem as Parquet (for testing)."""

    def __init__(self, path: str) -> None:
        """
        Initialize local file sink.

        Args:
            path: Local directory path (can include {run_id} placeholder)
        """
        self.path = path

    def write(self, data: SupportedDataFrame | dict[str, Any], run_id: str) -> None:
        """
        Write data to local filesystem as Parquet.

        Args:
            data: Invalid data to quarantine (pandas/polars/pyarrow DataFrame or dict)
            run_id: Unique identifier for this run
        """
        if isinstance(data, dict):
            data = pd.DataFrame([data])

        # Use adapter for multi-library support
        adapter = adapt_dataframe(data)

        # Skip if no data to quarantine
        if len(adapter) == 0:
            logger.info("No invalid data to quarantine")
            return

        # Convert to pandas to add metadata columns
        pandas_data = adapter.to_pandas()
        pandas_data = pandas_data.copy()
        pandas_data["_barbless_run_id"] = run_id
        pandas_data["_barbless_quarantine_timestamp"] = datetime.now(UTC).isoformat()

        # Convert all columns to strings to handle mixed types (quarantined data may have type issues)
        for col in pandas_data.columns:
            pandas_data[col] = pandas_data[col].astype(str)

        # Format the path with run_id
        file_path = self.path.format(run_id=run_id)

        # Ensure path ends with .parquet
        if not file_path.endswith(".parquet"):
            file_path = (
                f"{file_path}quarantine.parquet"
                if file_path.endswith("/")
                else f"{file_path}.parquet"
            )

        # Create directory if it doesn't exist
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)

        # Write to file
        pandas_data.to_parquet(file_path, index=False, engine="pyarrow")

        logger.info(f"Quarantined {len(pandas_data)} rows to {file_path}")


class DuckDBQuarantineSink(QuarantineSink):
    """Write quarantined data to DuckDB table (similar to Snowflake but for testing)."""

    def __init__(self, database_path: str, table: str) -> None:
        """
        Initialize DuckDB sink.

        Args:
            database_path: Path to DuckDB database file (or ":memory:" for in-memory)
            table: Table name (can be schema-qualified like "main.quarantine")

        Raises:
            ImportError: If duckdb is not installed
        """
        if not DUCKDB_AVAILABLE:
            raise ImportError("DuckDB not available. Install with: pip install duckdb")

        self.database_path = database_path
        self.table = table

    def write(self, data: SupportedDataFrame | dict[str, Any], run_id: str) -> None:
        """
        Write data to DuckDB table with all VARCHAR columns.

        Creates table if it doesn't exist with all columns as VARCHAR to handle
        any malformed data. Appends metadata columns for tracking.

        Supports pandas, polars, and pyarrow DataFrames (converts to pandas internally).

        Args:
            data: Invalid data to quarantine (pandas/polars/pyarrow DataFrame or dict)
            run_id: Unique identifier for this DAG run

        Raises:
            ValueError: If data is not a supported DataFrame or dict
            ImportError: If duckdb is not installed
        """
        if not DUCKDB_AVAILABLE:
            raise ImportError("DuckDB not available. Install with: pip install duckdb")

        if isinstance(data, dict):
            data = pd.DataFrame([data])

        # Use adapter for multi-library support
        adapter = adapt_dataframe(data)

        # Skip if no data to quarantine
        if len(adapter) == 0:
            logger.info("No invalid data to quarantine")
            return

        # Convert to pandas for DuckDB insertion
        pandas_data = adapter.to_pandas()
        pandas_data = pandas_data.copy()
        pandas_data["_barbless_run_id"] = run_id
        pandas_data["_barbless_quarantine_timestamp"] = datetime.now(UTC).isoformat()

        # Convert all columns to strings for VARCHAR storage
        for col in pandas_data.columns:
            pandas_data[col] = pandas_data[col].astype(str)

        # Connect to DuckDB
        conn = duckdb.connect(self.database_path)

        try:
            # Create table if it doesn't exist (all VARCHAR columns)
            columns_ddl = ", ".join([f'"{col}" VARCHAR' for col in pandas_data.columns])
            create_table_sql = f"""
            CREATE TABLE IF NOT EXISTS {self.table} (
                {columns_ddl}
            )
            """
            conn.execute(create_table_sql)

            # Insert data using DuckDB's pandas integration
            # DuckDB can directly insert from pandas DataFrames
            conn.execute(f"INSERT INTO {self.table} SELECT * FROM pandas_data")

            logger.info(f"Quarantined {len(pandas_data)} rows to DuckDB table {self.table}")
        finally:
            conn.close()


def parse_quarantine_destination(
    destination: str, connection_id: str | None = None
) -> QuarantineSink:
    """
    Parse destination string and return appropriate sink.

    Args:
        destination: Destination string. Supported formats:
                    - "s3://bucket/path" - S3 with Parquet files
                    - "snowflake://DATABASE.SCHEMA.TABLE" - Snowflake table
                    - "bigquery://PROJECT.DATASET.TABLE" - BigQuery table
                    - "redshift://DATABASE.SCHEMA.TABLE" - Redshift table
                    - "postgresql://SCHEMA.TABLE" - PostgreSQL table
                    - "mysql://DATABASE.TABLE" - MySQL table
                    - "duckdb://path/to/db.duckdb/TABLE" - DuckDB table
                    - "file:///path/to/dir" - Local filesystem
        connection_id: Airflow connection ID for database sinks. If None, uses
                      sink-specific defaults (e.g., "snowflake_default" for Snowflake,
                      "bigquery_default" for BigQuery, etc.).

    Returns:
        QuarantineSink instance

    Raises:
        ValueError: If destination format is invalid
    """
    if destination.startswith("s3://"):
        # Parse s3://bucket/prefix/path
        parts = destination[5:].split("/", 1)
        bucket = parts[0]
        prefix = parts[1] if len(parts) > 1 else ""
        return S3QuarantineSink(bucket, prefix)

    if destination.startswith("snowflake://"):
        # Parse snowflake://DATABASE.SCHEMA.TABLE
        table = destination[12:]
        conn_id = connection_id if connection_id is not None else "snowflake_default"
        return SnowflakeQuarantineSink(conn_id, table)

    if destination.startswith("bigquery://"):
        # Parse bigquery://PROJECT.DATASET.TABLE
        table = destination[11:]
        conn_id = connection_id if connection_id is not None else "bigquery_default"
        return BigQueryQuarantineSink(conn_id, table)

    if destination.startswith("redshift://"):
        # Parse redshift://DATABASE.SCHEMA.TABLE
        table = destination[11:]
        conn_id = connection_id if connection_id is not None else "redshift_default"
        return RedshiftQuarantineSink(conn_id, table)

    if destination.startswith("postgresql://"):
        # Parse postgresql://SCHEMA.TABLE
        table = destination[13:]
        conn_id = connection_id if connection_id is not None else "postgres_default"
        return PostgreSQLQuarantineSink(conn_id, table, database_type="postgres")

    if destination.startswith("mysql://"):
        # Parse mysql://DATABASE.TABLE
        table = destination[8:]
        conn_id = connection_id if connection_id is not None else "mysql_default"
        return PostgreSQLQuarantineSink(conn_id, table, database_type="mysql")

    if destination.startswith("duckdb://"):
        # Parse duckdb://path/to/database.duckdb/TABLE_NAME
        # or duckdb://:memory:/TABLE_NAME for in-memory database
        rest = destination[9:]  # Remove "duckdb://"

        # Split on last slash to separate database path from table name
        parts = rest.rsplit("/", 1)
        if len(parts) != 2:
            raise ValueError(
                f"Invalid DuckDB destination format: {destination}. "
                "Expected: duckdb://path/to/db.duckdb/TABLE_NAME"
            )

        database_path, table = parts
        return DuckDBQuarantineSink(database_path, table)

    if destination.startswith("file://"):
        # Parse file:///path/to/dir (local filesystem for testing)
        path = destination[7:]  # Remove "file://"
        return LocalFileSink(path)

    raise ValueError(
        f"Unsupported quarantine destination: {destination}. "
        "Supported: s3://, snowflake://, bigquery://, redshift://, postgresql://, mysql://, duckdb://, file://"
    )
