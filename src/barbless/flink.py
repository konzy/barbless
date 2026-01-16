"""
Native PyFlink integration for Barbless.

Provides Flink-native validation and quarantine without requiring Airflow.
Works with both batch and streaming execution modes.
"""

import logging
from datetime import UTC, datetime
from typing import Any

from barbless.constraints import get_database_profile
from barbless.schema import SchemaInferrer, SchemaValidator, load_schema, save_schema

logger = logging.getLogger(__name__)


class PyFlinkGuard:
    """
    Native PyFlink integration for data validation and quarantine.

    Unlike the @guard decorator (which requires Airflow), this class works
    directly with Flink Tables in standalone jobs, notebooks, or other frameworks.

    Example:
        from pyflink.table import EnvironmentSettings, TableEnvironment
        from barbless.flink import PyFlinkGuard

        # Create Flink environment
        env_settings = EnvironmentSettings.in_batch_mode()
        table_env = TableEnvironment.create(env_settings)

        # Create guard
        guard = PyFlinkGuard(
            table_env,
            schema='auto',
            database_profile='snowflake'
        )

        # Validate table
        source_table = table_env.from_path('my_source')
        valid_table, invalid_table = guard.validate(source_table)

        # Write outputs
        valid_table.execute_insert('clean_data_sink')
        invalid_table.execute_insert('quarantine_sink')
    """

    def __init__(
        self,
        table_env: Any,
        schema: str | dict[str, type | dict[str, Any]] = "auto",
        schema_path: str | None = None,
        database_profile: str | None = None,
        on_drift: str = "warn",
    ) -> None:
        """
        Initialize PyFlink guard.

        Args:
            table_env: PyFlink TableEnvironment instance
            schema: Schema definition or "auto" to infer from first table
            schema_path: Path to store/load schema (S3 or local)
            database_profile: Database profile ("snowflake", "bigquery", "redshift")
            on_drift: How to handle schema drift ("warn", "quarantine", "fail")
        """
        self.table_env = table_env
        self.schema_config = schema
        self.schema_path = schema_path
        self.database_profile = database_profile
        self.on_drift = on_drift

        # Loaded/inferred schema
        self.current_schema: dict[str, type | dict[str, Any]] | None = None

    def validate(
        self, table: Any, run_id: str | None = None
    ) -> tuple[Any, Any]:  # Returns (valid_table, invalid_table)
        """
        Validate a Flink Table and split into valid/invalid.

        This method materializes the table to pandas, validates, and converts
        back to two Flink Tables (valid and invalid).

        Args:
            table: PyFlink Table to validate
            run_id: Optional run identifier for tracking

        Returns:
            Tuple of (valid_table, invalid_table) as Flink Tables

        Example:
            guard = PyFlinkGuard(table_env, schema='auto')
            valid, invalid = guard.validate(source_table)
        """
        if run_id is None:
            run_id = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")

        # Load or infer schema
        if self.current_schema is None:
            self.current_schema = self._load_or_infer_schema(table)

        # Materialize table to pandas for validation
        from barbless.dataframe import PyFlinkAdapter

        adapter = PyFlinkAdapter(table, self.table_env)
        pandas_df = adapter.to_pandas()

        # Validate
        validator = SchemaValidator(self.current_schema)
        valid_data, invalid_data = validator.validate(pandas_df)

        # Add metadata columns
        valid_data = valid_data.copy()
        invalid_data = invalid_data.copy()

        valid_data["_barbless_run_id"] = run_id
        valid_data["_barbless_validated_at"] = datetime.now(UTC)

        invalid_data["_barbless_run_id"] = run_id
        invalid_data["_barbless_quarantined_at"] = datetime.now(UTC)

        # Convert back to Flink Tables
        valid_table = self.table_env.from_pandas(valid_data)
        invalid_table = self.table_env.from_pandas(invalid_data)

        # Log results
        logger.info(
            f"Validation complete: {len(valid_data)} valid, {len(invalid_data)} invalid rows"
        )

        return valid_table, invalid_table

    def validate_and_filter(self, table: Any, run_id: str | None = None) -> Any:
        """
        Validate and return only valid rows (invalid rows are logged but not returned).

        Convenience method when you don't need the invalid table.

        Args:
            table: PyFlink Table to validate
            run_id: Optional run identifier for tracking

        Returns:
            Valid Flink Table only

        Example:
            guard = PyFlinkGuard(table_env, schema='auto')
            clean_table = guard.validate_and_filter(source_table)
        """
        valid_table, invalid_table = self.validate(table, run_id)

        # Materialize invalid count for logging
        from barbless.dataframe import PyFlinkAdapter

        invalid_adapter = PyFlinkAdapter(invalid_table, self.table_env)
        invalid_count = len(invalid_adapter)

        if invalid_count > 0:
            logger.warning(f"Filtered out {invalid_count} invalid rows")

        return valid_table

    def _load_or_infer_schema(self, table: Any) -> dict[str, type | dict[str, Any]]:
        """
        Load existing schema or infer from table.

        Args:
            table: PyFlink Table to infer schema from

        Returns:
            Schema dictionary (simple or enhanced format)
        """
        if self.schema_config == "auto":
            # Try to load existing schema
            if self.schema_path:
                try:
                    loaded_schema = load_schema(self.schema_path)
                    logger.info(f"Loaded schema from {self.schema_path}")

                    # Apply database profile if specified
                    if self.database_profile:
                        schema = self._apply_database_profile(loaded_schema)
                        logger.info(f"Applied {self.database_profile} database profile constraints")
                    else:
                        schema = dict(loaded_schema)

                    return schema

                except FileNotFoundError:
                    # First run - infer schema
                    logger.info("No existing schema found, inferring from table")
                    return self._infer_and_save_schema(table)
            else:
                # Auto mode without schema_path - infer every time
                logger.warning(
                    "schema='auto' without schema_path - inferring schema but not persisting"
                )
                inferred = self._infer_schema(table)
                return dict(inferred)  # Convert to match return type
        else:
            # Explicit schema provided
            assert isinstance(self.schema_config, dict), "Schema must be 'auto' or dict"

            # Apply database profile if specified
            if self.database_profile:
                schema = self._apply_database_profile(self.schema_config)
                logger.info(f"Applied {self.database_profile} database profile constraints")
            else:
                schema = self.schema_config

            return schema

    def _infer_schema(self, table: Any) -> dict[str, type]:
        """
        Infer schema from Flink Table.

        Args:
            table: PyFlink Table to infer from

        Returns:
            Simple schema dictionary
        """
        from barbless.dataframe import PyFlinkAdapter

        adapter = PyFlinkAdapter(table, self.table_env)
        pandas_df = adapter.to_pandas()

        inferrer = SchemaInferrer()
        inferred_schema = inferrer.infer(pandas_df)

        return inferred_schema

    def _infer_and_save_schema(self, table: Any) -> dict[str, type | dict[str, Any]]:
        """
        Infer schema from table and save to schema_path.

        Args:
            table: PyFlink Table to infer from

        Returns:
            Schema dictionary (enhanced if database_profile specified)
        """
        inferred_schema = self._infer_schema(table)

        # Apply database profile if specified
        if self.database_profile:
            enhanced_schema = self._apply_database_profile(inferred_schema)
            logger.info(f"Applied {self.database_profile} database profile constraints")
        else:
            enhanced_schema = dict(inferred_schema)

        # Save only simple schema (enhanced schema is ephemeral)
        if self.schema_path:
            save_schema(inferred_schema, self.schema_path)
            logger.info(f"Saved inferred schema to {self.schema_path}")

        return enhanced_schema

    def _apply_database_profile(
        self, schema: dict[str, type] | dict[str, type | dict[str, Any]]
    ) -> dict[str, type | dict[str, Any]]:
        """
        Apply database-specific constraints to schema.

        Args:
            schema: Schema to enhance

        Returns:
            Enhanced schema with database constraints
        """
        profile = get_database_profile(self.database_profile or "snowflake")
        enhanced_schema: dict[str, type | dict[str, Any]] = {}

        for column, spec in schema.items():
            # Extract type
            col_type: type
            existing_constraints: dict[str, Any]

            if isinstance(spec, type):
                col_type = spec
                existing_constraints = {}
            elif isinstance(spec, dict):
                if "type" not in spec:
                    raise ValueError(f"Enhanced schema for '{column}' must include 'type' key")
                col_type = spec["type"]
                existing_constraints = {k: v for k, v in spec.items() if k != "type"}
            else:
                raise ValueError(
                    f"Invalid schema spec for '{column}': must be type or dict, got {type(spec)}"
                )

            # Build enhanced spec
            enhanced_spec: dict[str, Any] = {"type": col_type}

            # Apply database constraints
            if col_type in (int, float):
                numeric_constraints = profile.get_numeric_constraints()
                if numeric_constraints.precision is not None:
                    enhanced_spec["precision"] = numeric_constraints.precision
                if numeric_constraints.scale is not None:
                    enhanced_spec["scale"] = numeric_constraints.scale
                if numeric_constraints.min_value is not None:
                    enhanced_spec["min"] = numeric_constraints.min_value
                if numeric_constraints.max_value is not None:
                    enhanced_spec["max"] = numeric_constraints.max_value

            elif col_type is str:
                string_constraints = profile.get_string_constraints()
                if string_constraints.max_length is not None:
                    enhanced_spec["max_length"] = string_constraints.max_length
                if string_constraints.forbidden_chars is not None:
                    enhanced_spec["forbidden_chars"] = string_constraints.forbidden_chars

            # Merge with existing constraints
            enhanced_spec.update(existing_constraints)
            enhanced_schema[column] = enhanced_spec

        return enhanced_schema


class FlinkUDFValidator:
    """
    Flink UDF-based validation (non-materializing, distributed).

    Uses Flink SQL WHERE clauses and UDFs for validation without
    materializing the entire table to pandas. Better for large datasets.

    Example:
        from barbless.flink import FlinkUDFValidator

        validator = FlinkUDFValidator(
            table_env,
            database_profile='snowflake'
        )

        # Add validation column
        validated_table = validator.add_validation_column(source_table)

        # Split into valid/invalid
        valid = validated_table.filter("_barbless_valid = TRUE")
        invalid = validated_table.filter("_barbless_valid = FALSE")
    """

    def __init__(
        self,
        table_env: Any,
        database_profile: str | None = None,
    ) -> None:
        """
        Initialize UDF-based validator.

        Args:
            table_env: PyFlink TableEnvironment
            database_profile: Database profile for constraints
        """
        self.table_env = table_env
        self.database_profile = database_profile
        self._register_udfs()

    def _register_udfs(self) -> None:
        """Register Barbless validation UDFs in Flink."""
        try:
            from pyflink.table import DataTypes
            from pyflink.table.udf import udf
        except ImportError as e:
            raise ImportError("pyflink is required for FlinkUDFValidator") from e

        # UDF: Validate string length
        @udf(result_type=DataTypes.BOOLEAN())  # type: ignore[misc]
        def validate_string_length(value: str, max_length: int) -> bool:
            if value is None:
                return True
            return len(value) <= max_length

        # UDF: Validate forbidden characters
        @udf(result_type=DataTypes.BOOLEAN())  # type: ignore[misc]
        def validate_forbidden_chars(value: str, forbidden: str) -> bool:
            if value is None:
                return True
            # forbidden is comma-separated list of chars
            forbidden_chars = forbidden.split(",")
            return not any(char in value for char in forbidden_chars)

        # UDF: Validate numeric precision
        @udf(result_type=DataTypes.BOOLEAN())  # type: ignore[misc]
        def validate_numeric_precision(value: float, precision: int) -> bool:
            if value is None:
                return True
            # Count total digits
            value_str = str(abs(value)).replace(".", "")
            return len(value_str) <= precision

        # Register UDFs
        self.table_env.create_temporary_function(
            "barbless_validate_string_length", validate_string_length
        )
        self.table_env.create_temporary_function(
            "barbless_validate_forbidden_chars", validate_forbidden_chars
        )
        self.table_env.create_temporary_function(
            "barbless_validate_numeric_precision", validate_numeric_precision
        )

        logger.info("Registered Barbless validation UDFs")

    def add_validation_column(
        self,
        table: Any,
        schema: dict[str, type | dict[str, Any]],
    ) -> Any:
        """
        Add _barbless_valid boolean column to table.

        Args:
            table: PyFlink Table to validate
            schema: Schema with constraints

        Returns:
            Table with _barbless_valid column

        Example:
            validated = validator.add_validation_column(
                source_table,
                schema={'name': {'type': str, 'max_length': 255}}
            )
        """
        # Build validation expression
        validation_exprs: list[str] = []

        for column, spec in schema.items():
            if isinstance(spec, dict) and "type" in spec:
                col_type = spec["type"]

                # String validations
                if col_type is str:
                    if "max_length" in spec:
                        max_length = spec["max_length"]
                        validation_exprs.append(
                            f"barbless_validate_string_length({column}, {max_length})"
                        )

                    if "forbidden_chars" in spec:
                        forbidden = ",".join(spec["forbidden_chars"])
                        validation_exprs.append(
                            f"barbless_validate_forbidden_chars({column}, '{forbidden}')"
                        )

                # Numeric validations
                if col_type in (int, float) and "precision" in spec:
                    precision = spec["precision"]
                    validation_exprs.append(
                        f"barbless_validate_numeric_precision(CAST({column} AS DOUBLE), {precision})"
                    )

        # Combine all validations with AND
        if validation_exprs:
            combined_expr = " AND ".join(validation_exprs)
            validation_col = f"({combined_expr}) AS _barbless_valid"
        else:
            # No validations - all rows valid
            validation_col = "TRUE AS _barbless_valid"

        # Add validation column using select
        columns = table.get_schema().get_field_names()
        select_expr = ", ".join(columns) + f", {validation_col}"

        return table.select(select_expr)

    def validate(
        self,
        table: Any,
        schema: dict[str, type | dict[str, Any]],
    ) -> tuple[Any, Any]:
        """
        Validate table using UDFs and split into valid/invalid.

        Args:
            table: PyFlink Table to validate
            schema: Schema with constraints

        Returns:
            Tuple of (valid_table, invalid_table)
        """
        validated = self.add_validation_column(table, schema)

        valid_table = validated.filter("_barbless_valid = TRUE").drop_columns("_barbless_valid")
        invalid_table = validated.filter("_barbless_valid = FALSE").drop_columns("_barbless_valid")

        return valid_table, invalid_table


class FlinkQuarantineSink:
    """
    Base class for Flink-native quarantine sinks.

    Unlike S3QuarantineSink/SnowflakeQuarantineSink (which use boto3/hooks),
    these sinks use Flink's native connectors for distributed writes.
    """

    def write(self, table: Any, run_id: str) -> None:
        """
        Write quarantined table to sink.

        Args:
            table: Flink Table with invalid data
            run_id: Run identifier for tracking
        """
        raise NotImplementedError("Subclasses must implement write()")


class FlinkFilesystemSink(FlinkQuarantineSink):
    """
    Write quarantined data to filesystem using Flink connector.

    Supports local filesystem, S3, HDFS, etc. - any filesystem Flink supports.
    """

    def __init__(
        self,
        table_env: Any,
        path: str,
        format: str = "parquet",
    ) -> None:
        """
        Initialize filesystem sink.

        Args:
            table_env: PyFlink TableEnvironment
            path: Output path (e.g., 's3://bucket/quarantine/', '/tmp/quarantine/')
            format: Output format ('parquet', 'csv', 'json', 'orc')
        """
        self.table_env = table_env
        self.path = path
        self.format = format

    def write(self, table: Any, run_id: str) -> None:
        """
        Write table to filesystem.

        Creates a temporary sink and executes INSERT statement.
        """
        # Create unique sink name
        sink_name = f"quarantine_sink_{run_id.replace('-', '_')}"

        # Format path with run_id
        output_path = self.path.format(run_id=run_id)

        # Create sink DDL
        columns_ddl = self._build_columns_ddl(table)

        create_sink_sql = f"""
        CREATE TEMPORARY TABLE {sink_name} (
            {columns_ddl}
        ) WITH (
            'connector' = 'filesystem',
            'path' = '{output_path}',
            'format' = '{self.format}'
        )
        """

        self.table_env.execute_sql(create_sink_sql)

        # Insert data
        table.execute_insert(sink_name).wait()

        logger.info(f"Quarantined data written to {output_path} ({self.format})")

    def _build_columns_ddl(self, table: Any) -> str:
        """Build column DDL from table schema."""
        schema = table.get_schema()
        columns = []

        for field_name in schema.get_field_names():
            field_type = schema.get_field_data_type(field_name)
            # Convert to SQL type string
            type_str = str(field_type)
            columns.append(f"{field_name} {type_str}")

        return ",\n            ".join(columns)


class FlinkJDBCSink(FlinkQuarantineSink):
    """
    Write quarantined data to database using Flink JDBC connector.

    Supports any JDBC-compatible database (Postgres, MySQL, Snowflake, etc.).
    """

    def __init__(
        self,
        table_env: Any,
        jdbc_url: str,
        table_name: str,
        username: str | None = None,
        password: str | None = None,
    ) -> None:
        """
        Initialize JDBC sink.

        Args:
            table_env: PyFlink TableEnvironment
            jdbc_url: JDBC connection URL
            table_name: Target table name
            username: Optional database username
            password: Optional database password
        """
        self.table_env = table_env
        self.jdbc_url = jdbc_url
        self.table_name = table_name
        self.username = username
        self.password = password

    def write(self, table: Any, run_id: str) -> None:
        """
        Write table to database via JDBC.

        Creates a temporary sink and executes INSERT statement.
        """
        # Create unique sink name
        sink_name = f"quarantine_jdbc_sink_{run_id.replace('-', '_')}"

        # Build columns DDL
        columns_ddl = self._build_columns_ddl(table)

        # Build JDBC options
        jdbc_options = [
            "'connector' = 'jdbc'",
            f"'url' = '{self.jdbc_url}'",
            f"'table-name' = '{self.table_name}'",
        ]

        if self.username:
            jdbc_options.append(f"'username' = '{self.username}'")
        if self.password:
            jdbc_options.append(f"'password' = '{self.password}'")

        jdbc_with = ",\n            ".join(jdbc_options)

        # Create sink DDL
        create_sink_sql = f"""
        CREATE TEMPORARY TABLE {sink_name} (
            {columns_ddl}
        ) WITH (
            {jdbc_with}
        )
        """

        self.table_env.execute_sql(create_sink_sql)

        # Insert data
        table.execute_insert(sink_name).wait()

        logger.info(f"Quarantined data written to JDBC table {self.table_name}")

    def _build_columns_ddl(self, table: Any) -> str:
        """Build column DDL from table schema."""
        schema = table.get_schema()
        columns = []

        for field_name in schema.get_field_names():
            field_type = schema.get_field_data_type(field_name)
            type_str = str(field_type)
            columns.append(f"{field_name} {type_str}")

        return ",\n            ".join(columns)


def validate_table(
    table: Any,
    table_env: Any,
    schema: str | dict[str, type | dict[str, Any]] = "auto",
    database_profile: str | None = None,
    use_udf: bool = False,
) -> tuple[Any, Any]:
    """
    Convenience function to validate a Flink Table.

    Args:
        table: PyFlink Table to validate
        table_env: PyFlink TableEnvironment
        schema: Schema definition or "auto" to infer
        database_profile: Database profile for constraints
        use_udf: If True, use UDF-based validation (faster for large datasets)

    Returns:
        Tuple of (valid_table, invalid_table)

    Example:
        from barbless.flink import validate_table

        # Pandas-based validation (default, easier)
        valid, invalid = validate_table(
            source_table,
            table_env,
            schema='auto',
            database_profile='snowflake'
        )

        # UDF-based validation (faster for large datasets)
        valid, invalid = validate_table(
            source_table,
            table_env,
            schema={'name': {'type': str, 'max_length': 255}},
            database_profile='snowflake',
            use_udf=True
        )
    """
    if use_udf:
        # UDF-based validation
        if schema == "auto":
            raise ValueError(
                "UDF-based validation requires explicit schema. "
                "Set schema to a dict or use use_udf=False."
            )

        validator = FlinkUDFValidator(table_env, database_profile)

        # Apply database profile if specified
        if database_profile:
            assert isinstance(schema, dict), "Schema must be dict for UDF validation"
            guard = PyFlinkGuard(
                table_env,
                schema=schema,
                database_profile=database_profile,
            )
            enhanced_schema = guard._apply_database_profile(schema)
        else:
            assert isinstance(schema, dict), "Schema must be dict for UDF validation"
            enhanced_schema = schema

        return validator.validate(table, enhanced_schema)
    else:
        # Pandas-based validation (default)
        guard = PyFlinkGuard(
            table_env,
            schema=schema,
            database_profile=database_profile,
        )
        return guard.validate(table)
