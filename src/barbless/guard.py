"""
Main guard decorator for quarantining bad data in production pipelines.
"""

import logging
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from functools import wraps
from typing import Any, TypeVar

from barbless.constraints import get_database_profile
from barbless.dataframe import detect_dataframe_type
from barbless.quarantine import parse_quarantine_destination
from barbless.schema import (
    SchemaInferrer,
    SchemaValidator,
    load_schema,
    save_schema,
)

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def guard(
    schema: str | dict[str, type | dict[str, Any]] = "auto",
    schema_path: str | None = None,
    on_drift: str = "warn",
    quarantine_to: str | None = None,
    database_profile: str | None = None,
    connection_id: str | None = None,
) -> Callable[[F], F]:
    """
    Decorator to guard Airflow tasks against bad data.

    Automatically infers schema from data, validates subsequent runs,
    and quarantines problematic rows.

    Args:
        schema: Schema definition or "auto" to infer from first run.
               Simple format: {"col": int}
               Enhanced format: {"col": {"type": int, "precision": 38, "scale": 2}}
        schema_path: Path to store/load schema (S3 or local)
        on_drift: How to handle schema drift ("warn", "quarantine", "fail")
        quarantine_to: Destination for quarantined data (e.g., "s3://bucket/path" or
                      "snowflake://DATABASE.SCHEMA.TABLE")
        database_profile: Database profile to apply ("snowflake", "bigquery", "redshift").
                         Automatically adds database-specific constraints to schema.
        connection_id: Airflow connection ID for database sinks (e.g., Snowflake).
                      Defaults to None, which uses sink-specific defaults
                      (e.g., "snowflake_default" for Snowflake).

    Returns:
        Decorated function that validates and quarantines data

    Example:
        @barbless.guard(
            schema='auto',
            database_profile='snowflake',
            quarantine_to='s3://quarantine/orders/{run_id}/',
            connection_id='snowflake_prod'
        )
        @task
        def load_orders(data):
            # Bad rows automatically quarantined with Snowflake constraints
            return data
    """

    def decorator(func: F) -> F:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Execute the wrapped function to get data
            result = func(*args, **kwargs)

            # If quarantine_to is not specified, just pass through
            # (guard is in "monitoring only" mode)
            if quarantine_to is None:
                logger.debug("No quarantine destination specified, passing through")
                return result

            # Extract data from result
            # Support any DataFrame library (pandas, polars, pyarrow) or dict
            if isinstance(result, dict):
                data = result
            else:
                # Try to detect if this is a supported dataframe
                try:
                    _df_type = detect_dataframe_type(result)
                    data = result
                except ValueError:
                    # Not a supported dataframe type
                    logger.warning(
                        f"Guard decorator expected DataFrame (pandas/polars/pyarrow) or dict, "
                        f"got {type(result)}. Skipping validation."
                    )
                    return result

            # Determine run_id (try to get from Airflow context, fallback to timestamp)
            run_id = _get_run_id(kwargs)

            # Load or infer schema
            current_schema: dict[str, type | dict[str, Any]]
            if schema == "auto":
                # Try to load existing schema
                if schema_path:
                    resolved_path = _resolve_schema_path(schema_path)
                    try:
                        loaded_schema = load_schema(resolved_path)
                        logger.info(f"Loaded schema from {resolved_path}")
                        # Apply database profile constraints if specified
                        if database_profile:
                            current_schema = _apply_database_profile(
                                loaded_schema, database_profile
                            )
                            logger.info(f"Applied {database_profile} database profile constraints")
                        else:
                            # Cast simple schema to union type for consistency
                            current_schema = dict(loaded_schema)
                    except FileNotFoundError:
                        # First run - infer schema
                        logger.info("No existing schema found, inferring from data")
                        inferrer = SchemaInferrer()
                        inferred_schema = inferrer.infer(data)

                        # Apply database profile constraints if specified
                        if database_profile:
                            current_schema = _apply_database_profile(
                                inferred_schema, database_profile
                            )
                            logger.info(f"Applied {database_profile} database profile constraints")
                        else:
                            current_schema = dict(inferred_schema)

                        # Save only simple schema (enhanced schema is ephemeral)
                        save_schema(inferred_schema, resolved_path)
                        logger.info(f"Saved inferred schema to {resolved_path}")
                        # On first run, don't quarantine anything - just learn
                        return result
                else:
                    # Auto mode without schema_path - infer every time
                    logger.warning(
                        "schema='auto' without schema_path - inferring schema "
                        "but not persisting (validation disabled)"
                    )
                    return result
            else:
                # Explicit schema provided (must be dict at this point)
                assert isinstance(schema, dict), "Schema must be 'auto' or dict"

                # Apply database profile constraints to explicit schema if specified
                if database_profile:
                    current_schema = _apply_database_profile(schema, database_profile)
                    logger.info(f"Applied {database_profile} database profile constraints")
                else:
                    current_schema = schema

            # Validate data
            validator = SchemaValidator(current_schema)
            valid_data, invalid_data = validator.validate(data)

            # Handle invalid data
            if len(invalid_data) > 0:
                # Get data length for logging
                data_len = 1 if isinstance(data, dict) else len(data)
                logger.warning(f"Found {len(invalid_data)} invalid rows out of {data_len} total")

                # Quarantine invalid rows
                sink = parse_quarantine_destination(quarantine_to, connection_id=connection_id)
                sink.write(invalid_data, run_id)

                # Handle schema drift based on on_drift setting
                # Check if this is column-level drift vs data-level issues
                # Get columns from data (handles both DataFrame and dict)
                if isinstance(data, dict):
                    data_columns = set(data.keys())
                else:
                    # Use adapter to get columns for any DataFrame type
                    from barbless.dataframe import adapt_dataframe

                    data_adapter = adapt_dataframe(data)
                    data_columns = set(data_adapter.get_columns())

                schema_columns = set(current_schema.keys())

                if data_columns != schema_columns:
                    # Schema drift detected
                    logger.warning(
                        f"Schema drift detected. "
                        f"Missing columns: {schema_columns - data_columns}, "
                        f"Extra columns: {data_columns - schema_columns}"
                    )

                    if on_drift == "fail":
                        raise ValueError(
                            "Schema drift detected. Set on_drift='warn' or "
                            "'quarantine' to continue."
                        )
                    elif on_drift == "warn":
                        # Log warning but continue
                        logger.warning("Continuing despite schema drift (on_drift='warn')")
                    # For 'quarantine' mode, data is already quarantined above

            # Return only valid data
            # Type preservation: validator returns same type as input
            return valid_data

        return wrapper  # type: ignore[return-value]

    return decorator


def _get_run_id(kwargs: dict[str, Any]) -> str:
    """
    Extract run_id from Airflow context or generate one.

    Args:
        kwargs: Function kwargs that may contain Airflow context

    Returns:
        Run ID string
    """
    # Try to get from Airflow task instance context
    if "ti" in kwargs:
        ti = kwargs["ti"]
        if hasattr(ti, "run_id"):
            return str(ti.run_id)

    # Fallback to timestamp
    return datetime.now(UTC).strftime("%Y%m%d_%H%M%S")


def _resolve_schema_path(path: str) -> str:
    """
    Resolve schema path with date placeholder.

    Args:
        path: Path string, may contain {date} placeholder

    Returns:
        Resolved path string (S3 or local)
    """
    # Replace {date} with current date
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    resolved = path.format(date=today)
    return resolved


def _apply_database_profile(
    schema: Mapping[str, type | dict[str, Any]], database_profile: str
) -> dict[str, type | dict[str, Any]]:
    """
    Apply database-specific constraints to a schema.

    Converts simple schema format to enhanced format with database-specific constraints.

    Args:
        schema: Schema to enhance (simple or enhanced format)
        database_profile: Database profile name ("snowflake", "bigquery", "redshift")

    Returns:
        Enhanced schema with database constraints applied

    Example:
        Input: {"amount": int, "name": str}
        Output: {
            "amount": {"type": int, "precision": 38, "scale": 37},
            "name": {"type": str, "max_length": 16777216, "forbidden_chars": [...]}
        }
    """
    profile = get_database_profile(database_profile)
    enhanced_schema: dict[str, type | dict[str, Any]] = {}

    for column, spec in schema.items():
        # Extract the column type (either from simple or enhanced format)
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

        # Build enhanced spec with database constraints
        enhanced_spec: dict[str, Any] = {"type": col_type}

        # Apply database-specific constraints based on type
        if col_type in (int, float):
            # Numeric constraints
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
            # String constraints
            string_constraints = profile.get_string_constraints()
            if string_constraints.max_length is not None:
                enhanced_spec["max_length"] = string_constraints.max_length
            if string_constraints.forbidden_chars is not None:
                enhanced_spec["forbidden_chars"] = string_constraints.forbidden_chars

        # Merge with existing constraints (user-specified constraints take precedence)
        enhanced_spec.update(existing_constraints)

        enhanced_schema[column] = enhanced_spec

    return enhanced_schema
