"""
Barbless Airflow DAG Example - Basic Integration

This example demonstrates how to use Barbless with Apache Airflow:
1. Multiple tasks with data validation
2. Schema auto-inference and reuse
3. Quarantine to S3 or Snowflake
4. Proper Airflow context handling

To use this DAG:
1. Copy to your Airflow DAGs folder: cp airflow_dag_basic.py ~/airflow/dags/
2. Ensure barbless is installed in Airflow environment
3. Configure Airflow connections (if using Snowflake)
4. Trigger via UI or CLI: airflow dags trigger barbless_basic_example
"""

from datetime import UTC, datetime, timedelta

import pandas as pd

try:
    from airflow import DAG
    from airflow.decorators import task
except ImportError:
    print("Warning: Apache Airflow not installed. This example requires Airflow.")
    print("Install with: pip install apache-airflow")
    raise

import barbless

# DAG default arguments
default_args = {
    "owner": "data-engineering",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

# DAG definition
dag = DAG(
    "barbless_basic_example",
    default_args=default_args,
    description="Basic Barbless data validation example",
    schedule=timedelta(days=1),  # Changed from schedule_interval to schedule
    start_date=datetime(2024, 1, 1, tzinfo=UTC),
    catchup=False,
    tags=["barbless", "data-quality", "example"],
)


# Example 1: Simple validation with S3 quarantine
@task(dag=dag)
@barbless.guard(
    schema="auto",
    schema_path="s3://my-schemas-bucket/customer_schema.yaml",
    quarantine_to="s3://my-quarantine-bucket/customers/{run_id}/",
)
def extract_customers(**context):
    """
    Extract customer data with automatic schema validation.

    First run: Schema is inferred and saved to S3
    Subsequent runs: Data validated against stored schema
    Invalid rows quarantined to S3 automatically
    """
    # Simulate data extraction
    data = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4, 5],
            "name": ["Alice Johnson", "Bob Smith", "Charlie Brown", "Diana Prince", "Eve Adams"],
            "email": [
                "alice@example.com",
                "bob@example.com",
                "charlie@example.com",
                "diana@example.com",
                "eve@example.com",
            ],
            "signup_date": pd.date_range("2024-01-01", periods=5, freq="D"),
        }
    )

    # Barbless automatically validates and quarantines invalid rows
    # Only valid data is returned
    return data


# Example 2: Validation with database profile (Snowflake)
@task(dag=dag)
@barbless.guard(
    schema="auto",
    database_profile="snowflake",
    schema_path="s3://my-schemas-bucket/orders_schema.yaml",
    quarantine_to="snowflake://ANALYTICS.QUARANTINE.ORDERS_INVALID",
    connection_id="snowflake_default",  # Airflow connection ID
)
def extract_orders(**context):
    """
    Extract orders with Snowflake-specific validation.

    - Applies Snowflake constraints (VARCHAR limits, forbidden characters, etc.)
    - Quarantines invalid data directly to Snowflake table
    - Uses Airflow connection for Snowflake credentials
    """
    # Simulate order extraction with potential data quality issues
    data = pd.DataFrame(
        {
            "order_id": [101, 102, 103, 104, 105],
            "customer_id": [1, 2, 3, 4, 5],
            "product_name": [
                "Widget A",
                "Gadget\x00B",  # NULL byte - will be quarantined
                "Doohickey C",
                "Thingamajig D",
                "Whatsit E",
            ],
            "amount": [29.99, 49.99, 19.99, 39.99, 59.99],
            "order_date": pd.date_range("2024-01-01", periods=5, freq="D"),
        }
    )

    return data


# Example 3: Transformation with nullable constraints
@task(dag=dag)
@barbless.guard(
    schema={
        "order_id": {"type": int, "nullable": False},
        "customer_id": {"type": int, "nullable": False},
        "total_amount": {"type": float, "nullable": False},
        "discount_amount": {"type": float, "nullable": True},  # Can be NULL
        "tax_amount": {"type": float, "nullable": True},  # Can be NULL
    },
    quarantine_to="s3://my-quarantine-bucket/orders_transformed/{run_id}/",
)
def transform_orders(orders_data, **context):
    """
    Transform orders with nullable field validation.

    - Requires order_id, customer_id, total_amount (non-nullable)
    - Allows NULL for discount_amount, tax_amount (optional)
    """
    # Simulate transformation
    transformed = orders_data.copy()
    transformed["total_amount"] = transformed["amount"]
    transformed["discount_amount"] = None  # Nullable field
    transformed["tax_amount"] = transformed["amount"] * 0.08

    # Select only schema columns
    transformed = transformed[
        ["order_id", "customer_id", "total_amount", "discount_amount", "tax_amount"]
    ]

    return transformed


# Example 4: Load with schema drift detection
@task(dag=dag)
@barbless.guard(
    schema="auto",
    schema_path="s3://my-schemas-bucket/final_orders_schema.yaml",
    on_drift="fail",  # Fail task if schema changes (strict mode)
    quarantine_to="s3://my-quarantine-bucket/final_orders/{run_id}/",
)
def load_orders(transformed_data, **context):
    """
    Load orders with strict schema enforcement.

    - on_drift='fail': Task fails if schema changes detected
    - Useful for production loads where schema stability is critical
    """
    # In real pipeline, this would load to data warehouse
    print(f"Loading {len(transformed_data)} orders to warehouse...")

    # Simulate load
    return {
        "status": "success",
        "rows_loaded": len(transformed_data),
        "timestamp": datetime.now(UTC),
    }


# Example 5: Parallel validation
@task(dag=dag)
@barbless.guard(
    schema={
        "product_id": int,
        "category": str,
        "price": float,
        "inventory_count": int,
    },
    quarantine_to="s3://my-quarantine-bucket/products/{run_id}/",
)
def extract_products(**context):
    """Extract products in parallel with orders."""
    data = pd.DataFrame(
        {
            "product_id": [1, 2, 3, 4, 5],
            "category": ["Electronics", "Books", "Clothing", "Home", "Sports"],
            "price": [99.99, 14.99, 29.99, 49.99, 39.99],
            "inventory_count": [50, 100, 75, 30, 45],
        }
    )
    return data


# Example 6: Aggregation task (no validation needed)
@task(dag=dag)
def generate_summary(customers, orders, products, load_result, **context):
    """
    Generate summary report from validated data.

    This task receives only valid data - invalid rows already quarantined.
    """
    summary = {
        "run_id": context["run_id"],
        "customers_processed": len(customers),
        "orders_processed": len(orders),
        "products_processed": len(products),
        "load_status": load_result["status"],
        "rows_loaded": load_result["rows_loaded"],
        "summary_timestamp": datetime.now(UTC).isoformat(),
    }

    print("=" * 60)
    print("Pipeline Summary:")
    print("=" * 60)
    for key, value in summary.items():
        print(f"{key:.<40} {value}")
    print("=" * 60)

    return summary


# Define task dependencies
with dag:
    # Extract tasks run in parallel
    customers = extract_customers()
    orders = extract_orders()
    products = extract_products()

    # Transform depends on extract
    transformed = transform_orders(orders)

    # Load depends on transform
    loaded = load_orders(transformed)

    # Summary depends on all tasks
    summary = generate_summary(customers, orders, products, loaded)


# For local testing without Airflow
if __name__ == "__main__":
    print("=" * 60)
    print("Barbless Airflow DAG Example")
    print("=" * 60)
    print("\nThis DAG demonstrates:")
    print("  ✓ Auto schema inference and storage")
    print("  ✓ Multiple quarantine destinations (S3, Snowflake)")
    print("  ✓ Database-specific validation (Snowflake)")
    print("  ✓ Nullable/required field constraints")
    print("  ✓ Schema drift detection (fail on drift)")
    print("  ✓ Parallel task execution")
    print("\nTo use this DAG:")
    print("  1. Copy to Airflow DAGs folder:")
    print("     cp airflow_dag_basic.py ~/airflow/dags/")
    print("  2. Configure Airflow connections (for Snowflake)")
    print("  3. Trigger via CLI:")
    print("     airflow dags trigger barbless_basic_example")
    print("  4. View in Airflow UI: http://localhost:8080")
    print("\nNote: This file is valid Python but requires Airflow to execute.")
    print("=" * 60)
