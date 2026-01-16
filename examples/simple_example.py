"""
Simple Barbless Example - Minimal "Hello World"

This example demonstrates the most basic usage of Barbless:
1. Define a schema
2. Apply the @guard decorator
3. Process data with automatic quarantine

For local testing without AWS, see local_example.py instead.
"""

import os

import pandas as pd

import barbless

# Configure quarantine destination (can override with env var)
QUARANTINE_BUCKET = os.getenv("QUARANTINE_BUCKET", "my-quarantine-bucket")
QUARANTINE_PATH = f"s3://{QUARANTINE_BUCKET}/simple/{{run_id}}/"


def simple_example():
    """Run a simple example with schema validation and S3 quarantine."""

    print("=" * 60)
    print("Barbless Simple Example")
    print("=" * 60)

    # Define a simple schema
    schema = {
        "user_id": int,
        "username": str,
        "age": int,
        "email": str,
    }

    # Create a function that returns data (simulates an ETL task)
    @barbless.guard(
        schema=schema,
        quarantine_to=QUARANTINE_PATH,
    )
    def process_users(data):
        """Process user data with validation."""
        print(f"\n✓ Processing {len(data)} rows...")
        return data

    # Sample data with some valid and invalid rows
    data = pd.DataFrame(
        {
            "user_id": [1, 2, 3, 4, 5],
            "username": ["alice", "bob", "charlie", "diana", "eve"],
            "age": [25, "invalid", 30, 35, 40],  # Row 2 has invalid age
            "email": [
                "alice@example.com",
                "bob@example.com",
                "charlie@example.com",
                "diana@example.com",
                "eve@example.com",
            ],
        }
    )

    print(f"\nInput data ({len(data)} rows):")
    print(data)

    # Process data - invalid rows will be quarantined
    try:
        result = process_users(data)

        print(f"\n✓ Valid data returned ({len(result)} rows):")
        print(result)

        if len(result) < len(data):
            quarantined_count = len(data) - len(result)
            print(f"\n⚠ {quarantined_count} row(s) quarantined to: {QUARANTINE_PATH}")
            print("  → Check S3 for quarantine details")
        else:
            print("\n✓ All rows passed validation!")

        return True

    except Exception as e:
        print(f"\n✗ Error: {e}")
        return False


def simple_example_with_database_profile():
    """Example using database profiles for cloud warehouse constraints."""

    print("\n" + "=" * 60)
    print("Example with Snowflake Database Profile")
    print("=" * 60)

    # Let Barbless infer schema and apply Snowflake constraints
    @barbless.guard(
        schema="auto",
        database_profile="snowflake",
        quarantine_to=QUARANTINE_PATH,
    )
    def process_orders(data):
        """Process orders with Snowflake-specific validation."""
        print(f"\n✓ Processing {len(data)} orders...")
        return data

    # Sample data with potential Snowflake issues
    data = pd.DataFrame(
        {
            "order_id": [1, 2, 3],
            "customer_name": [
                "John Doe",
                "Jane\x00Smith",  # NULL byte - will be quarantined
                "Bob Johnson",
            ],
            "amount": [100.50, 200.75, 300.25],
        }
    )

    print(f"\nInput data ({len(data)} rows):")
    print(data)

    try:
        # First run: establishes schema
        result = process_orders(data)

        print(f"\n✓ First run completed ({len(result)} rows)")
        print("  → Schema inferred and saved")

        # Second run: validates against schema
        result = process_orders(data)

        print(f"\n✓ Second run validated ({len(result)} rows)")
        if len(result) < len(data):
            print(f"  → {len(data) - len(result)} rows quarantined (NULL byte detected)")

        return True

    except Exception as e:
        print(f"\n✗ Error: {e}")
        return False


def main():
    """Run all simple examples."""

    print("\n🚀 Starting Barbless Simple Examples\n")

    # Note: These examples require AWS credentials and S3 access
    # For local testing without AWS, use local_example.py instead

    print("📝 Note: This example requires AWS credentials and S3 access.")
    print("   For local testing, use: python local_example.py\n")

    # Run basic example
    success1 = simple_example()

    # Run database profile example
    success2 = simple_example_with_database_profile()

    if success1 and success2:
        print("\n" + "=" * 60)
        print("✓ All examples completed successfully!")
        print("=" * 60)
        print("\nNext steps:")
        print("  1. Check your S3 bucket for quarantined data")
        print("  2. Try local_example.py for local-only testing")
        print("  3. See airflow_dag_basic.py for Airflow integration")
        return 0
    else:
        print("\n" + "=" * 60)
        print("✗ Some examples failed")
        print("=" * 60)
        print("\nTroubleshooting:")
        print("  - Ensure AWS credentials are configured")
        print("  - Create S3 bucket: aws s3 mb s3://my-quarantine-bucket")
        print("  - Or use local_example.py for local testing")
        return 1


if __name__ == "__main__":
    exit(main())
