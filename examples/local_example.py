"""
Local Barbless Example - Development-Friendly

This example demonstrates Barbless usage with local file quarantine.
Perfect for development, testing, and CI/CD without cloud dependencies.

No AWS credentials needed - everything runs locally!
"""

import shutil
import tempfile
from pathlib import Path

import pandas as pd

import barbless


def local_file_quarantine_example():
    """Basic example using local file system for quarantine."""

    print("=" * 60)
    print("Local File Quarantine Example")
    print("=" * 60)

    # Create a temporary directory for this example
    temp_dir = Path(tempfile.mkdtemp(prefix="barbless_example_"))
    quarantine_dir = temp_dir / "quarantine"

    print(f"\n📁 Quarantine directory: {quarantine_dir}")

    # Define schema
    schema = {
        "transaction_id": int,
        "amount": float,
        "currency": str,
        "status": str,
    }

    # Use file:// protocol for local quarantine
    @barbless.guard(
        schema=schema,
        quarantine_to=f"file://{quarantine_dir}/{{run_id}}/",
    )
    def process_transactions(data):
        """Process transactions with local quarantine."""
        print(f"\n✓ Processing {len(data)} transactions...")
        return data

    # Sample data with invalid rows
    data = pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4, 5],
            "amount": [100.50, "invalid", 300.75, 400.00, 500.25],  # Row 2 invalid
            "currency": ["USD", "EUR", "GBP", "USD", "EUR"],
            "status": ["completed", "pending", "completed", "failed", "completed"],
        }
    )

    print(f"\nInput data ({len(data)} rows):")
    print(data)

    try:
        # Process data
        result = process_transactions(data)

        print(f"\n✓ Valid data ({len(result)} rows):")
        print(result)

        # Check quarantine directory
        if quarantine_dir.exists():
            quarantine_files = list(quarantine_dir.rglob("*.parquet"))
            if quarantine_files:
                print("\n📦 Quarantined data written to:")
                for f in quarantine_files:
                    print(f"   → {f}")
                    # Read and display quarantined data
                    quarantined = pd.read_parquet(f)
                    print(f"\n   Quarantined rows ({len(quarantined)}):")
                    print(quarantined)
            else:
                print("\n✓ No data quarantined - all rows valid!")
        else:
            print("\n✓ No quarantine directory created - all rows valid!")

        return True, temp_dir

    except Exception as e:
        print(f"\n✗ Error: {e}")
        return False, temp_dir


def local_nullable_required_example():
    """Example demonstrating nullable and required field validation."""

    print("\n" + "=" * 60)
    print("Nullable and Required Fields Example")
    print("=" * 60)

    # Create temp directory
    temp_dir = Path(tempfile.mkdtemp(prefix="barbless_nullable_"))
    quarantine_dir = temp_dir / "quarantine"

    print(f"\n📁 Quarantine directory: {quarantine_dir}")

    # Schema with nullable and required constraints
    schema = {
        "user_id": {"type": int, "nullable": False, "required": True},  # Must exist, cannot be null
        "email": {"type": str, "nullable": False, "required": True},  # Must exist, cannot be null
        "phone": {"type": str, "nullable": True, "required": False},  # Optional, can be null
        "age": {"type": int, "nullable": True, "required": True},  # Must exist, but can be null
    }

    @barbless.guard(
        schema=schema,
        quarantine_to=f"file://{quarantine_dir}/nullable_test/",
    )
    def process_users(data):
        """Process users with nullable/required validation."""
        print(f"\n✓ Processing {len(data)} users...")
        return data

    # Sample data testing nullable/required combinations
    data = pd.DataFrame(
        {
            "user_id": [1, 2, None, 4],  # Row 3 has None in non-nullable field
            "email": [
                "a@test.com",
                "b@test.com",
                "c@test.com",
                None,
            ],  # Row 4 has None in non-nullable
            "phone": [None, "123-456", None, "789-012"],  # NULLs are OK (nullable=True)
            "age": [25, None, 30, 35],  # NULLs are OK (nullable=True)
        }
    )

    print(f"\nInput data ({len(data)} rows):")
    print(data)
    print("\nValidation rules:")
    print("  • user_id: Required, non-nullable")
    print("  • email: Required, non-nullable")
    print("  • phone: Optional, nullable")
    print("  • age: Required, nullable")

    try:
        result = process_users(data)

        print(f"\n✓ Valid data ({len(result)} rows):")
        print(result)

        # Check quarantined data
        quarantine_files = list(quarantine_dir.rglob("*.parquet"))
        if quarantine_files:
            print("\n⚠ Quarantined rows:")
            for f in quarantine_files:
                quarantined = pd.read_parquet(f)
                print(quarantined[["user_id", "email", "phone", "age"]])
                print("\n  → Reason: Rows 3 and 4 have NULL in non-nullable columns")

        return True, temp_dir

    except Exception as e:
        print(f"\n✗ Error: {e}")
        return False, temp_dir


def local_auto_schema_example():
    """Example with automatic schema inference and versioning."""

    print("\n" + "=" * 60)
    print("Auto Schema Inference Example")
    print("=" * 60)

    # Create temp directory for both quarantine and schema storage
    temp_dir = Path(tempfile.mkdtemp(prefix="barbless_auto_"))
    quarantine_dir = temp_dir / "quarantine"
    schema_dir = temp_dir / "schemas"
    schema_dir.mkdir(parents=True)

    print(f"\n📁 Quarantine directory: {quarantine_dir}")
    print(f"📁 Schema directory: {schema_dir}")

    # Use auto schema with local file storage
    @barbless.guard(
        schema="auto",
        schema_path=str(schema_dir / "products_schema.yaml"),
        quarantine_to=f"file://{quarantine_dir}/auto_schema/",
    )
    def process_products(data):
        """Process products with auto-inferred schema."""
        print(f"\n✓ Processing {len(data)} products...")
        return data

    # First run - schema will be inferred
    print("\n--- First Run (Schema Inference) ---")
    data_run1 = pd.DataFrame(
        {
            "product_id": [1, 2, 3],
            "name": ["Widget", "Gadget", "Doohickey"],
            "price": [19.99, 29.99, 39.99],
            "in_stock": [True, True, False],
        }
    )

    print(f"Input data ({len(data_run1)} rows):")
    print(data_run1)

    process_products(data_run1)
    print(f"\n✓ Schema inferred and saved to: {schema_dir / 'products_schema.yaml'}")

    # Read and display inferred schema
    schema_file = schema_dir / "products_schema.yaml"
    if schema_file.exists():
        with open(schema_file) as f:
            print("\nInferred schema:")
            print(f.read())

    # Second run - schema will be validated
    print("\n--- Second Run (Schema Validation) ---")
    data_run2 = pd.DataFrame(
        {
            "product_id": [4, 5, 6],
            "name": ["Thingamajig", "Whatsit", "Gizmo"],
            "price": [49.99, "invalid", 69.99],  # Row 2 has invalid price
            "in_stock": [True, False, True],
        }
    )

    print(f"Input data ({len(data_run2)} rows):")
    print(data_run2)

    result2 = process_products(data_run2)

    print(f"\n✓ Valid data ({len(result2)} rows):")
    print(result2)

    # Check quarantined data
    quarantine_files = list(quarantine_dir.rglob("*.parquet"))
    if quarantine_files:
        print("\n⚠ Quarantined data:")
        for f in quarantine_files:
            quarantined = pd.read_parquet(f)
            print(quarantined[["product_id", "name", "price", "in_stock"]])
            print("\n  → Reason: Row with invalid price type")

    return True, temp_dir


def main():
    """Run all local examples."""

    print("\n🚀 Starting Barbless Local Examples\n")
    print("✓ No AWS credentials needed - everything runs locally!\n")

    temp_dirs = []
    results = []

    # Run examples
    success1, dir1 = local_file_quarantine_example()
    temp_dirs.append(dir1)
    results.append(success1)

    success2, dir2 = local_nullable_required_example()
    temp_dirs.append(dir2)
    results.append(success2)

    success3, dir3 = local_auto_schema_example()
    temp_dirs.append(dir3)
    results.append(success3)

    # Summary
    print("\n" + "=" * 60)
    if all(results):
        print("✓ All examples completed successfully!")
    else:
        print("✗ Some examples failed")
    print("=" * 60)

    # Cleanup
    print("\n🧹 Cleaning up temporary directories...")
    for temp_dir in temp_dirs:
        if temp_dir and temp_dir.exists():
            shutil.rmtree(temp_dir)
            print(f"   ✓ Removed {temp_dir}")

    if all(results):
        print("\n✓ Local examples complete!")
        print("\nNext steps:")
        print("  1. Try simple_example.py for S3 quarantine")
        print("  2. See airflow_dag_basic.py for Airflow integration")
        print("  3. Check out advanced PyFlink examples")
        return 0
    else:
        print("\n✗ Some examples encountered errors")
        return 1


if __name__ == "__main__":
    exit(main())
