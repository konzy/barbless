"""
Barbless CLI - Command-line tools for schema management and quarantine inspection.

This module provides CLI commands for:
- Schema validation, comparison, and inspection
- Quarantine data inspection
- Project initialization

Usage:
    barbless schema validate <path>
    barbless schema diff <schema1> <schema2>
    barbless schema inspect <data_path>
    barbless quarantine inspect <destination> [--run-id RUN_ID]
    barbless init
"""

from __future__ import annotations

import json
from pathlib import Path

# Type checking imports
from typing import Annotated, Any

import pandas as pd
import typer
import yaml
from rich import box
from rich.console import Console
from rich.table import Table

from barbless.schema import SchemaInferrer

# Initialize Typer app
app = typer.Typer(
    name="barbless",
    help="Production data quarantine for Airflow - CLI tools for schema and quarantine management",
    add_completion=False,
)

# Create schema subcommand group
schema_app = typer.Typer(
    help="Schema management commands (validate, diff, inspect)",
    add_completion=False,
)
app.add_typer(schema_app, name="schema")

# Create quarantine subcommand group
quarantine_app = typer.Typer(
    help="Quarantine inspection commands",
    add_completion=False,
)
app.add_typer(quarantine_app, name="quarantine")

# Rich console for pretty output
console = Console()


# ============================================================================
# Version Command
# ============================================================================


@app.command()
def version() -> None:
    """Show Barbless version."""
    from barbless import __version__

    console.print(f"[bold cyan]Barbless[/bold cyan] version [green]{__version__}[/green]")


# ============================================================================
# Schema Commands
# ============================================================================


@schema_app.command(name="validate")
def schema_validate(
    path: Annotated[
        Path,
        typer.Argument(
            help="Path to schema YAML file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
) -> None:
    """
    Validate schema YAML syntax and check for unsupported types.

    Checks:
    - Valid YAML syntax
    - Supported Python types (str, int, float, bool)
    - Valid constraint combinations (nullable, required)
    - Proper schema format (simple or enhanced)

    Example:
        barbless schema validate schemas/users_v1.yaml
    """
    console.print(f"[bold]Validating schema:[/bold] {path}")

    try:
        # Load schema file
        with open(path) as f:
            schema_data = yaml.safe_load(f)

        if not isinstance(schema_data, dict):
            console.print("[red]❌ Schema must be a dictionary/mapping[/red]")
            raise typer.Exit(1)

        # Track issues
        issues: list[str] = []
        warnings: list[str] = []

        # Supported types
        supported_types = {str, int, float, bool, "str", "int", "float", "bool"}

        # Validate each column
        for col_name, col_spec in schema_data.items():
            # Check if simple format (type directly) or enhanced format (dict)
            if isinstance(col_spec, dict):
                # Enhanced format
                if "type" not in col_spec:
                    issues.append(f"Column '{col_name}': Missing 'type' key in enhanced format")
                    continue

                col_type = col_spec["type"]

                # Validate type
                if col_type not in supported_types:
                    issues.append(
                        f"Column '{col_name}': Unsupported type '{col_type}'. "
                        f"Supported: str, int, float, bool"
                    )

                # Validate nullable/required
                nullable = col_spec.get("nullable", True)
                required = col_spec.get("required", True)

                if not isinstance(nullable, bool):
                    issues.append(f"Column '{col_name}': 'nullable' must be boolean")
                if not isinstance(required, bool):
                    issues.append(f"Column '{col_name}': 'required' must be boolean")

                # Warn about required=False with nullable=False (unusual but valid)
                if not required and not nullable:
                    warnings.append(
                        f"Column '{col_name}': required=False but nullable=False is unusual. "
                        f"Optional columns are typically nullable."
                    )
            else:
                # Simple format - just type
                if col_spec not in supported_types:
                    issues.append(
                        f"Column '{col_name}': Unsupported type '{col_spec}'. "
                        f"Supported: str, int, float, bool"
                    )

        # Report results
        if issues:
            console.print(f"\n[red]❌ Found {len(issues)} issue(s):[/red]")
            for issue in issues:
                console.print(f"  - {issue}")
            raise typer.Exit(1)

        if warnings:
            console.print(f"\n[yellow]⚠️  Found {len(warnings)} warning(s):[/yellow]")
            for warning in warnings:
                console.print(f"  - {warning}")

        console.print(f"\n[green]✓ Schema is valid[/green] ({len(schema_data)} columns defined)")

    except yaml.YAMLError as e:
        console.print(f"[red]❌ YAML syntax error:[/red]\n{e}")
        raise typer.Exit(1) from e
    except Exception as e:
        console.print(f"[red]❌ Error validating schema:[/red] {e}")
        raise typer.Exit(1) from e


@schema_app.command(name="diff")
def schema_diff(
    schema1: Annotated[
        Path,
        typer.Argument(
            help="Path to first schema YAML file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    schema2: Annotated[
        Path,
        typer.Argument(
            help="Path to second schema YAML file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
) -> None:
    """
    Compare two schema versions and show differences.

    Shows:
    - Added columns (new in schema2)
    - Removed columns (present in schema1 but not schema2)
    - Type changes
    - Constraint changes (nullable, required)

    Example:
        barbless schema diff schemas/users_v1.yaml schemas/users_v2.yaml
    """
    console.print("[bold]Comparing schemas:[/bold]")
    console.print(f"  Schema 1: {schema1}")
    console.print(f"  Schema 2: {schema2}\n")

    try:
        # Load both schemas
        with open(schema1) as f:
            s1_data = yaml.safe_load(f)
        with open(schema2) as f:
            s2_data = yaml.safe_load(f)

        if not isinstance(s1_data, dict) or not isinstance(s2_data, dict):
            console.print("[red]❌ Both schemas must be dictionaries[/red]")
            raise typer.Exit(1)

        # Normalize schemas to enhanced format
        def normalize_schema(schema: dict[str, Any]) -> dict[str, dict[str, Any]]:
            normalized: dict[str, dict[str, Any]] = {}
            for col, spec in schema.items():
                if isinstance(spec, dict):
                    normalized[col] = spec
                else:
                    # Simple format - convert to enhanced
                    normalized[col] = {
                        "type": spec,
                        "nullable": True,
                        "required": True,
                    }
            return normalized

        s1 = normalize_schema(s1_data)
        s2 = normalize_schema(s2_data)

        # Find differences
        added = set(s2.keys()) - set(s1.keys())
        removed = set(s1.keys()) - set(s2.keys())
        common = set(s1.keys()) & set(s2.keys())

        # Check for changes in common columns
        changed: dict[str, dict[str, tuple[Any, Any]]] = {}
        for col in common:
            changes: dict[str, tuple[Any, Any]] = {}
            if s1[col].get("type") != s2[col].get("type"):
                changes["type"] = (s1[col].get("type"), s2[col].get("type"))
            if s1[col].get("nullable") != s2[col].get("nullable"):
                changes["nullable"] = (s1[col].get("nullable"), s2[col].get("nullable"))
            if s1[col].get("required") != s2[col].get("required"):
                changes["required"] = (s1[col].get("required"), s2[col].get("required"))
            if changes:
                changed[col] = changes

        # Display results
        has_differences = bool(added or removed or changed)

        if added:
            console.print("[green]➕ Added columns:[/green]")  # noqa: RUF001
            for col in sorted(added):
                spec = s2[col]
                console.print(
                    f"  • {col}: {spec.get('type')} "
                    f"(nullable={spec.get('nullable')}, required={spec.get('required')})"
                )
            console.print()

        if removed:
            console.print("[red]➖ Removed columns:[/red]")  # noqa: RUF001
            for col in sorted(removed):
                spec = s1[col]
                console.print(
                    f"  • {col}: {spec.get('type')} "
                    f"(nullable={spec.get('nullable')}, required={spec.get('required')})"
                )
            console.print()

        if changed:
            console.print("[yellow]🔄 Changed columns:[/yellow]")
            for col in sorted(changed.keys()):
                console.print(f"  • {col}:")
                for attr, (old, new) in changed[col].items():
                    console.print(f"    - {attr}: {old} → {new}")
            console.print()

        if not has_differences:
            console.print("[green]✓ Schemas are identical[/green]")
        else:
            total_changes = len(added) + len(removed) + len(changed)
            console.print(f"[bold]Summary:[/bold] {total_changes} difference(s) found")

    except yaml.YAMLError as e:
        console.print(f"[red]❌ YAML syntax error:[/red]\n{e}")
        raise typer.Exit(1) from e
    except Exception as e:
        console.print(f"[red]❌ Error comparing schemas:[/red] {e}")
        raise typer.Exit(1) from e


@schema_app.command(name="inspect")
def schema_inspect(
    data_path: Annotated[
        Path,
        typer.Argument(
            help="Path to data file (CSV, Parquet, or JSON)",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    format: Annotated[
        str | None,
        typer.Option(
            "--format",
            "-f",
            help="Output format: yaml (default), json, or table",
        ),
    ] = "yaml",
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Write schema to file instead of stdout",
        ),
    ] = None,
) -> None:
    """
    Infer schema from a data file.

    Supports:
    - CSV files (.csv)
    - Parquet files (.parquet, .pq)
    - JSON files (.json)

    Example:
        barbless schema inspect data/users.csv
        barbless schema inspect data/users.parquet --format json
        barbless schema inspect data/users.csv --output schemas/users.yaml
    """
    console.print(f"[bold]Inferring schema from:[/bold] {data_path}")

    try:
        # Load data based on file extension
        suffix = data_path.suffix.lower()

        if suffix == ".csv":
            df = pd.read_csv(data_path)
        elif suffix in [".parquet", ".pq"]:
            df = pd.read_parquet(data_path)
        elif suffix == ".json":
            df = pd.read_json(data_path)
        else:
            console.print(
                f"[red]❌ Unsupported file format: {suffix}[/red]\n"
                f"Supported: .csv, .parquet, .pq, .json"
            )
            raise typer.Exit(1)

        console.print(f"[dim]Loaded {len(df)} rows, {len(df.columns)} columns[/dim]\n")

        # Infer schema
        inferrer = SchemaInferrer()
        schema = inferrer.infer(df)

        # Format output
        if format == "yaml":
            # Convert type objects to strings for YAML serialization
            yaml_schema = {col: typ.__name__ for col, typ in schema.items()}
            output_str = yaml.dump(yaml_schema, default_flow_style=False, sort_keys=False)
        elif format == "json":
            json_schema = {col: typ.__name__ for col, typ in schema.items()}
            output_str = json.dumps(json_schema, indent=2)
        elif format == "table":
            # Create rich table
            table = Table(title="Inferred Schema", box=box.ROUNDED)
            table.add_column("Column", style="cyan")
            table.add_column("Type", style="green")
            for col, typ in schema.items():
                table.add_row(col, typ.__name__)
            console.print(table)
            output_str = ""  # No string output for table format
        else:
            console.print(f"[red]❌ Unknown format: {format}[/red]\nSupported: yaml, json, table")
            raise typer.Exit(1)

        # Write to file or stdout
        if output:
            output.write_text(output_str)
            console.print(f"[green]✓ Schema written to {output}[/green]")
        elif output_str:
            console.print(output_str, end="")

    except Exception as e:
        console.print(f"[red]❌ Error inspecting data:[/red] {e}")
        raise typer.Exit(1) from e


# ============================================================================
# Quarantine Commands
# ============================================================================


@quarantine_app.command(name="inspect")
def quarantine_inspect(
    destination: Annotated[
        str,
        typer.Argument(help="Quarantine destination (e.g., s3://bucket/prefix/, local://path/)"),
    ],
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", "-r", help="Filter by specific Airflow run_id"),
    ] = None,
    limit: Annotated[
        int,
        typer.Option("--limit", "-n", help="Limit number of rows to display"),
    ] = 100,
    export: Annotated[
        Path | None,
        typer.Option("--export", "-e", help="Export to CSV file"),
    ] = None,
) -> None:
    """
    View quarantined data from a destination.

    Supports:
    - S3: s3://bucket/prefix/
    - Local files: local://path/to/quarantine/

    Example:
        barbless quarantine inspect s3://my-bucket/quarantine/
        barbless quarantine inspect s3://my-bucket/quarantine/ --run-id dag_run_123
        barbless quarantine inspect local:///tmp/quarantine/ --export quarantine.csv
    """
    console.print(f"[bold]Inspecting quarantine:[/bold] {destination}")
    if run_id:
        console.print(f"[dim]Filtering by run_id: {run_id}[/dim]")

    try:
        # Parse destination
        if destination.startswith("s3://"):
            # S3 quarantine
            import boto3

            # Parse S3 path
            path_parts = destination[5:].split("/", 1)
            bucket = path_parts[0]
            prefix = path_parts[1] if len(path_parts) > 1 else ""

            # Add run_id to prefix if provided
            if run_id:
                prefix = f"{prefix.rstrip('/')}/{run_id}/"

            console.print(f"[dim]Reading from S3: s3://{bucket}/{prefix}[/dim]\n")

            # List and read parquet files
            s3 = boto3.client("s3")
            response = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)

            if "Contents" not in response:
                console.print("[yellow]⚠️  No quarantine files found[/yellow]")
                raise typer.Exit(0)

            # Read all parquet files
            dfs = []
            for obj in response["Contents"]:
                if obj["Key"].endswith(".parquet"):
                    # Read parquet from S3
                    import io

                    import pyarrow.parquet as pq

                    obj_data = s3.get_object(Bucket=bucket, Key=obj["Key"])
                    parquet_bytes = obj_data["Body"].read()
                    table = pq.read_table(io.BytesIO(parquet_bytes))
                    dfs.append(table.to_pandas())

            if not dfs:
                console.print("[yellow]⚠️  No .parquet files found in quarantine[/yellow]")
                raise typer.Exit(0)

            df = pd.concat(dfs, ignore_index=True)

        elif destination.startswith("local://"):
            # Local file quarantine
            local_path = Path(destination[8:])

            if run_id:
                local_path = local_path / run_id

            console.print(f"[dim]Reading from local: {local_path}[/dim]\n")

            if not local_path.exists():
                console.print(f"[yellow]⚠️  Path does not exist: {local_path}[/yellow]")
                raise typer.Exit(0)

            # Read all parquet files
            parquet_files = list(local_path.glob("*.parquet"))
            if not parquet_files:
                console.print(f"[yellow]⚠️  No .parquet files found in {local_path}[/yellow]")
                raise typer.Exit(0)

            dfs = [pd.read_parquet(f) for f in parquet_files]
            df = pd.concat(dfs, ignore_index=True)

        else:
            console.print(
                f"[red]❌ Unsupported destination format: {destination}[/red]\n"
                f"Supported: s3://bucket/prefix/, local://path/"
            )
            raise typer.Exit(1)

        # Limit rows
        total_rows = len(df)
        if len(df) > limit:
            df = df.head(limit)

        console.print(f"[bold]Found {total_rows} quarantined rows[/bold]")
        if total_rows > limit:
            console.print(f"[dim]Showing first {limit} rows[/dim]")
        console.print()

        # Display as table
        table = Table(box=box.ROUNDED, show_lines=True)

        # Add columns
        for col in df.columns:
            table.add_column(col, style="cyan", overflow="fold")

        # Add rows
        for _, row in df.iterrows():
            table.add_row(*[str(val) for val in row])

        console.print(table)

        # Export if requested
        if export:
            df_full = df if total_rows <= limit else pd.concat(dfs, ignore_index=True)
            df_full.to_csv(export, index=False)
            console.print(f"\n[green]✓ Exported {len(df_full)} rows to {export}[/green]")

    except typer.Exit:
        # Re-raise typer.Exit to preserve exit code
        raise
    except ImportError as e:
        console.print(
            f"[red]❌ Missing dependency:[/red] {e}\nInstall with: pip install barbless[cli]"
        )
        raise typer.Exit(1) from e
    except Exception as e:
        console.print(f"[red]❌ Error inspecting quarantine:[/red] {e}")
        raise typer.Exit(1) from e


# ============================================================================
# Init Command
# ============================================================================


@app.command()
def init(
    directory: Annotated[
        Path,
        typer.Argument(help="Directory to initialize (default: current directory)"),
    ] = Path("."),
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Overwrite existing files"),
    ] = False,
) -> None:
    """
    Initialize a Barbless project with example configuration.

    Creates:
    - schemas/ directory for schema files
    - Example DAG file
    - Example schema file
    - .gitignore entries

    Example:
        barbless init
        barbless init /path/to/project
        barbless init --force  # Overwrite existing files
    """
    console.print(f"[bold]Initializing Barbless project in:[/bold] {directory.absolute()}\n")

    try:
        # Create directory if it doesn't exist
        directory.mkdir(parents=True, exist_ok=True)

        # Create schemas directory
        schemas_dir = directory / "schemas"
        schemas_dir.mkdir(exist_ok=True)
        console.print(f"[green]✓[/green] Created {schemas_dir}/")

        # Create example schema file
        example_schema = schemas_dir / "example_v1.yaml"
        if not example_schema.exists() or force:
            schema_content = """# Example Barbless schema file
# Generated by: barbless init

# Simple format (type only, defaults: nullable=True, required=True)
user_id: int
email: str
created_at: str

# Enhanced format with nullable/required constraints
first_name:
  type: str
  nullable: false
  required: true

last_name:
  type: str
  nullable: false
  required: true

phone:
  type: str
  nullable: true
  required: false  # Optional column
"""
            example_schema.write_text(schema_content)
            console.print(f"[green]✓[/green] Created {example_schema}")
        else:
            console.print(f"[dim]→[/dim] Skipped {example_schema} (already exists)")

        # Create example DAG file
        example_dag = directory / "example_dag.py"
        if not example_dag.exists() or force:
            dag_content = '''"""
Example Barbless DAG - Generated by barbless init

This DAG demonstrates basic Barbless usage:
- Automatic schema inference
- S3 quarantine
- Schema validation
"""

from datetime import datetime
from airflow import DAG
from airflow.decorators import task
import pandas as pd
import barbless


# Default args for the DAG
default_args = {
    "owner": "data-team",
    "retries": 1,
}

with DAG(
    dag_id="barbless_example",
    default_args=default_args,
    description="Example DAG using Barbless for data quarantine",
    schedule_interval=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["barbless", "example"],
) as dag:

    @task
    @barbless.guard(
        schema="auto",  # Auto-infer schema
        schema_path="s3://YOUR-BUCKET/schemas/users_{date}.yaml",
        quarantine_to="s3://YOUR-BUCKET/quarantine/",
        on_drift="warn",
    )
    def extract_users() -> pd.DataFrame:
        """Extract user data with automatic schema validation."""
        # Simulate extracting data
        data = pd.DataFrame({
            "user_id": [1, 2, 3],
            "email": ["alice@example.com", "bob@example.com", "charlie@example.com"],
            "created_at": ["2024-01-01", "2024-01-02", "2024-01-03"],
        })
        return data

    @task
    def load_users(users: pd.DataFrame) -> None:
        """Load validated users (no bad data will reach here)."""
        print(f"Loading {len(users)} validated users to warehouse...")
        # Your load logic here

    # Define task dependencies
    users = extract_users()
    load_users(users)
'''
            example_dag.write_text(dag_content)
            console.print(f"[green]✓[/green] Created {example_dag}")
        else:
            console.print(f"[dim]→[/dim] Skipped {example_dag} (already exists)")

        # Create/update .gitignore
        gitignore = directory / ".gitignore"
        gitignore_content = """
# Barbless
quarantine/
*.parquet
schemas/*.yaml
"""
        if gitignore.exists() and not force:
            console.print(
                f"[dim]→[/dim] Skipped {gitignore} (already exists, use --force to append)"
            )
        else:
            if gitignore.exists():
                existing_content = gitignore.read_text()
                if "# Barbless" not in existing_content:
                    gitignore.write_text(existing_content + gitignore_content)
                    console.print(f"[green]✓[/green] Updated {gitignore}")
                else:
                    console.print(f"[dim]→[/dim] {gitignore} already contains Barbless entries")
            else:
                gitignore.write_text(gitignore_content.lstrip())
                console.print(f"[green]✓[/green] Created {gitignore}")

        # Success message
        console.print("\n[bold green]✓ Barbless project initialized![/bold green]\n")
        console.print("[bold]Next steps:[/bold]")
        console.print("  1. Review the example schema: [cyan]schemas/example_v1.yaml[/cyan]")
        console.print("  2. Customize the example DAG: [cyan]example_dag.py[/cyan]")
        console.print("  3. Update S3 bucket names in example_dag.py")
        console.print("  4. Run: [cyan]barbless schema validate schemas/example_v1.yaml[/cyan]")

    except Exception as e:
        console.print(f"[red]❌ Error initializing project:[/red] {e}")
        raise typer.Exit(1) from e


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    app()
