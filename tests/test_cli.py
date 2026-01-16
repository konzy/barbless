"""
Tests for Barbless CLI commands.

Tests cover:
- Schema validation
- Schema diff
- Schema inspect
- Quarantine inspect
- Init command
"""

from pathlib import Path

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from barbless.cli import app

runner = CliRunner()


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def temp_dir(tmp_path: Path) -> Path:
    """Create a temporary directory for tests."""
    return tmp_path


@pytest.fixture
def sample_schema(temp_dir: Path) -> Path:
    """Create a sample schema YAML file."""
    schema_file = temp_dir / "test_schema.yaml"
    schema_data = {
        "user_id": "int",
        "email": "str",
        "created_at": "str",
    }
    with open(schema_file, "w") as f:
        yaml.dump(schema_data, f)
    return schema_file


@pytest.fixture
def sample_schema_enhanced(temp_dir: Path) -> Path:
    """Create a sample enhanced schema YAML file."""
    schema_file = temp_dir / "test_schema_enhanced.yaml"
    schema_data = {
        "user_id": {"type": "int", "nullable": False, "required": True},
        "email": {"type": "str", "nullable": False, "required": True},
        "phone": {"type": "str", "nullable": True, "required": False},
    }
    with open(schema_file, "w") as f:
        yaml.dump(schema_data, f)
    return schema_file


@pytest.fixture
def sample_csv(temp_dir: Path) -> Path:
    """Create a sample CSV file."""
    csv_file = temp_dir / "test_data.csv"
    df = pd.DataFrame(
        {
            "user_id": [1, 2, 3],
            "email": ["alice@example.com", "bob@example.com", "charlie@example.com"],
            "name": ["Alice", "Bob", "Charlie"],
        }
    )
    df.to_csv(csv_file, index=False)
    return csv_file


@pytest.fixture
def sample_parquet(temp_dir: Path) -> Path:
    """Create a sample Parquet file."""
    parquet_file = temp_dir / "test_data.parquet"
    df = pd.DataFrame(
        {
            "user_id": [1, 2, 3],
            "email": ["alice@example.com", "bob@example.com", "charlie@example.com"],
            "score": [95.5, 87.3, 92.1],
        }
    )
    df.to_parquet(parquet_file)
    return parquet_file


# ============================================================================
# Version Command Tests
# ============================================================================


def test_version_command():
    """Test version command shows version."""
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "Barbless" in result.stdout
    assert "0.1.0" in result.stdout


# ============================================================================
# Schema Validate Tests
# ============================================================================


def test_schema_validate_valid_schema(sample_schema: Path):
    """Test validating a valid simple schema."""
    result = runner.invoke(app, ["schema", "validate", str(sample_schema)])
    assert result.exit_code == 0
    assert "✓ Schema is valid" in result.stdout
    assert "3 columns defined" in result.stdout


def test_schema_validate_enhanced_schema(sample_schema_enhanced: Path):
    """Test validating a valid enhanced schema."""
    result = runner.invoke(app, ["schema", "validate", str(sample_schema_enhanced)])
    assert result.exit_code == 0
    assert "✓ Schema is valid" in result.stdout


def test_schema_validate_invalid_type(temp_dir: Path):
    """Test validation fails for unsupported types."""
    schema_file = temp_dir / "invalid_schema.yaml"
    schema_data = {
        "user_id": "int",
        "data": "bytes",  # Unsupported type
    }
    with open(schema_file, "w") as f:
        yaml.dump(schema_data, f)

    result = runner.invoke(app, ["schema", "validate", str(schema_file)])
    assert result.exit_code == 1
    assert "Unsupported type" in result.stdout


def test_schema_validate_invalid_yaml(temp_dir: Path):
    """Test validation fails for invalid YAML."""
    schema_file = temp_dir / "invalid.yaml"
    schema_file.write_text("user_id: int\n  invalid indentation: str")

    result = runner.invoke(app, ["schema", "validate", str(schema_file)])
    assert result.exit_code == 1
    assert "YAML syntax error" in result.stdout


def test_schema_validate_warning_unusual_constraints(temp_dir: Path):
    """Test validation warns for unusual constraint combinations."""
    schema_file = temp_dir / "unusual_schema.yaml"
    schema_data = {
        "user_id": {"type": "int", "nullable": False, "required": False},  # Unusual
    }
    with open(schema_file, "w") as f:
        yaml.dump(schema_data, f)

    result = runner.invoke(app, ["schema", "validate", str(schema_file)])
    assert result.exit_code == 0
    assert "⚠️" in result.stdout
    assert "unusual" in result.stdout.lower()


# ============================================================================
# Schema Diff Tests
# ============================================================================


def test_schema_diff_identical_schemas(sample_schema: Path, temp_dir: Path):
    """Test diff shows no differences for identical schemas."""
    # Copy schema to create identical second schema
    schema2 = temp_dir / "test_schema2.yaml"
    schema2.write_text(sample_schema.read_text())

    result = runner.invoke(app, ["schema", "diff", str(sample_schema), str(schema2)])
    assert result.exit_code == 0
    assert "✓ Schemas are identical" in result.stdout


def test_schema_diff_added_columns(sample_schema: Path, temp_dir: Path):
    """Test diff detects added columns."""
    # Create schema with additional column
    schema2 = temp_dir / "test_schema2.yaml"
    schema_data = {
        "user_id": "int",
        "email": "str",
        "created_at": "str",
        "updated_at": "str",  # Added
    }
    with open(schema2, "w") as f:
        yaml.dump(schema_data, f)

    result = runner.invoke(app, ["schema", "diff", str(sample_schema), str(schema2)])
    assert result.exit_code == 0
    assert "➕ Added columns" in result.stdout
    assert "updated_at" in result.stdout


def test_schema_diff_removed_columns(sample_schema: Path, temp_dir: Path):
    """Test diff detects removed columns."""
    # Create schema with fewer columns
    schema2 = temp_dir / "test_schema2.yaml"
    schema_data = {
        "user_id": "int",
        "email": "str",
        # created_at removed
    }
    with open(schema2, "w") as f:
        yaml.dump(schema_data, f)

    result = runner.invoke(app, ["schema", "diff", str(sample_schema), str(schema2)])
    assert result.exit_code == 0
    assert "➖ Removed columns" in result.stdout
    assert "created_at" in result.stdout


def test_schema_diff_type_changes(sample_schema: Path, temp_dir: Path):
    """Test diff detects type changes."""
    # Create schema with changed type
    schema2 = temp_dir / "test_schema2.yaml"
    schema_data = {
        "user_id": "str",  # Changed from int
        "email": "str",
        "created_at": "str",
    }
    with open(schema2, "w") as f:
        yaml.dump(schema_data, f)

    result = runner.invoke(app, ["schema", "diff", str(sample_schema), str(schema2)])
    assert result.exit_code == 0
    assert "🔄 Changed columns" in result.stdout
    assert "user_id" in result.stdout
    assert "type:" in result.stdout


def test_schema_diff_constraint_changes(sample_schema_enhanced: Path, temp_dir: Path):
    """Test diff detects constraint changes."""
    # Create schema with changed constraints
    schema2 = temp_dir / "test_schema2.yaml"
    schema_data = {
        "user_id": {"type": "int", "nullable": False, "required": True},
        "email": {"type": "str", "nullable": True, "required": True},  # Changed nullable
        "phone": {"type": "str", "nullable": True, "required": False},
    }
    with open(schema2, "w") as f:
        yaml.dump(schema_data, f)

    result = runner.invoke(app, ["schema", "diff", str(sample_schema_enhanced), str(schema2)])
    assert result.exit_code == 0
    assert "🔄 Changed columns" in result.stdout
    assert "email" in result.stdout
    assert "nullable:" in result.stdout


# ============================================================================
# Schema Inspect Tests
# ============================================================================


def test_schema_inspect_csv(sample_csv: Path):
    """Test inferring schema from CSV file."""
    result = runner.invoke(app, ["schema", "inspect", str(sample_csv)])
    assert result.exit_code == 0
    assert "user_id: int" in result.stdout
    assert "email: str" in result.stdout
    assert "name: str" in result.stdout


def test_schema_inspect_parquet(sample_parquet: Path):
    """Test inferring schema from Parquet file."""
    result = runner.invoke(app, ["schema", "inspect", str(sample_parquet)])
    assert result.exit_code == 0
    assert "user_id: int" in result.stdout
    assert "email: str" in result.stdout
    assert "score: float" in result.stdout


def test_schema_inspect_json_format(sample_csv: Path):
    """Test inferring schema with JSON output format."""
    result = runner.invoke(app, ["schema", "inspect", str(sample_csv), "--format", "json"])
    assert result.exit_code == 0
    # Output should be valid JSON
    import json

    output_lines = result.stdout.split("\n")
    # Find JSON output (skip header lines)
    json_start = None
    for i, line in enumerate(output_lines):
        if line.strip().startswith("{"):
            json_start = i
            break
    assert json_start is not None
    json_output = "\n".join(output_lines[json_start:])
    schema = json.loads(json_output)
    assert "user_id" in schema
    assert schema["user_id"] == "int"


def test_schema_inspect_table_format(sample_csv: Path):
    """Test inferring schema with table output format."""
    result = runner.invoke(app, ["schema", "inspect", str(sample_csv), "--format", "table"])
    assert result.exit_code == 0
    assert "Inferred Schema" in result.stdout
    assert "user_id" in result.stdout
    assert "int" in result.stdout


def test_schema_inspect_output_to_file(sample_csv: Path, temp_dir: Path):
    """Test writing inferred schema to file."""
    output_file = temp_dir / "inferred_schema.yaml"
    result = runner.invoke(
        app, ["schema", "inspect", str(sample_csv), "--output", str(output_file)]
    )
    assert result.exit_code == 0
    assert output_file.exists()

    # Verify output file
    with open(output_file) as f:
        schema = yaml.safe_load(f)
    assert "user_id" in schema
    assert schema["user_id"] == "int"


def test_schema_inspect_unsupported_format(temp_dir: Path):
    """Test error for unsupported file format."""
    unsupported_file = temp_dir / "data.txt"
    unsupported_file.write_text("some data")

    result = runner.invoke(app, ["schema", "inspect", str(unsupported_file)])
    assert result.exit_code == 1
    assert "Unsupported file format" in result.stdout


# ============================================================================
# Quarantine Inspect Tests
# ============================================================================


def test_quarantine_inspect_local_no_files(temp_dir: Path):
    """Test quarantine inspect with no quarantine files."""
    quarantine_dir = temp_dir / "quarantine"
    quarantine_dir.mkdir()

    result = runner.invoke(app, ["quarantine", "inspect", f"local://{quarantine_dir}"])
    assert result.exit_code == 0
    assert "No .parquet files found" in result.stdout


def test_quarantine_inspect_local_with_data(temp_dir: Path):
    """Test quarantine inspect with local parquet files."""
    quarantine_dir = temp_dir / "quarantine"
    quarantine_dir.mkdir()

    # Create quarantine data
    df = pd.DataFrame(
        {
            "user_id": ["invalid", "99999"],
            "email": ["not-an-email", "missing@domain"],
            "_barbless_run_id": ["test_run_1", "test_run_1"],
        }
    )
    df.to_parquet(quarantine_dir / "quarantine_001.parquet")

    result = runner.invoke(app, ["quarantine", "inspect", f"local://{quarantine_dir}"])
    assert result.exit_code == 0
    assert "Found 2 quarantined rows" in result.stdout
    assert "user_id" in result.stdout


def test_quarantine_inspect_limit(temp_dir: Path):
    """Test quarantine inspect with row limit."""
    quarantine_dir = temp_dir / "quarantine"
    quarantine_dir.mkdir()

    # Create quarantine data with 5 rows
    df = pd.DataFrame(
        {
            "col1": ["a", "b", "c", "d", "e"],
            "col2": [1, 2, 3, 4, 5],
        }
    )
    df.to_parquet(quarantine_dir / "quarantine.parquet")

    result = runner.invoke(
        app, ["quarantine", "inspect", f"local://{quarantine_dir}", "--limit", "3"]
    )
    assert result.exit_code == 0
    assert "Found 5 quarantined rows" in result.stdout
    assert "Showing first 3 rows" in result.stdout


def test_quarantine_inspect_export(temp_dir: Path):
    """Test exporting quarantine data to CSV."""
    quarantine_dir = temp_dir / "quarantine"
    quarantine_dir.mkdir()

    # Create quarantine data
    df = pd.DataFrame({"col1": ["a", "b"], "col2": [1, 2]})
    df.to_parquet(quarantine_dir / "quarantine.parquet")

    export_file = temp_dir / "exported.csv"
    result = runner.invoke(
        app,
        [
            "quarantine",
            "inspect",
            f"local://{quarantine_dir}",
            "--export",
            str(export_file),
        ],
    )
    assert result.exit_code == 0
    assert export_file.exists()

    # Verify exported data
    exported_df = pd.read_csv(export_file)
    assert len(exported_df) == 2
    assert "col1" in exported_df.columns


# ============================================================================
# Init Command Tests
# ============================================================================


def test_init_command(temp_dir: Path):
    """Test init command creates necessary files."""
    result = runner.invoke(app, ["init", str(temp_dir)])
    assert result.exit_code == 0
    assert "✓ Barbless project initialized!" in result.stdout

    # Verify created files
    assert (temp_dir / "schemas").exists()
    assert (temp_dir / "schemas" / "example_v1.yaml").exists()
    assert (temp_dir / "example_dag.py").exists()
    assert (temp_dir / ".gitignore").exists()


def test_init_command_skip_existing_files(temp_dir: Path):
    """Test init command skips existing files."""
    # Create existing schema file
    schemas_dir = temp_dir / "schemas"
    schemas_dir.mkdir()
    existing_schema = schemas_dir / "example_v1.yaml"
    existing_schema.write_text("existing content")

    result = runner.invoke(app, ["init", str(temp_dir)])
    assert result.exit_code == 0
    assert "Skipped" in result.stdout

    # Verify existing file not overwritten
    assert existing_schema.read_text() == "existing content"


def test_init_command_force_overwrite(temp_dir: Path):
    """Test init command with --force overwrites existing files."""
    # Create existing schema file
    schemas_dir = temp_dir / "schemas"
    schemas_dir.mkdir()
    existing_schema = schemas_dir / "example_v1.yaml"
    existing_schema.write_text("old content")

    result = runner.invoke(app, ["init", str(temp_dir), "--force"])
    assert result.exit_code == 0
    assert "✓ Created" in result.stdout

    # Verify file was overwritten
    assert existing_schema.read_text() != "old content"
    assert "Example Barbless schema file" in existing_schema.read_text()


# ============================================================================
# Help Text Tests
# ============================================================================


def test_main_help():
    """Test main help text displays correctly."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Production data quarantine for Airflow" in result.stdout
    assert "schema" in result.stdout
    assert "quarantine" in result.stdout


def test_schema_help():
    """Test schema subcommand help."""
    result = runner.invoke(app, ["schema", "--help"])
    assert result.exit_code == 0
    assert "validate" in result.stdout
    assert "diff" in result.stdout
    assert "inspect" in result.stdout


def test_quarantine_help():
    """Test quarantine subcommand help."""
    result = runner.invoke(app, ["quarantine", "--help"])
    assert result.exit_code == 0
    assert "inspect" in result.stdout
