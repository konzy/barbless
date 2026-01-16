# Barbless

**Production data quarantine for Airflow.**

Catch bad data before it corrupts your warehouse - safely isolate problematic rows for inspection while letting clean data flow through.

> ⚠️ **Development Status**: Barbless is currently in active development and not yet published to PyPI. All core features are implemented and tested, but the API may change before the 1.0 release. See [Installation](#installation) for development setup.

## Overview

Like a barbless fishing hook catches fish safely for release, Barbless catches bad data safely in production pipelines before it corrupts downstream systems, quarantining it for inspection without harming the pipeline itself.

## Features

### Core Capabilities
- **Auto Schema Inference**: Automatically learn data schemas from your first successful run
- **Schema Versioning**: Track schema changes over time with timestamped versions
- **Drift Detection**: Detect when upstream data sources change their schema
- **Database-Specific Validation**: Catch DECIMAL precision, VARCHAR length, and special character issues before database load fails
- **Production-Ready Constraints**: Built-in validation profiles for Snowflake, BigQuery, and Redshift
- **Zero Config**: Works out of the box with sensible defaults
- **Single Decorator**: Drop into existing Airflow tasks with minimal code changes

### Multi-Library Support
- **Pandas** - Native support (core dependency)
- **Polars** - High-performance DataFrames
- **PyArrow** - Apache Arrow Tables
- **PyFlink** - Batch and streaming Table API (Airflow + standalone)

### Quarantine Destinations
- **S3** - Parquet files with run_id isolation
- **Snowflake** - VARCHAR tables for any data shape
- **BigQuery** - STRING tables with partitioning
- **Redshift** - VARCHAR(65535) tables
- **PostgreSQL/MySQL** - TEXT tables for RDBMS
- **Local Files** - For development and testing
- **DuckDB** - In-memory or file-based database

### Advanced Features
- **PyFlink Native Integration** - Use Barbless outside Airflow (notebooks, standalone jobs)
- **UDF-based Validation** - Distributed validation for large PyFlink datasets
- **Enhanced Schemas** - Constraints on precision, scale, length, forbidden chars, date ranges
- **Type Safety** - Full mypy strict mode compliance throughout codebase

## Installation

### Development Installation (Current)

Since Barbless is not yet published to PyPI, install from source:

```bash
# Clone the repository
git clone https://github.com/yourusername/barbless.git
cd barbless

# Install with uv (recommended)
uv sync

# Or with pip
pip install -e .
```

### Development with Optional Dependencies

```bash
# Install with all optional dataframe libraries
uv sync --extra all

# Or specific libraries
uv sync --extra polars
uv sync --extra pyflink
```

### Future PyPI Installation

Once published (coming soon), you'll be able to install with:

```bash
pip install barbless

# With optional dataframe libraries
pip install "barbless[polars]"
pip install "barbless[pyflink]"
pip install "barbless[all]"
```

**Supported DataFrame Libraries:**
- **pandas** (core dependency, always available)
- **polars** (optional) - High-performance DataFrame library
- **pyarrow** (core dependency) - Apache Arrow Tables
- **pyflink** (optional) - Apache Flink Table API (batch and streaming)

### CLI Tools (Optional)

Install CLI tools for schema management and quarantine inspection:

```bash
# Install CLI tools
uv sync --extra cli

# Or with pip
pip install "barbless[cli]"
```

**CLI Commands:**
- `barbless schema validate` - Validate schema YAML files
- `barbless schema diff` - Compare two schema versions
- `barbless schema inspect` - Infer schema from data files
- `barbless quarantine inspect` - View quarantined data
- `barbless init` - Initialize a new Barbless project

See [CLI Tools](#cli-tools) section for detailed usage.

## Quick Start

```python
import barbless
from airflow.decorators import task

@barbless.guard(
    schema='auto',
    quarantine_to='s3://my-bucket/quarantine/orders/{run_id}/'
)
@task
def load_orders(data):
    # Bad rows automatically quarantined to S3
    # Only clean data makes it to your warehouse
    return data
```

## Usage

### Auto Schema Inference

On first run, Barbless learns the schema from your data:

```python
@barbless.guard(
    schema='auto',
    schema_path='s3://schemas/orders/v{date}.yaml',
    quarantine_to='s3://quarantine/orders/{run_id}/'
)
@task
def load_orders(df):
    return df
```

### Database Profiles

Apply database-specific validation constraints automatically:

```python
@barbless.guard(
    schema='auto',
    database_profile='snowflake',  # 'snowflake', 'bigquery', or 'redshift'
    quarantine_to='s3://quarantine/orders/{run_id}/'
)
@task
def load_orders(df):
    # Automatically validates:
    # - DECIMAL precision (max 38 for Snowflake)
    # - VARCHAR length limits
    # - Forbidden characters (EOF, NULL bytes)
    return df
```

**What gets validated:**
- **Snowflake**: DECIMAL(38,37), VARCHAR(16MB), forbids EOF/NULL bytes/control chars
- **BigQuery**: NUMERIC(38,9), no VARCHAR limit, forbids NULL bytes only
- **Redshift**: DECIMAL(38,37), VARCHAR(65535), forbids EOF/NULL bytes/control chars

### Manual Schema Definition

For stricter control, define the schema explicitly:

```python
@barbless.guard(
    schema={
        'order_id': int,
        'customer_id': int,
        'amount': float,
        'created_at': datetime
    },
    quarantine_to='snowflake://ANALYTICS.QUARANTINE.ORDERS_INVALID'
)
@task
def load_orders(df):
    return df
```

### Enhanced Schema with Constraints

Define custom validation constraints per column:

```python
@barbless.guard(
    schema={
        'order_id': int,
        'amount': {
            'type': float,
            'precision': 10,  # Total digits
            'scale': 2,       # Decimal places
            'min': 0,         # Minimum value
            'max': 1000000    # Maximum value
        },
        'email': {
            'type': str,
            'max_length': 255,
            'forbidden_chars': ['\x00', '\x1A']  # NULL byte, EOF
        },
        'created_at': {
            'type': datetime,
            'min_date': datetime(2020, 1, 1),
            'require_timezone': True
        }
    },
    quarantine_to='s3://quarantine/orders/{run_id}/'
)
@task
def load_orders(df):
    return df
```

### Schema Drift Handling

Control what happens when schemas change:

```python
@barbless.guard(
    schema='auto',
    on_drift='warn',  # 'warn', 'quarantine', or 'fail'
    quarantine_to='s3://quarantine/orders/{run_id}/'
)
@task
def load_orders(df):
    return df
```

## Multi-Library Support

Barbless works seamlessly with multiple DataFrame libraries, allowing you to use whichever library best fits your pipeline.

### Pandas (default)

```python
import pandas as pd
from airflow.decorators import task
import barbless

@barbless.guard(
    schema='auto',
    quarantine_to='s3://quarantine/{run_id}/'
)
@task
def process_data():
    df = pd.DataFrame({'id': [1, 2, 3], 'value': [10, 20, 30]})
    return df
```

### Polars

```python
import polars as pl
from airflow.decorators import task
import barbless

@barbless.guard(
    schema='auto',
    quarantine_to='s3://quarantine/{run_id}/'
)
@task
def process_data():
    df = pl.DataFrame({'id': [1, 2, 3], 'value': [10, 20, 30]})
    return df  # Barbless automatically detects Polars DataFrames
```

### PyArrow

```python
import pyarrow as pa
from airflow.decorators import task
import barbless

@barbless.guard(
    schema='auto',
    quarantine_to='s3://quarantine/{run_id}/'
)
@task
def process_data():
    table = pa.table({'id': [1, 2, 3], 'value': [10, 20, 30]})
    return table  # Barbless automatically detects PyArrow Tables
```

### PyFlink (Table API)

Barbless supports both **batch** and **streaming** execution modes in PyFlink:

#### Batch Mode

```python
from pyflink.table import EnvironmentSettings, TableEnvironment
from airflow.decorators import task
import barbless

@barbless.guard(
    schema='auto',
    database_profile='snowflake',
    quarantine_to='s3://quarantine/{run_id}/'
)
@task
def process_flink_batch():
    # Create batch table environment
    env_settings = EnvironmentSettings.in_batch_mode()
    table_env = TableEnvironment.create(env_settings)

    # Read from source
    table = table_env.from_path('my_source_table')

    # Apply transformations
    result = table.select('id, name, amount').where('amount > 0')

    # Barbless validates and quarantines bad data
    return result
```

#### Streaming Mode (Bounded Windows)

```python
from pyflink.table import EnvironmentSettings, TableEnvironment
from airflow.decorators import task
import barbless

@barbless.guard(
    schema='auto',
    quarantine_to='s3://quarantine/{run_id}/'
)
@task
def process_flink_streaming():
    # Create streaming table environment
    env_settings = EnvironmentSettings.in_streaming_mode()
    table_env = TableEnvironment.create(env_settings)

    # Define a bounded stream (e.g., 1-hour tumbling window)
    table = table_env.sql_query("""
        SELECT
            id,
            name,
            amount,
            TUMBLE_END(event_time, INTERVAL '1' HOUR) as window_end
        FROM kafka_source
        WHERE event_time BETWEEN
            TIMESTAMP '2024-01-01 00:00:00'
            AND TIMESTAMP '2024-01-01 01:00:00'
        GROUP BY TUMBLE(event_time, INTERVAL '1' HOUR), id, name, amount
    """)

    # Barbless materializes the window and validates
    return table
```

**Important Notes for PyFlink:**
- Barbless triggers **execution** of Flink jobs when validating (calls `.to_pandas()`)
- For **unbounded streams**, use bounded windows (tumbling/sliding) or limit the data
- For best performance with large datasets, consider using Flink's native SQL validation instead
- The `@guard` decorator works best with Airflow batch jobs processing bounded Flink windows

### Native PyFlink (No Airflow Required)

Barbless also works **standalone** with PyFlink - no Airflow needed!

```python
from pyflink.table import EnvironmentSettings, TableEnvironment
from barbless import PyFlinkGuard, validate_table

# Create Flink environment
env_settings = EnvironmentSettings.in_batch_mode()
table_env = TableEnvironment.create(env_settings)

# Validate with one line
valid, invalid = validate_table(
    source_table,
    table_env,
    schema='auto',
    database_profile='snowflake'
)

# Or use PyFlinkGuard for more control
guard = PyFlinkGuard(
    table_env,
    schema='auto',
    database_profile='snowflake'
)
valid_table, invalid_table = guard.validate(source_table)
```

**Use cases:**
- Standalone Flink jobs
- Jupyter notebooks
- Custom ETL frameworks
- Local development and testing

**See [PYFLINK_NATIVE.md](PYFLINK_NATIVE.md) for complete guide with 7 examples.**

## Quarantine Destinations

Barbless supports multiple quarantine destinations to fit your data infrastructure.

### S3 (Parquet)

Write quarantined data to S3 as Parquet files with run_id isolation:

```python
@barbless.guard(
    quarantine_to='s3://my-bucket/quarantine/orders/{run_id}/'
)
```

All quarantined data includes metadata columns:
- `_barbless_run_id` - Airflow DAG run identifier
- `_barbless_quarantine_timestamp` - ISO timestamp of quarantine

### Snowflake (VARCHAR tables)

Write to Snowflake table with all columns as VARCHAR to handle any data shape:

```python
@barbless.guard(
    quarantine_to='snowflake://DATABASE.SCHEMA.TABLE_INVALID'
)
```

**Connection:**
- Uses Airflow connection ID `snowflake_default` by default
- Specify custom connection: Add `connection_id` parameter to `@guard()`
- Table is created automatically if it doesn't exist

### BigQuery (STRING tables)

Write to BigQuery table with automatic partitioning for efficient querying:

```python
@barbless.guard(
    quarantine_to='bigquery://my-project.my_dataset.quarantine_table'
)
```

**Features:**
- All columns stored as STRING type
- Automatically partitioned by `_barbless_quarantine_timestamp` (daily)
- Schema evolution supported (new columns added automatically)

**Connection:**
- Uses Airflow connection ID `bigquery_default` by default
- Table must be fully qualified: `PROJECT.DATASET.TABLE`

### Redshift (VARCHAR tables)

Write to Redshift table with maximum VARCHAR length:

```python
@barbless.guard(
    quarantine_to='redshift://analytics.public.quarantine'
)
```

**Features:**
- All columns stored as VARCHAR(65535) - maximum Redshift length
- Batch INSERT for performance
- Table created automatically if it doesn't exist

**Connection:**
- Uses Airflow connection ID `redshift_default` by default
- Table format: `DATABASE.SCHEMA.TABLE`

### PostgreSQL (TEXT tables)

Write to PostgreSQL or PostgreSQL-compatible databases (CockroachDB, etc.):

```python
@barbless.guard(
    quarantine_to='postgresql://public.quarantine'
)
```

**Features:**
- All columns stored as TEXT type (unlimited length)
- Works with any PostgreSQL-compatible database
- Table created automatically if it doesn't exist

**Connection:**
- Uses Airflow connection ID `postgres_default` by default
- Table format: `SCHEMA.TABLE`

### MySQL (TEXT tables)

Write to MySQL or MySQL-compatible databases (MariaDB, etc.):

```python
@barbless.guard(
    quarantine_to='mysql://mydb.quarantine'
)
```

**Features:**
- All columns stored as TEXT type
- Works with MySQL variants (MariaDB, etc.)
- Table created automatically if it doesn't exist

**Connection:**
- Uses Airflow connection ID `mysql_default` by default
- Table format: `DATABASE.TABLE`

### Local Files (Development)

Write to local filesystem as Parquet (useful for development and testing):

```python
@barbless.guard(
    quarantine_to='file:///tmp/quarantine/{run_id}/'
)
```

**Use cases:**
- Local development without cloud dependencies
- CI/CD testing
- Debugging quarantine behavior

### DuckDB (Testing)

Write to DuckDB database (in-memory or file-based):

```python
# File-based
@barbless.guard(
    quarantine_to='duckdb:///path/to/quarantine.db/quarantine_table'
)

# In-memory
@barbless.guard(
    quarantine_to='duckdb://:memory:/quarantine_table'
)
```

**Use cases:**
- Fast local testing
- Unit tests without external dependencies
- Lightweight development environment

## Common Edge Cases Prevented

Barbless catches production data issues before they crash your database load:

### 1. DECIMAL Precision Violations

Without Barbless, database rejects entire batch with errors like:
`"Numeric value 1234567890123456789012345678901234567890 out of range"`

With Barbless, bad rows are quarantined and good data loads successfully:

```python
@barbless.guard(
    database_profile='snowflake',  # Max DECIMAL(38, ...)
    quarantine_to='s3://quarantine/{run_id}/'
)
```

Error message: `"Precision 42 exceeds maximum 38 (value: 1234567890...)"`

### 2. EOF Character in CSV Data

Without Barbless, CSV parsing truncates data with:
`"Unexpected end of file at line 1,234"`

With Barbless, rows with EOF character are quarantined:

```python
@barbless.guard(
    database_profile='snowflake',  # Forbids \x1A (EOF)
    quarantine_to='s3://quarantine/{run_id}/'
)
```

Error message: `"String contains forbidden character: '\\x1a'"`

### 3. NULL Byte Injection

Without Barbless, database rejects load:
`"Invalid UTF-8 sequence: NULL byte not allowed"`

With Barbless, NULL bytes are caught before load:

```python
@barbless.guard(
    database_profile='bigquery',  # Forbids \x00
    quarantine_to='s3://quarantine/{run_id}/'
)
```

Error message: `"String contains forbidden character: '\\x00'"`

### 4. VARCHAR Length Exceeded

Without Barbless, database truncates or fails:
`"Value too long for type character varying(255)"`

With Barbless, long strings are quarantined:

```python
@barbless.guard(
    schema={'email': {'type': str, 'max_length': 255}},
    quarantine_to='s3://quarantine/{run_id}/'
)
```

Error message: `"String length 512 exceeds maximum 255"`

## CLI Tools

Barbless provides command-line tools for schema management and quarantine inspection. Install with `pip install "barbless[cli]"`.

### Schema Commands

#### Validate Schema Files

Validate schema YAML syntax and check for unsupported types:

```bash
barbless schema validate schemas/users_v1.yaml
```

**Checks:**
- Valid YAML syntax
- Supported Python types (str, int, float, bool)
- Valid constraint combinations (nullable, required)
- Proper schema format (simple or enhanced)

**Example Output:**
```
Validating schema: schemas/users_v1.yaml

✓ Schema is valid (6 columns defined)
```

#### Compare Schema Versions

Compare two schema versions and show differences:

```bash
barbless schema diff schemas/users_v1.yaml schemas/users_v2.yaml
```

**Shows:**
- Added columns (new in schema2)
- Removed columns (present in schema1 but not schema2)
- Type changes
- Constraint changes (nullable, required)

**Example Output:**
```
Comparing schemas:
  Schema 1: schemas/users_v1.yaml
  Schema 2: schemas/users_v2.yaml

➕ Added columns:
  • updated_at: str (nullable=True, required=True)

➖ Removed columns:
  • phone: str (nullable=True, required=False)

🔄 Changed columns:
  • last_name:
    - nullable: False → True

Summary: 3 difference(s) found
```

#### Infer Schema from Data

Infer schema from data files (CSV, Parquet, JSON):

```bash
# YAML output (default)
barbless schema inspect data/users.csv

# JSON output
barbless schema inspect data/users.parquet --format json

# Table output
barbless schema inspect data/users.csv --format table

# Save to file
barbless schema inspect data/users.csv --output schemas/users.yaml
```

**Example Output (YAML):**
```
Inferring schema from: data/users.csv
Loaded 1000 rows, 4 columns

user_id: int
email: str
first_name: str
last_name: str
```

**Example Output (Table):**
```
   Inferred Schema
╭────────────┬──────╮
│ Column     │ Type │
├────────────┼──────┤
│ user_id    │ int  │
│ email      │ str  │
│ first_name │ str  │
│ last_name  │ str  │
╰────────────┴──────╯
```

### Quarantine Commands

#### Inspect Quarantined Data

View quarantined data from S3 or local files:

```bash
# View all quarantined data
barbless quarantine inspect s3://my-bucket/quarantine/

# Filter by run_id
barbless quarantine inspect s3://my-bucket/quarantine/ --run-id dag_run_123

# Limit rows displayed
barbless quarantine inspect local:///tmp/quarantine/ --limit 50

# Export to CSV
barbless quarantine inspect s3://my-bucket/quarantine/ --export quarantine.csv
```

**Supported Destinations:**
- **S3**: `s3://bucket/prefix/`
- **Local files**: `local://path/to/quarantine/`

**Example Output:**
```
Inspecting quarantine: s3://my-bucket/quarantine/
Reading from S3: s3://my-bucket/quarantine/

Found 127 quarantined rows
Showing first 100 rows

╭───────────┬──────────────────────────┬─────────────────────────────────╮
│ user_id   │ email                    │ _barbless_run_id                │
├───────────┼──────────────────────────┼─────────────────────────────────┤
│ invalid   │ not-an-email             │ scheduled__2024-01-01T00:00:00  │
│ 99999     │ missing@domain           │ scheduled__2024-01-01T00:00:00  │
╰───────────┴──────────────────────────┴─────────────────────────────────╯
```

### Project Initialization

#### Initialize a Barbless Project

Create a new Barbless project with example configuration:

```bash
# Initialize in current directory
barbless init

# Initialize in specific directory
barbless init /path/to/project

# Force overwrite existing files
barbless init --force
```

**Creates:**
- `schemas/` directory for schema files
- `schemas/example_v1.yaml` - Example schema file
- `example_dag.py` - Example Airflow DAG
- `.gitignore` - Git ignore entries for Barbless files

**Example Output:**
```
Initializing Barbless project in: /home/user/my-project

✓ Created schemas/
✓ Created schemas/example_v1.yaml
✓ Created example_dag.py
✓ Created .gitignore

✓ Barbless project initialized!

Next steps:
  1. Review the example schema: schemas/example_v1.yaml
  2. Customize the example DAG: example_dag.py
  3. Update S3 bucket names in example_dag.py
  4. Run: barbless schema validate schemas/example_v1.yaml
```

### CLI Help

Get help for any command:

```bash
# Main help
barbless --help

# Schema subcommand help
barbless schema --help

# Specific command help
barbless schema validate --help
```

## Development

### Setup

```bash
# Clone the repo
git clone https://github.com/yourusername/barbless.git
cd barbless

# Install with dev dependencies
uv sync --dev

# Install pre-commit hooks
uv run pre-commit install
```

### Running Tests

The project has **300+ comprehensive tests** covering all features:

```bash
# Run all tests (300+ tests)
uv run pytest

# Run with coverage
uv run pytest --cov

# Run specific test suites
uv run pytest tests/test_guard.py          # Core decorator tests
uv run pytest tests/test_constraints.py    # Database profile tests
uv run pytest tests/test_dataframe.py      # Multi-library support
uv run pytest tests/test_pyflink.py        # PyFlink integration
uv run pytest tests/test_*_e2e.py          # End-to-end tests
```

**Test Coverage:**
- Core functionality: `test_guard.py`, `test_schema.py`, `test_quarantine.py`
- Constraints & profiles: `test_constraints.py`
- Multi-library support: `test_dataframe.py`, `test_multi_library_integration.py`
- PyFlink integration: `test_pyflink.py`, `test_flink.py`
- E2E scenarios: `test_s3_e2e.py`, `test_duckdb_e2e.py`, `test_ehr_e2e.py`
- Real-time streaming: `test_pyflink_realtime.py`, `test_realtime_ehr_e2e.py`
- Multi-stage pipelines: `test_multi_stage_pipeline_e2e.py`

### Code Quality

All code passes strict quality checks:

```bash
# Lint with ruff
uv run ruff check .

# Format with ruff
uv run ruff format .

# Type check with mypy (strict mode)
uv run mypy src/barbless

# Run all pre-commit hooks
uv run pre-commit run --all-files
```

**Quality Standards:**
- **mypy strict mode** - Full type safety, no `Any` types without justification
- **ruff** - Fast linting and formatting (100 char line length)
- **pre-commit hooks** - Automated checks before every commit
- **Comprehensive docstrings** - All public APIs documented

## Project Status

### What's Production-Ready

- **Core decorator** - `@barbless.guard()` fully functional
- **Schema management** - Inference, validation, versioning, drift detection
- **Database profiles** - Snowflake, BigQuery, Redshift constraints
- **Multi-library support** - Pandas, Polars, PyArrow, PyFlink
- **Quarantine sinks** - S3, Snowflake, BigQuery, Redshift, PostgreSQL, MySQL, Local files, DuckDB
- **Type safety** - Full mypy strict mode compliance
- **Comprehensive tests** - 300+ tests with high coverage

### What's Experimental

- **Real-time streaming** - PyFlink real-time validation (tested but evolving)
- **EHR examples** - Healthcare data scenarios (reference implementation)
- **Multi-stage pipelines** - Complex pipeline scenarios (under refinement)

### Roadmap to 1.0

- [ ] Finalize API for streaming support
- [ ] Performance optimization for large datasets
- [x] Additional quarantine sink types (BigQuery, Redshift, PostgreSQL, MySQL)
- [x] CLI tools for schema management
- [ ] Publishing to PyPI
- [ ] Production deployment documentation

## Why Barbless?

Production data is unpredictable. No amount of pre-deployment testing can anticipate every encoding issue, schema drift, or malformed record that real-world data sources will throw at you.

The solution isn't better tests - it's better runtime protection.

Barbless was built by data engineers who learned the hard way that:
- Data quality issues are inevitable
- Manual quarantine processes don't scale
- Prevention is cheaper than remediation
- Bad data compounds downstream

## Philosophy

> "Every production outage is just an undiscovered test case."

We believe in:
- **Fail gracefully**: Quarantine bad data, don't crash pipelines
- **Learn continuously**: Auto-infer schemas, detect drift
- **Minimize friction**: One decorator, not a rewrite
- **Audit everything**: Track what broke, when, and why

## Examples

The `examples/` directory is planned but not yet created. Current examples are in:
- Documentation examples throughout this README
- Test files in `tests/` directory (reference implementations)
- PyFlink examples in [PYFLINK_NATIVE.md](PYFLINK_NATIVE.md)

## Documentation

- **[README.md](README.md)** - This file, main documentation
- **[CLAUDE.md](CLAUDE.md)** - Project philosophy and Dr. Maya Patel's persona
- **[PYFLINK_SUPPORT.md](PYFLINK_SUPPORT.md)** - PyFlink integration with Airflow
- **[PYFLINK_NATIVE.md](PYFLINK_NATIVE.md)** - PyFlink standalone (non-Airflow) usage
- **[NATIVE_INTEGRATION_SUMMARY.md](NATIVE_INTEGRATION_SUMMARY.md)** - PyFlink feature summary

## License

MIT

## Contributing

Contributions welcome! The project follows strict code quality standards:

1. Fork the repository
2. Create a feature branch
3. Make your changes with tests
4. Ensure all quality checks pass:
   ```bash
   uv run ruff check .
   uv run ruff format .
   uv run mypy src/barbless
   uv run pytest
   ```
5. Submit a pull request

All contributions must:
- Include comprehensive tests
- Pass mypy strict mode
- Follow ruff formatting
- Include docstrings for public APIs

## Acknowledgments

Inspired by years of 3 AM production incidents caused by unexpected data quality issues.

Special thanks to the Airflow, Pandas, Polars, PyArrow, and PyFlink communities for building the foundational libraries that make Barbless possible.
