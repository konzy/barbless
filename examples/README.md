# Barbless Examples

This directory contains examples demonstrating how to use Barbless in various scenarios, from simple standalone scripts to complex production pipelines.

## Quick Start Examples

### 1. Simple Example (`simple_example.py`)
**What it does:** Minimal "Hello World" example showing basic quarantine to S3.

**Prerequisites:**
- Python 3.12+
- AWS credentials configured (or use LocalStack for testing)
- barbless installed: `pip install barbless` or `uv pip install barbless`

**Running:**
```bash
python simple_example.py
```

**Expected output:**
- Valid data passes through
- Invalid data quarantined to S3 at `s3://my-quarantine-bucket/simple/{run_id}/quarantine.parquet`
- Console output showing validation results

---

### 2. Local Example (`local_example.py`)
**What it does:** Development-friendly example using local file quarantine (no cloud dependencies).

**Prerequisites:**
- Python 3.12+
- barbless installed: `pip install barbless`

**Running:**
```bash
python local_example.py
```

**Expected output:**
- Creates `./quarantine/` directory with quarantined data
- Prints validation summary
- Quarantine files in Parquet format

**Troubleshooting:**
- If you see "Permission denied": Ensure the current directory is writable
- If you see "ModuleNotFoundError": Install barbless with `pip install barbless`

---

### 3. Airflow DAG Example (`airflow_dag_basic.py`)
**What it does:** Simple Airflow DAG showing how to use `@barbless.guard()` decorator with Airflow tasks.

**Prerequisites:**
- Apache Airflow installed: `pip install apache-airflow`
- barbless installed: `pip install barbless`
- Airflow initialized: `airflow db migrate`

**Running:**
```bash
# Copy DAG to Airflow DAGs folder
cp airflow_dag_basic.py ~/airflow/dags/

# Start Airflow standalone (for testing)
airflow standalone

# Trigger DAG via CLI
airflow dags trigger barbless_basic_example

# Or via Web UI: http://localhost:8080
```

**Expected output:**
- DAG appears in Airflow UI
- Tasks execute with data validation
- Quarantined data written to configured destination
- View logs in Airflow UI to see validation results

**Troubleshooting:**
- If DAG doesn't appear: Check DAG file for syntax errors (`python airflow_dag_basic.py`)
- If tasks fail with "Connection not found": Configure Airflow connections for S3/Snowflake
- If no quarantine data: All rows may be valid (check logs for validation summary)

---

## Advanced Examples

### 4. PyFlink Example (`pyflink_example.py`)
**What it does:** Demonstrates Barbless integration with PyFlink for streaming data validation.

**Prerequisites:**
- PyFlink installed: `pip install apache-flink`
- Java 11+ installed and `JAVA_HOME` set
- barbless with PyFlink support: `pip install 'barbless[flink]'`

**Running:**
```bash
python pyflink_example.py
```

**Expected output:**
- PyFlink job starts and processes streaming data
- Real-time validation with quarantine
- Console output showing Flink job progress

**Troubleshooting:**
- If you see "JAVA_HOME not set": Install Java and set environment variable
- If you see "Flink cluster not available": Example uses local mini cluster (auto-started)
- For performance issues: Adjust parallelism in the example

---

### 5. PyFlink Native Example (`pyflink_native_example.py`)
**What it does:** Advanced PyFlink integration using native Flink operators for maximum performance.

**Prerequisites:**
- Same as PyFlink example
- Understanding of Flink's DataStream API

**Running:**
```bash
python pyflink_native_example.py
```

**Expected output:**
- High-performance streaming validation
- Flink-native quarantine sinks
- Metrics and monitoring output

---

### 6. EHR Pipeline Example (`ehr_pipeline_example.py`)
**What it does:** Real-world healthcare data pipeline with FHIR validation (see `README_EHR.md` for details).

**Prerequisites:**
- All PyFlink prerequisites
- Understanding of FHIR/HL7 data formats
- See `README_EHR.md` for detailed setup

**Running:**
```bash
python ehr_pipeline_example.py
```

---

## Common Issues

### AWS/S3 Related
**Issue:** `boto3.exceptions.NoCredentialsError`
**Solution:** Configure AWS credentials:
```bash
aws configure
# Or set environment variables:
export AWS_ACCESS_KEY_ID=your_key
export AWS_SECRET_ACCESS_KEY=your_secret
export AWS_DEFAULT_REGION=us-east-1
```

**Issue:** `botocore.exceptions.ClientError: ... bucket does not exist`
**Solution:** Create the bucket first:
```bash
aws s3 mb s3://my-quarantine-bucket
```

### Local Testing
**Issue:** Don't want to use AWS for testing
**Solution:** Use `local_example.py` or `file://` destinations:
```python
@barbless.guard(quarantine_to="file://./quarantine/")
```

### Airflow Connections
**Issue:** `Airflow connection 'snowflake_default' not found`
**Solution:** Create connection via Airflow UI or CLI:
```bash
airflow connections add snowflake_default \
    --conn-type snowflake \
    --conn-login your_user \
    --conn-password your_password \
    --conn-schema your_schema \
    --conn-extra '{"account": "your_account", "warehouse": "your_warehouse", "database": "your_database"}'
```

### Import Errors
**Issue:** `ModuleNotFoundError: No module named 'barbless'`
**Solution:** Install barbless:
```bash
pip install barbless
# Or with optional dependencies:
pip install 'barbless[all]'  # All features
pip install 'barbless[flink]'  # Just PyFlink support
```

---

## Example Progression

1. **Start here:** `simple_example.py` - Learn basic concepts
2. **Local dev:** `local_example.py` - Iterate without cloud costs
3. **Production:** `airflow_dag_basic.py` - Integrate with your workflow
4. **Advanced:** PyFlink examples - Streaming and real-time use cases

---

## Testing Examples

All examples include inline tests. To verify an example works:

```bash
# Run the example
python simple_example.py

# Check exit code
echo $?  # Should be 0 on success
```

---

## Environment Variables

Examples respect these environment variables:

- `AWS_DEFAULT_REGION` - AWS region for S3 (default: us-east-1)
- `QUARANTINE_BUCKET` - S3 bucket for quarantine data (overrides example defaults)
- `BARBLESS_LOG_LEVEL` - Logging verbosity (DEBUG, INFO, WARNING, ERROR)

Example usage:
```bash
export QUARANTINE_BUCKET=my-test-bucket
export BARBLESS_LOG_LEVEL=DEBUG
python simple_example.py
```

---

## Next Steps

After running these examples:

1. Read the [main README](../README.md) for full API documentation
2. Check out [TROUBLESHOOTING.md](../TROUBLESHOOTING.md) for common issues
3. Review [ROADMAP.md](../ROADMAP.md) to see what's coming next
4. Contribute examples for your use case!

---

## Contributing

Have a cool example? Submit a PR! We especially welcome:

- Industry-specific pipelines (finance, healthcare, e-commerce)
- Integration with other tools (dbt, Dagster, Prefect)
- Performance benchmarks and optimization patterns
- Testing and CI/CD workflows
