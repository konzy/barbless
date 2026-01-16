# EHR Pipeline Examples

This directory contains examples demonstrating Barbless in healthcare data pipelines, specifically for Electronic Health Records (EHR) systems.

## Overview

Healthcare data pipelines face unique data quality challenges:
- NULL bytes from HL7 integrations
- UTF-8 encoding issues (accented characters, emoji from patient portals)
- Schema drift from EMR system upgrades
- Excessively long free-text fields
- Invalid dates and identifiers
- Inconsistent data formats across systems

Barbless provides production-grade data quarantine to catch these issues before they corrupt your data warehouse.

## Files

### `ehr_pipeline_example.py`

Complete production EHR pipeline with Barbless integration.

**Features:**
- Three data sources: patients, encounters, medications
- Snowflake database profile constraints
- Automatic schema inference and versioning
- S3 quarantine destinations
- Different drift strategies per data criticality

**Run standalone:**
```bash
python examples/ehr_pipeline_example.py
```

**Run in Airflow:**
```bash
# Copy to Airflow DAGs folder
cp examples/ehr_pipeline_example.py $AIRFLOW_HOME/dags/
```

### Test Fixtures (`tests/fixtures_ehr.py`)

Realistic test data with intentional data quality issues:

- **Clean data**: Valid patient, encounter, medication records
- **Dirty data**: Common production issues
  - NULL bytes (Snowflake forbidden character)
  - Emoji and special characters
  - Excessively long strings (> 16MB VARCHAR limit)
  - Invalid dates (future dates, malformed)
  - Encoding issues from legacy systems

### End-to-End Tests (`tests/test_ehr_e2e.py`)

Comprehensive integration tests covering:
- Clean data validation
- Quarantine of problematic records
- Schema drift detection
- Multi-table pipelines
- EMR system upgrade scenarios

**Run tests:**
```bash
pytest tests/test_ehr_e2e.py -v
```

## Common EHR Data Quality Issues

### 1. NULL Bytes (\\x00)

**Problem:** HL7 integrations often introduce NULL bytes that Snowflake rejects.

**Example:**
```python
"first_name": "Test\x00Patient"  # Snowflake: COPY command error
```

**Barbless solution:**
```python
@barbless.guard(
    database_profile="snowflake",
    quarantine_to="s3://quarantine/patients/{run_id}/"
)
```

### 2. VARCHAR Length Violations

**Problem:** Free-text fields can exceed Snowflake's 16MB VARCHAR limit.

**Example:**
```python
"diagnosis": "Patient presents with..." * 100000  # > 16MB
```

**Barbless solution:**
Automatic length validation with Snowflake profile.

### 3. Schema Drift

**Problem:** EMR upgrades add new fields, breaking downstream pipelines.

**Example:**
```python
# Week 1: 8 columns
# Week 2: 11 columns (3 new fields from EMR v2.0)
```

**Barbless solution:**
```python
@barbless.guard(
    on_drift="quarantine"  # Isolate new-schema records
)
```

### 4. Invalid Dates

**Problem:** Future birth dates, impossible dates (Feb 30), wrong formats.

**Example:**
```python
"date_of_birth": ["2030-12-31", "1900-02-30", "01/15/2024"]
```

**Barbless solution:**
Type validation with automatic quarantine.

## Schema Drift Strategies

Choose the right strategy based on data criticality:

### WARN - Non-critical pipelines
```python
@barbless.guard(on_drift="warn")
```
- Logs warning, allows data through
- Use for: demographic data, non-critical fields
- Team gets alerted, can backfill later

### QUARANTINE - Migration periods
```python
@barbless.guard(on_drift="quarantine")
```
- Isolates mismatched rows
- Use for: mixed schema versions during EMR upgrade
- Clean data flows, problematic rows isolated

### FAIL - Critical pipelines
```python
@barbless.guard(on_drift="fail")
```
- Halts pipeline immediately
- Use for: medication orders, lab results, financial data
- Requires manual review before continuing

## Production Deployment

### 1. Schema Storage

Store schemas in S3 with date versioning:
```python
schema_path="s3://ehr-schemas/patients/{date}.yaml"
```

### 2. Quarantine Destinations

Organize quarantine by run_id for easy investigation:
```python
quarantine_to="s3://ehr-quarantine/patients/{run_id}/"
```

### 3. Monitoring

Add task to check quarantine volume:
```python
@task
def check_quarantine_volume(**context):
    run_id = context["run_id"]
    # Query S3 for quarantine files
    # Alert if > 5% quarantined
```

### 4. Alerting

Integrate with your alerting system:
```python
if quarantine_rate > 0.05:
    send_slack_alert(f"High quarantine rate: {quarantine_rate:.1%}")
```

## Real-World Scenarios

### Scenario 1: The Friday Night EMR Upgrade

**Problem:**
- Hospital upgrades EMR Friday night
- New fields added to patient table
- Monday morning: data pipeline breaks

**Solution:**
```python
@barbless.guard(
    schema_path="s3://schemas/patients/{date}.yaml",
    on_drift="quarantine",
    quarantine_to="s3://quarantine/patients/{run_id}/"
)
```

Result:
- Old-schema records continue flowing
- New-schema records quarantined
- Data team investigates Monday morning
- Pipeline never broke

### Scenario 2: The HL7 Integration Bug

**Problem:**
- Vendor HL7 feed introduces NULL bytes
- Snowflake COPY command fails
- All patient updates blocked

**Solution:**
```python
@barbless.guard(
    database_profile="snowflake",
    quarantine_to="s3://quarantine/hl7/{run_id}/"
)
```

Result:
- NULL byte records quarantined automatically
- Clean records load successfully
- Vendor notified with quarantine samples
- Issue resolved without pipeline downtime

### Scenario 3: The Copy-Paste Disaster

**Problem:**
- Clinician copy-pastes entire PDF into diagnosis field
- String exceeds VARCHAR(16777216) limit
- COPY command fails with "Value too long"

**Solution:**
```python
@barbless.guard(
    database_profile="snowflake"  # Enforces 16MB limit
)
```

Result:
- Oversized record quarantined
- EHR team notified
- UI validation added to prevent future occurrences

## Testing Strategy

Run tests before deploying:

```bash
# Test fixtures only
pytest tests/fixtures_ehr.py -v

# End-to-end pipeline tests
pytest tests/test_ehr_e2e.py -v

# Run with coverage
pytest tests/test_ehr_e2e.py --cov=barbless --cov-report=html
```

## Next Steps

1. **Adapt to your schema:** Modify fixtures to match your EMR schema
2. **Configure quarantine:** Set up S3 bucket and Snowflake tables
3. **Add monitoring:** Integrate with your alerting system
4. **Test locally:** Run standalone examples before deploying
5. **Deploy gradually:** Start with non-critical pipelines

## Questions?

See main documentation or open an issue on GitHub.
