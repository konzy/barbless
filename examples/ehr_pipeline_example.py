"""
Example: EHR (Electronic Health Records) Data Pipeline with Barbless

This example demonstrates using Barbless to protect production EHR data pipelines
from common data quality issues found in healthcare systems.

Common EHR Data Quality Issues:
- NULL bytes from system integrations
- Encoding issues (UTF-8, emoji, special characters)
- Schema drift from EMR upgrades
- Malformed dates and identifiers
- Excessively long free-text fields
- Invalid or inconsistent data formats
"""

from datetime import datetime

from airflow.decorators import dag, task

import barbless


@dag(
    dag_id="ehr_pipeline_with_barbless",
    start_date=datetime(2024, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["healthcare", "ehr", "data-quality"],
)
def ehr_pipeline_with_barbless():
    """
    Production EHR pipeline with Barbless data quarantine.

    Pipeline stages:
    1. Extract patient demographics from EMR system
    2. Extract encounter (visit) data
    3. Extract medication orders
    4. Validate and quarantine bad data
    5. Load clean data to Snowflake warehouse

    All data quality issues are automatically quarantined before
    they can corrupt the warehouse.
    """

    @barbless.guard(
        schema="auto",
        schema_path="s3://ehr-schemas/patients/{date}.yaml",
        database_profile="snowflake",
        quarantine_to="s3://ehr-quarantine/patients/{run_id}/",
        on_drift="quarantine",
    )
    @task
    def extract_patients():
        """
        Extract patient demographics from EMR system.

        Real-world issues caught by Barbless:
        - NULL bytes from HL7 integration
        - Emoji in names (from patient portal)
        - Excessively long names (from copy-paste errors)
        - Invalid dates (future birth dates, typos)
        - Malformed SSNs
        - Control characters from legacy systems

        Returns:
            DataFrame with validated patient records (bad rows quarantined)
        """
        import pandas as pd

        # Simulate reading from EMR database
        # In production, this would be:
        # from airflow.providers.postgres.hooks.postgres import PostgresHook
        # hook = PostgresHook(postgres_conn_id='emr_db')
        # df = hook.get_pandas_df("SELECT * FROM patients WHERE updated_at >= NOW() - INTERVAL '1 day'")

        # For this example, we'll create sample data with realistic issues
        patients = pd.DataFrame(
            {
                "patient_id": ["PAT001", "PAT002", "PAT003", "PAT004", "PAT005\x00"],
                "mrn": ["MRN-12345", "MRN-12346", "MRN-12347", "MRN-12348", "MRN-12349"],
                "first_name": ["John", "Jane", "Alice", "Test\x00Patient", "Charlie"],
                "last_name": ["Doe", "Smith", "Johnson" * 10000, "Williams", "Brown"],
                "date_of_birth": [
                    "1980-05-15",
                    "1975-08-22",
                    "2030-01-01",
                    "1968-12-01",
                    "invalid",
                ],
                "gender": ["M", "F", "F", "M", "Unknown"],
                "ssn": ["123-45-6789", "234-56-7890", "not-a-ssn", "456-78-9012", "567-89-0123"],
                "phone": ["555-0101", "555-0102", "555-0103", "555-0104", "555-0105"],
            }
        )

        # Barbless will:
        # 1. Auto-infer schema on first run
        # 2. Apply Snowflake constraints (VARCHAR length, forbidden chars)
        # 3. Quarantine rows with NULL bytes, invalid dates, too-long strings
        # 4. Return only clean data
        return patients

    @barbless.guard(
        schema="auto",
        schema_path="s3://ehr-schemas/encounters/{date}.yaml",
        database_profile="snowflake",
        quarantine_to="s3://ehr-quarantine/encounters/{run_id}/",
        on_drift="warn",
    )
    @task
    def extract_encounters():
        """
        Extract encounter (visit) data from EMR.

        Common issues:
        - Dates in wrong format (MM/DD/YYYY vs YYYY-MM-DD)
        - Invalid dates
        - Long diagnosis descriptions instead of codes
        - Inconsistent encounter types
        - Special characters in facility names

        Returns:
            DataFrame with validated encounter records
        """
        from datetime import timedelta

        import pandas as pd

        base_date = datetime(2024, 1, 1)

        encounters = pd.DataFrame(
            {
                "encounter_id": ["ENC001", "ENC002", "ENC003", "ENC004", "ENC005"],
                "patient_id": ["PAT001", "PAT001", "PAT002", "PAT003", "UNKNOWN"],
                "encounter_date": [
                    "2024-01-15",
                    "01/15/2024",  # Wrong format - will be quarantined
                    (base_date + timedelta(days=2)).strftime("%Y-%m-%d"),
                    (base_date + timedelta(days=3)).strftime("%Y-%m-%d"),
                    "invalid-date",  # Invalid - will be quarantined
                ],
                "encounter_type": ["Outpatient", "Emergency", "Inpatient", "Outpatient", "Virtual"],
                "primary_diagnosis": [
                    "Z00.00",
                    "R07.9",
                    "I10",
                    "Patient presents with chest pain" * 10000,  # Too long
                    "E11.9",
                ],
                "facility": [
                    "Main Hospital",
                    "Main Hospital",
                    "East Clinic",
                    "West Clinic",
                    "North\x00Clinic",  # NULL byte
                ],
                "provider_npi": [
                    "1234567890",
                    "1234567891",
                    "1234567892",
                    "INVALID",  # Not numeric
                    "1234567894",
                ],
            }
        )

        return encounters

    @barbless.guard(
        schema="auto",
        schema_path="s3://ehr-schemas/medications/{date}.yaml",
        database_profile="snowflake",
        quarantine_to="s3://ehr-quarantine/medications/{run_id}/",
        on_drift="fail",  # Fail on schema drift for medication orders (critical)
    )
    @task
    def extract_medications():
        """
        Extract medication orders from pharmacy system.

        Critical data - fail on schema drift to prevent errors.

        Common issues:
        - Negative quantities
        - Invalid dosages
        - Extremely long medication descriptions
        - Invalid dates
        - Missing required fields

        Returns:
            DataFrame with validated medication orders
        """
        import pandas as pd

        medications = pd.DataFrame(
            {
                "order_id": ["ORD001", "ORD002", "ORD003", "ORD004", "ORD005"],
                "patient_id": ["PAT001", "PAT002", "PAT003", "PAT004", "PAT005"],
                "medication_name": [
                    "Lisinopril",
                    "Metformin",
                    "Med\x00Name",  # NULL byte
                    "Atorvastatin",
                    "A" * 1000000,  # Too long
                ],
                "dosage": ["10mg", "500mg", "20mg", "5mg", "20mg"],
                "frequency": ["Daily", "Twice Daily", "Daily", "Daily", "Daily"],
                "order_date": [
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-03",
                    "2025-12-31",  # Future date
                    "2024-01-05",
                ],
                "prescriber_npi": [
                    "1111111111",
                    "2222222222",
                    "3333333333",
                    "4444444444",
                    "INVALID",  # Not numeric
                ],
                "quantity": [30, 60, 30, -10, 30],  # Negative quantity
            }
        )

        return medications

    @task
    def load_to_warehouse(patients, encounters, medications):
        """
        Load validated data to Snowflake warehouse.

        All data quality issues have been quarantined, so this load
        will succeed without constraint violations.

        In production, this would use SnowflakeHook:
            from airflow.providers.snowflake.hooks.snowflake import SnowflakeHook
            hook = SnowflakeHook(snowflake_conn_id='snowflake_warehouse')
            hook.insert_rows('HEALTHCARE.CLEAN.PATIENTS', patients.values.tolist())
        """
        print(f"Loading {len(patients)} validated patient records")
        print(f"Loading {len(encounters)} validated encounter records")
        print(f"Loading {len(medications)} validated medication orders")

        # In production:
        # - Write to Snowflake staging tables
        # - Run data validation queries
        # - Merge to production tables
        # - Send notifications if quarantine volume is high

        return {
            "patients_loaded": len(patients),
            "encounters_loaded": len(encounters),
            "medications_loaded": len(medications),
        }

    @task
    def check_quarantine_volume(**context):
        """
        Monitor quarantine volume and alert if too high.

        If more than 5% of records are quarantined, send alert
        to data engineering team.

        In production, this would:
        - Query S3 for quarantine files
        - Compare to total records processed
        - Send Slack/PagerDuty alert if threshold exceeded
        """
        run_id = context["run_id"]

        # In production:
        # from airflow.providers.amazon.aws.hooks.s3 import S3Hook
        # s3 = S3Hook()
        # quarantine_files = s3.list_keys(bucket_name='ehr-quarantine', prefix=f'patients/{run_id}/')
        # if len(quarantine_files) > threshold:
        #     send_alert(f"High quarantine volume for run {run_id}")

        print(f"Checking quarantine volume for run_id: {run_id}")
        print("Quarantine monitoring would happen here")

        return "quarantine_check_complete"

    # Pipeline execution
    patients_clean = extract_patients()
    encounters_clean = extract_encounters()
    medications_clean = extract_medications()

    load_to_warehouse(patients_clean, encounters_clean, medications_clean)

    # Monitor quarantine after load
    check_quarantine_volume()


# Instantiate the DAG
dag_instance = ehr_pipeline_with_barbless()


# Standalone example (not in Airflow)
def standalone_ehr_example():
    """
    Run EHR validation with Barbless outside Airflow.

    Useful for:
    - Local testing
    - One-off data migrations
    - Non-Airflow pipelines
    """
    import pandas as pd

    from barbless.guard import _apply_database_profile
    from barbless.schema import SchemaInferrer, SchemaValidator

    # Create sample patient data with issues
    patients = pd.DataFrame(
        {
            "patient_id": ["PAT001", "PAT002", "PAT003"],
            "first_name": ["John", "Jane\x00", "A" * 1000000],  # NULL byte, too long
            "last_name": ["Doe", "Smith", "Johnson"],
            "date_of_birth": ["1980-05-15", "2030-01-01", "invalid"],  # Future, invalid
            "gender": ["M", "F", "Unknown"],
            "ssn": ["123-45-6789", "invalid-ssn", "345-67-8901"],
        }
    )

    print("Original data:")
    print(patients)
    print(f"\nTotal rows: {len(patients)}")

    # Infer schema
    inferrer = SchemaInferrer()
    schema = inferrer.infer(patients)

    # Apply Snowflake constraints
    enhanced_schema = _apply_database_profile(schema, "snowflake")

    print("\nEnhanced schema with Snowflake constraints:")
    for col, spec in enhanced_schema.items():
        print(f"  {col}: {spec}")

    # Validate
    validator = SchemaValidator(enhanced_schema)
    valid_data, invalid_data = validator.validate(patients)

    print(f"\nValid rows: {len(valid_data)}")
    print(f"Invalid rows: {len(invalid_data)}")

    if len(invalid_data) > 0:
        print("\nInvalid rows (would be quarantined):")
        print(invalid_data)

        # In production, write to quarantine:
        # from barbless.quarantine import S3QuarantineSink
        # sink = S3QuarantineSink('s3://quarantine/patients/')
        # sink.write(invalid_data, 'manual_run_20240101')

    print(f"\nClean data ready for warehouse ({len(valid_data)} rows)")

    return valid_data, invalid_data


if __name__ == "__main__":
    print("=" * 80)
    print("EHR Pipeline Example with Barbless")
    print("=" * 80)
    valid, invalid = standalone_ehr_example()
