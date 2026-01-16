"""
EHR (Electronic Health Records) test fixtures for barbless testing.

These fixtures represent realistic healthcare data scenarios with common
data quality issues found in production EHR systems.
"""

from datetime import datetime, timedelta
from typing import Any

import pandas as pd


def get_clean_patients_data() -> pd.DataFrame:
    """
    Generate clean patient demographic data.

    Returns:
        DataFrame with valid patient records
    """
    return pd.DataFrame(
        {
            "patient_id": ["PAT001", "PAT002", "PAT003", "PAT004", "PAT005"],
            "mrn": ["MRN-12345", "MRN-12346", "MRN-12347", "MRN-12348", "MRN-12349"],
            "first_name": ["John", "Jane", "Alice", "Bob", "Charlie"],
            "last_name": ["Doe", "Smith", "Johnson", "Williams", "Brown"],
            "date_of_birth": [
                "1980-05-15",
                "1975-08-22",
                "1990-03-10",
                "1968-12-01",
                "1985-07-30",
            ],
            "gender": ["M", "F", "F", "M", "M"],
            "ssn": ["123-45-6789", "234-56-7890", "345-67-8901", "456-78-9012", "567-89-0123"],
            "phone": [
                "555-0101",
                "555-0102",
                "555-0103",
                "555-0104",
                "555-0105",
            ],
        }
    )


def get_dirty_patients_data() -> pd.DataFrame:
    """
    Generate patient data with realistic data quality issues.

    Common EHR issues:
    - NULL bytes in names (from system integration issues)
    - Excessively long strings (from free-text fields)
    - Invalid dates (future birth dates, typos)
    - Malformed SSNs
    - Special characters and encoding issues (emoji, control chars)

    Returns:
        DataFrame with problematic patient records
    """
    return pd.DataFrame(
        {
            "patient_id": [
                "PAT101",
                "PAT102",
                "PAT103",
                "PAT104",
                "PAT105",
                "PAT106",
            ],
            "mrn": [
                "MRN-99901",
                "MRN-99902",
                "MRN-99903",
                "MRN-99904",
                "MRN-99905",
                "MRN-99906",
            ],
            "first_name": [
                "José",  # Valid UTF-8
                "Test\x00Patient",  # NULL byte (forbidden in Snowflake)
                "A" * 1000000,  # Too long (exceeds VARCHAR limits)
                "Patient😀",  # Emoji (may cause issues)
                "Test\x1fPatient",  # Control character (EOF marker)
                "María José",  # Valid multi-word with accents
            ],
            "last_name": [
                "García",
                "Smith",
                "Johnson",
                "Test\x00Last",  # NULL byte
                "Brown",
                "Rodríguez",
            ],
            "date_of_birth": [
                "1990-01-01",  # Valid
                "2030-12-31",  # Future date (invalid)
                "1900-02-30",  # Invalid date (Feb 30)
                "1985-13-01",  # Invalid month
                "not-a-date",  # Completely malformed
                "1975-06-15",  # Valid
            ],
            "gender": [
                "M",
                "F",
                "X",  # Non-binary (may not be in old schemas)
                "Unknown",  # Free text instead of code
                "",  # Missing
                "F",
            ],
            "ssn": [
                "111-11-1111",  # Valid format
                "invalid",  # Malformed
                "999-99-9999",  # Valid format but suspicious (test SSN)
                "123456789",  # Missing dashes
                "",  # Missing
                "222-22-2222",
            ],
            "phone": [
                "555-0199",
                "555-0200",
                "(555) 0201",  # Different format
                "555.0202",  # Different format
                "not-a-phone",  # Invalid
                "555-0203",
            ],
        }
    )


def get_clean_encounters_data() -> pd.DataFrame:
    """
    Generate clean encounter (visit) data.

    Returns:
        DataFrame with valid encounter records
    """
    base_date = datetime(2024, 1, 1)
    return pd.DataFrame(
        {
            "encounter_id": ["ENC001", "ENC002", "ENC003", "ENC004", "ENC005"],
            "patient_id": ["PAT001", "PAT001", "PAT002", "PAT003", "PAT004"],
            "encounter_date": [
                (base_date + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(5)
            ],
            "encounter_type": [
                "Outpatient",
                "Emergency",
                "Inpatient",
                "Outpatient",
                "Emergency",
            ],
            "primary_diagnosis": ["Z00.00", "R07.9", "I10", "E11.9", "J44.0"],
            "facility": ["Main Hospital", "Main Hospital", "East Clinic", "West Clinic", "ER"],
            "provider_npi": ["1234567890", "1234567891", "1234567892", "1234567893", "1234567894"],
        }
    )


def get_dirty_encounters_data() -> pd.DataFrame:
    """
    Generate encounter data with realistic data quality issues.

    Common issues:
    - Dates in wrong format or invalid
    - Very long diagnosis descriptions (instead of codes)
    - Missing required fields
    - Special characters in facility names

    Returns:
        DataFrame with problematic encounter records
    """
    return pd.DataFrame(
        {
            "encounter_id": ["ENC101", "ENC102", "ENC103", "ENC104", "ENC105"],
            "patient_id": ["PAT101", "PAT102", "PAT103", "PAT104", "UNKNOWN"],
            "encounter_date": [
                "2024-01-15",  # Valid
                "01/15/2024",  # Wrong format
                "2024-13-45",  # Invalid date
                "2025-12-31",  # Future date
                "",  # Missing
            ],
            "encounter_type": [
                "Outpatient",
                "emergency",  # Lowercase (inconsistent)
                "Virtual Visit",  # New type (schema drift)
                "",  # Missing
                "Outpatient",
            ],
            "primary_diagnosis": [
                "Z00.00",
                "Patient presents with chest pain and shortness of breath, "
                + "possibly cardiac in origin" * 1000,  # Long text instead of code
                "I10",
                "UNKNOWN",  # Not a valid ICD code
                "",  # Missing
            ],
            "facility": [
                "Main Hospital",
                "East Clinic\x00",  # NULL byte
                "West Clinic 🏥",  # Emoji
                "North\x1fClinic",  # Control char
                "A" * 100000,  # Too long
            ],
            "provider_npi": [
                "1234567890",
                "ABC123",  # Invalid NPI (should be numeric)
                "12345",  # Too short
                "",  # Missing
                "1234567899",
            ],
        }
    )


def get_clean_medications_data() -> pd.DataFrame:
    """
    Generate clean medication order data.

    Returns:
        DataFrame with valid medication records
    """
    return pd.DataFrame(
        {
            "order_id": ["ORD001", "ORD002", "ORD003", "ORD004", "ORD005"],
            "patient_id": ["PAT001", "PAT002", "PAT003", "PAT004", "PAT005"],
            "medication_name": [
                "Lisinopril",
                "Metformin",
                "Atorvastatin",
                "Amlodipine",
                "Omeprazole",
            ],
            "dosage": ["10mg", "500mg", "20mg", "5mg", "20mg"],
            "frequency": ["Daily", "Twice Daily", "Daily", "Daily", "Daily"],
            "order_date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
            "prescriber_npi": [
                "1111111111",
                "2222222222",
                "3333333333",
                "4444444444",
                "5555555555",
            ],
            "quantity": [30, 60, 30, 30, 30],
        }
    )


def get_dirty_medications_data() -> pd.DataFrame:
    """
    Generate medication data with realistic data quality issues.

    Common issues:
    - Numeric fields as strings or invalid
    - Dosage in inconsistent formats
    - Very long free-text medication names
    - Invalid dates
    - Negative or extreme quantities

    Returns:
        DataFrame with problematic medication records
    """
    return pd.DataFrame(
        {
            "order_id": ["ORD101", "ORD102", "ORD103", "ORD104", "ORD105"],
            "patient_id": ["PAT101", "PAT102", "PAT103", "UNKNOWN", "PAT105"],
            "medication_name": [
                "Lisinopril",
                "Med\x00Name",  # NULL byte
                "A" * 500000,  # Extremely long (copy-paste error)
                "Aspirin 81mg enteric coated tablet for cardiovascular protection "
                + "to be taken once daily with food in the morning" * 100,  # Long description
                "Medication😊",  # Emoji
            ],
            "dosage": [
                "10mg",
                "invalid dosage",  # Non-standard format
                "",  # Missing
                "10000000000000000000mg",  # Unrealistic dosage
                "5",  # Missing unit
            ],
            "frequency": [
                "Daily",
                "q.d.",  # Medical abbreviation (inconsistent)
                "As needed for pain when experiencing discomfort" * 50,  # Too long
                "",  # Missing
                "Daily",
            ],
            "order_date": [
                "2024-01-01",
                "2025-12-31",  # Future date
                "invalid-date",
                "2024-02-30",  # Invalid date
                "",  # Missing
            ],
            "prescriber_npi": [
                "1111111111",
                "NOT_A_NUMBER",  # Invalid
                "",  # Missing
                "12345",  # Too short
                "9999999999",
            ],
            "quantity": [
                30,
                -10,  # Negative (invalid)
                999999999999999999,  # Extremely large
                0,  # Zero (questionable)
                30,
            ],
        }
    )


def get_ehr_schema_v1() -> dict[str, type]:
    """
    Get the initial EHR schema (version 1).

    This represents the schema before an EMR system upgrade.

    Returns:
        Schema dictionary mapping column names to types
    """
    return {
        "patient_id": str,
        "mrn": str,
        "first_name": str,
        "last_name": str,
        "date_of_birth": str,
        "gender": str,
        "ssn": str,
        "phone": str,
    }


def get_ehr_schema_v2() -> dict[str, type]:
    """
    Get the updated EHR schema (version 2) after EMR upgrade.

    New fields added:
    - email: Patient email address
    - preferred_language: Language preference
    - emergency_contact: Emergency contact info

    This simulates schema drift from an EMR system upgrade.

    Returns:
        Schema dictionary with new fields
    """
    return {
        "patient_id": str,
        "mrn": str,
        "first_name": str,
        "last_name": str,
        "date_of_birth": str,
        "gender": str,
        "ssn": str,
        "phone": str,
        # New fields from EMR upgrade
        "email": str,
        "preferred_language": str,
        "emergency_contact": str,
    }


def get_patients_with_new_fields() -> pd.DataFrame:
    """
    Generate patient data with new fields from EMR upgrade.

    Simulates schema drift scenario.

    Returns:
        DataFrame with additional columns
    """
    base_data = get_clean_patients_data()
    # Add new columns
    base_data["email"] = [
        "john.doe@email.com",
        "jane.smith@email.com",
        "alice.j@email.com",
        "bob.w@email.com",
        "charlie.b@email.com",
    ]
    base_data["preferred_language"] = ["English", "English", "Spanish", "English", "English"]
    base_data["emergency_contact"] = [
        "Jane Doe (555-0201)",
        "John Smith (555-0202)",
        "Bob Johnson (555-0203)",
        "Alice Williams (555-0204)",
        "Eve Brown (555-0205)",
    ]
    return base_data


def get_mixed_quality_ehr_data() -> dict[str, Any]:
    """
    Generate a mixed dataset with both clean and dirty records.

    This simulates a realistic production scenario where most data is clean
    but some records have issues.

    Returns:
        Dictionary with separate clean and dirty DataFrames
    """
    return {
        "patients_clean": get_clean_patients_data(),
        "patients_dirty": get_dirty_patients_data(),
        "encounters_clean": get_clean_encounters_data(),
        "encounters_dirty": get_dirty_encounters_data(),
        "medications_clean": get_clean_medications_data(),
        "medications_dirty": get_dirty_medications_data(),
    }
