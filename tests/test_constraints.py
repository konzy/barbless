"""Tests for data constraints and validation rules."""

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from barbless.constraints import (
    CONTROL_CHARS,
    EOF_CHAR,
    NULL_BYTE,
    BigQueryProfile,
    DateTimeConstraints,
    NumericConstraints,
    RedshiftProfile,
    SnowflakeProfile,
    StringConstraints,
    get_common_forbidden_chars,
    get_database_profile,
)


class TestNumericConstraints:
    """Tests for NumericConstraints validation."""

    def test_validate_precision_within_limit(self) -> None:
        """Test that values within precision limit are valid."""
        constraints = NumericConstraints(precision=5)

        # 12345 has 5 digits - should be valid
        is_valid, error = constraints.validate(12345)
        assert is_valid
        assert error is None

    def test_validate_precision_exceeds_limit(self) -> None:
        """Test that values exceeding precision are invalid."""
        constraints = NumericConstraints(precision=5)

        # 123456 has 6 digits - should be invalid
        is_valid, error = constraints.validate(123456)
        assert not is_valid
        assert "Precision 6 exceeds maximum 5" in error

    def test_validate_decimal_precision(self) -> None:
        """Test precision validation for decimal numbers."""
        constraints = NumericConstraints(precision=10)

        # 12345.6789 has 9 total digits - valid
        is_valid, error = constraints.validate(Decimal("12345.6789"))
        assert is_valid
        assert error is None

        # 12345678901 has 11 digits - invalid
        is_valid, error = constraints.validate(Decimal("12345678901"))
        assert not is_valid
        assert "Precision 11 exceeds maximum 10" in error

    def test_validate_scale_within_limit(self) -> None:
        """Test that values within scale limit are valid."""
        constraints = NumericConstraints(scale=2)

        # 10.25 has scale of 2 - valid
        is_valid, error = constraints.validate(10.25)
        assert is_valid
        assert error is None

    def test_validate_scale_exceeds_limit(self) -> None:
        """Test that values exceeding scale are invalid."""
        constraints = NumericConstraints(scale=2)

        # 10.123 has scale of 3 - invalid
        is_valid, error = constraints.validate(10.123)
        assert not is_valid
        assert "Scale 3 exceeds maximum 2" in error

    def test_validate_precision_and_scale(self) -> None:
        """Test validation with both precision and scale constraints."""
        # Snowflake DECIMAL(38,2)
        constraints = NumericConstraints(precision=38, scale=2)

        # Valid: 36 digits before decimal, 2 after
        is_valid, _ = constraints.validate(Decimal("123456789012345678901234567890123456.12"))
        assert is_valid

        # Invalid: too many digits total
        is_valid, error = constraints.validate(
            Decimal("1234567890123456789012345678901234567890.12")
        )
        assert not is_valid
        assert "Precision" in error

    def test_validate_min_value(self) -> None:
        """Test minimum value constraint."""
        constraints = NumericConstraints(min_value=0)

        is_valid, _ = constraints.validate(10)
        assert is_valid

        is_valid, error = constraints.validate(-5)
        assert not is_valid
        assert "less than minimum" in error

    def test_validate_max_value(self) -> None:
        """Test maximum value constraint."""
        constraints = NumericConstraints(max_value=100)

        is_valid, _ = constraints.validate(50)
        assert is_valid

        is_valid, error = constraints.validate(150)
        assert not is_valid
        assert "exceeds maximum" in error

    def test_validate_min_and_max_value(self) -> None:
        """Test both min and max value constraints."""
        constraints = NumericConstraints(min_value=0, max_value=100)

        # Valid
        is_valid, _ = constraints.validate(50)
        assert is_valid

        # Too small
        is_valid, _ = constraints.validate(-10)
        assert not is_valid

        # Too large
        is_valid, _ = constraints.validate(150)
        assert not is_valid

    def test_validate_invalid_numeric_type(self) -> None:
        """Test that non-numeric values are rejected."""
        constraints = NumericConstraints(precision=10)

        is_valid, error = constraints.validate("not a number")
        assert not is_valid
        assert "Cannot convert" in error

    def test_validate_bool_rejected(self) -> None:
        """Test that bool values are rejected (bool is subclass of int)."""
        constraints = NumericConstraints(precision=5)

        is_valid, error = constraints.validate(True)
        assert not is_valid
        assert "Expected numeric value, got bool" in error

    def test_validate_string_numeric(self) -> None:
        """Test that string numbers can be validated."""
        constraints = NumericConstraints(precision=5, scale=2)

        # Valid string number
        is_valid, _ = constraints.validate("123.45")
        assert is_valid

        # Invalid - too many decimals
        is_valid, _ = constraints.validate("123.456")
        assert not is_valid


class TestStringConstraints:
    """Tests for StringConstraints validation."""

    def test_validate_max_length(self) -> None:
        """Test maximum length constraint."""
        constraints = StringConstraints(max_length=10)

        is_valid, _ = constraints.validate("short")
        assert is_valid

        is_valid, error = constraints.validate("this is way too long")
        assert not is_valid
        assert "String length" in error
        assert "exceeds maximum 10" in error

    def test_validate_forbidden_chars_eof(self) -> None:
        """Test detection of EOF character."""
        constraints = StringConstraints(forbidden_chars=[EOF_CHAR])

        # Valid string
        is_valid, _ = constraints.validate("normal text")
        assert is_valid

        # String with EOF character
        is_valid, error = constraints.validate(f"text with{EOF_CHAR}eof")
        assert not is_valid
        assert "forbidden character" in error

    def test_validate_forbidden_chars_null_byte(self) -> None:
        """Test detection of NULL byte."""
        constraints = StringConstraints(forbidden_chars=[NULL_BYTE])

        # Valid string
        is_valid, _ = constraints.validate("clean data")
        assert is_valid

        # String with NULL byte
        is_valid, error = constraints.validate(f"bad{NULL_BYTE}data")
        assert not is_valid
        assert "forbidden character" in error

    def test_validate_multiple_forbidden_chars(self) -> None:
        """Test detection of multiple forbidden characters."""
        constraints = StringConstraints(forbidden_chars=[EOF_CHAR, NULL_BYTE])

        # Both should be caught
        is_valid, _ = constraints.validate(f"has{EOF_CHAR}eof")
        assert not is_valid

        is_valid, _ = constraints.validate(f"has{NULL_BYTE}null")
        assert not is_valid

    def test_validate_control_chars(self) -> None:
        """Test detection of control characters."""
        constraints = StringConstraints(forbidden_chars=CONTROL_CHARS)

        # Normal text with tab, LF, CR should be OK (they're excluded from CONTROL_CHARS)
        is_valid, _ = constraints.validate("text\twith\ntab and newline\r")
        assert is_valid

        # Control character (e.g., bell \x07)
        is_valid, _ = constraints.validate("text\x07with bell")
        assert not is_valid

    def test_validate_strip_whitespace(self) -> None:
        """Test whitespace stripping before validation."""
        constraints = StringConstraints(max_length=5, strip_whitespace=True)

        # After stripping, "text" is 4 chars - valid
        is_valid, _ = constraints.validate("  text  ")
        assert is_valid

        # Without stripping, would be 8 chars - but we strip first
        constraints_no_strip = StringConstraints(max_length=5, strip_whitespace=False)
        is_valid, _ = constraints_no_strip.validate("  text  ")
        assert not is_valid

    def test_validate_non_string_converts(self) -> None:
        """Test that non-string values are converted to string."""
        constraints = StringConstraints(max_length=10)

        # Numbers convert to strings
        is_valid, _ = constraints.validate(12345)
        assert is_valid

        # But still respect max_length
        is_valid, _ = constraints.validate(12345678901)  # 11 digits
        assert not is_valid


class TestDateTimeConstraints:
    """Tests for DateTimeConstraints validation."""

    def test_validate_min_date(self) -> None:
        """Test minimum date constraint."""
        min_date = datetime(2024, 1, 1, tzinfo=UTC)
        constraints = DateTimeConstraints(min_date=min_date)

        # Valid - after min_date
        is_valid, _ = constraints.validate(datetime(2024, 6, 1, tzinfo=UTC))
        assert is_valid

        # Invalid - before min_date
        is_valid, error = constraints.validate(datetime(2023, 12, 1, tzinfo=UTC))
        assert not is_valid
        assert "before minimum" in error

    def test_validate_max_date(self) -> None:
        """Test maximum date constraint."""
        max_date = datetime(2024, 12, 31, tzinfo=UTC)
        constraints = DateTimeConstraints(max_date=max_date)

        # Valid - before max_date
        is_valid, _ = constraints.validate(datetime(2024, 6, 1, tzinfo=UTC))
        assert is_valid

        # Invalid - after max_date
        is_valid, error = constraints.validate(datetime(2025, 1, 1, tzinfo=UTC))
        assert not is_valid
        assert "after maximum" in error

    def test_validate_require_timezone(self) -> None:
        """Test timezone requirement."""
        constraints = DateTimeConstraints(require_timezone=True)

        # Valid - has timezone
        is_valid, _ = constraints.validate(datetime(2024, 1, 1, tzinfo=UTC))
        assert is_valid

        # Invalid - no timezone
        is_valid, error = constraints.validate(datetime(2024, 1, 1))
        assert not is_valid
        assert "must include timezone" in error

    def test_validate_no_timezone_requirement(self) -> None:
        """Test that timezone is not required by default."""
        constraints = DateTimeConstraints(require_timezone=False)

        # Both should be valid
        is_valid, _ = constraints.validate(datetime(2024, 1, 1))
        assert is_valid

        is_valid, _ = constraints.validate(datetime(2024, 1, 1, tzinfo=UTC))
        assert is_valid

    def test_validate_non_datetime_rejected(self) -> None:
        """Test that non-datetime values are rejected."""
        constraints = DateTimeConstraints()

        is_valid, error = constraints.validate("2024-01-01")
        assert not is_valid
        assert "Expected datetime" in error


class TestDatabaseProfiles:
    """Tests for database-specific constraint profiles."""

    def test_snowflake_numeric_constraints(self) -> None:
        """Test Snowflake numeric constraints."""
        constraints = SnowflakeProfile.get_numeric_constraints()

        assert constraints.precision == 38
        assert constraints.scale == 37

        # Valid Snowflake DECIMAL
        is_valid, _ = constraints.validate(Decimal("1.23456789012345678901234567890123456"))
        assert is_valid

        # Too many total digits
        is_valid, _ = constraints.validate(Decimal("1234567890123456789012345678901234567890"))
        assert not is_valid

    def test_snowflake_string_constraints(self) -> None:
        """Test Snowflake string constraints."""
        constraints = SnowflakeProfile.get_string_constraints()

        assert constraints.max_length == 16777216  # 16 MB

        # Should forbid common problematic chars
        is_valid, _ = constraints.validate(f"bad{NULL_BYTE}data")
        assert not is_valid

        is_valid, _ = constraints.validate(f"bad{EOF_CHAR}data")
        assert not is_valid

    def test_bigquery_numeric_constraints(self) -> None:
        """Test BigQuery NUMERIC constraints."""
        constraints = BigQueryProfile.get_numeric_constraints(use_bignumeric=False)

        assert constraints.precision == 38
        assert constraints.scale == 9

        # Valid BigQuery NUMERIC(38,9)
        is_valid, _ = constraints.validate(Decimal("12345678901234567890123456789.123456789"))
        assert is_valid

    def test_bigquery_bignumeric_constraints(self) -> None:
        """Test BigQuery BIGNUMERIC constraints."""
        constraints = BigQueryProfile.get_numeric_constraints(use_bignumeric=True)

        assert constraints.precision == 76
        assert constraints.scale == 38

        # BIGNUMERIC supports much larger precision
        is_valid, _ = constraints.validate(Decimal("1234567890123456789012345678901234567.12"))
        assert is_valid

    def test_bigquery_string_constraints(self) -> None:
        """Test BigQuery string constraints."""
        constraints = BigQueryProfile.get_string_constraints()

        # No explicit length limit
        assert constraints.max_length is None

        # Should forbid NULL bytes
        is_valid, _ = constraints.validate(f"bad{NULL_BYTE}data")
        assert not is_valid

        # EOF is OK in BigQuery (not in forbidden list)
        is_valid, _ = constraints.validate(f"data{EOF_CHAR}here")
        assert is_valid

    def test_redshift_numeric_constraints(self) -> None:
        """Test Redshift numeric constraints."""
        constraints = RedshiftProfile.get_numeric_constraints()

        assert constraints.precision == 38
        assert constraints.scale == 37

    def test_redshift_string_constraints(self) -> None:
        """Test Redshift string constraints."""
        constraints = RedshiftProfile.get_string_constraints()

        assert constraints.max_length == 65535

        # Should forbid common problematic chars
        is_valid, _ = constraints.validate(f"bad{NULL_BYTE}data")
        assert not is_valid


class TestDatabaseProfileLookup:
    """Tests for database profile registry."""

    def test_get_snowflake_profile(self) -> None:
        """Test retrieving Snowflake profile."""
        profile = get_database_profile("snowflake")
        assert profile == SnowflakeProfile

        # Case insensitive
        profile = get_database_profile("SNOWFLAKE")
        assert profile == SnowflakeProfile

    def test_get_bigquery_profile(self) -> None:
        """Test retrieving BigQuery profile."""
        profile = get_database_profile("bigquery")
        assert profile == BigQueryProfile

    def test_get_redshift_profile(self) -> None:
        """Test retrieving Redshift profile."""
        profile = get_database_profile("redshift")
        assert profile == RedshiftProfile

    def test_get_unknown_profile(self) -> None:
        """Test that unknown profile raises ValueError."""
        with pytest.raises(ValueError, match="Unknown database profile"):
            get_database_profile("unknown_db")


class TestCommonForbiddenChars:
    """Tests for common forbidden characters utility."""

    def test_get_common_forbidden_chars(self) -> None:
        """Test that common forbidden chars are returned."""
        chars = get_common_forbidden_chars()

        # Should include EOF, NULL, and control chars
        assert EOF_CHAR in chars
        assert NULL_BYTE in chars

        # Should have multiple control chars (excluding tab, LF, CR)
        # Total: EOF + NULL + (32 control chars - 3 allowed) = 31 chars
        assert len(chars) >= 30

    def test_control_chars_exclude_common_whitespace(self) -> None:
        """Test that control chars don't include tab, LF, CR."""
        # Tab, LF, CR should not be in CONTROL_CHARS
        assert "\t" not in CONTROL_CHARS  # Tab (9)
        assert "\n" not in CONTROL_CHARS  # LF (10)
        assert "\r" not in CONTROL_CHARS  # CR (13)

        # But other control chars should be present
        assert "\x00" in CONTROL_CHARS  # NULL
        assert "\x07" in CONTROL_CHARS  # Bell


class TestRealWorldEdgeCases:
    """Tests for real-world edge cases from production data issues."""

    def test_snowflake_decimal_precision_violation(self) -> None:
        """Test DECIMAL(42,0) exceeds Snowflake's max precision of 38."""
        constraints = SnowflakeProfile.get_numeric_constraints()

        # 42 digits - exceeds Snowflake limit
        huge_number = int("123456789012345678901234567890123456789012")
        is_valid, error = constraints.validate(huge_number)

        assert not is_valid
        assert "Precision 42 exceeds maximum 38" in error

    def test_csv_eof_character_corruption(self) -> None:
        """Test that CSV data with EOF character is caught."""
        # This is the actual character that caused Maya's 2018 outage
        constraints = SnowflakeProfile.get_string_constraints()

        # Simulated vendor feed with embedded EOF
        csv_row = f"John Doe,john@example.com,123 Main St{EOF_CHAR}Apt 4"
        is_valid, error = constraints.validate(csv_row)

        assert not is_valid
        assert "forbidden character" in error

    def test_null_byte_injection(self) -> None:
        """Test that NULL byte injection attempts are caught."""
        constraints = get_database_profile("snowflake").get_string_constraints()

        # Malicious data with NULL byte
        malicious_data = f"DROP TABLE users{NULL_BYTE}--"
        is_valid, _ = constraints.validate(malicious_data)

        assert not is_valid

    def test_utf8_emoji_in_varchar(self) -> None:
        """Test that UTF-8 emoji (4-byte chars) work correctly."""
        constraints = StringConstraints(max_length=20)

        # Emoji should be valid (not forbidden by default)
        is_valid, _ = constraints.validate("Hello 👋 World 🌍")
        assert is_valid

    def test_future_date_validation(self) -> None:
        """Test catching unrealistic future dates (common data quality issue)."""
        # Dates shouldn't be in year 2100 for most business data
        max_date = datetime(2100, 1, 1, tzinfo=UTC)
        constraints = DateTimeConstraints(max_date=max_date)

        # Valid
        is_valid, _ = constraints.validate(datetime(2025, 1, 1, tzinfo=UTC))
        assert is_valid

        # Invalid - clearly a data entry error (year 2999)
        is_valid, _ = constraints.validate(datetime(2999, 12, 31, tzinfo=UTC))
        assert not is_valid
