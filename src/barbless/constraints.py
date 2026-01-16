"""
Data constraints and validation rules for production data quality.

Provides constraint classes for validating numeric precision, string content,
and database-specific limits that go beyond basic Python type checking.
"""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any


@dataclass
class NumericConstraints:
    """Constraints for numeric values (int, float, Decimal)."""

    precision: int | None = None  # Total number of digits (e.g., 38 for DECIMAL(38,2))
    scale: int | None = None  # Digits after decimal point
    min_value: int | float | None = None  # Minimum allowed value
    max_value: int | float | None = None  # Maximum allowed value

    def validate(self, value: Any) -> tuple[bool, str | None]:
        """
        Validate a numeric value against constraints.

        Args:
            value: The value to validate

        Returns:
            Tuple of (is_valid, error_message)
            error_message is None if valid
        """
        # Convert to Decimal for precise validation
        try:
            if isinstance(value, bool):
                # bool is subclass of int, but we don't want to validate it here
                return False, "Expected numeric value, got bool"

            decimal_value = Decimal(str(value))
        except (ValueError, InvalidOperation, TypeError):
            return False, f"Cannot convert '{value}' to numeric"

        # Check precision (total digits)
        if self.precision is not None:
            # Get total number of digits (excluding sign and decimal point)
            _sign, digits, exponent = decimal_value.as_tuple()
            total_digits = len(digits)

            if total_digits > self.precision:
                return (
                    False,
                    f"Precision {total_digits} exceeds maximum {self.precision} (value: {value})",
                )

        # Check scale (digits after decimal)
        if self.scale is not None:
            _sign, _digits, exponent = decimal_value.as_tuple()
            # Exponent is negative for decimal places, handle as int
            exp_value = int(exponent) if isinstance(exponent, int) else 0
            actual_scale = -exp_value if exp_value < 0 else 0

            if actual_scale > self.scale:
                return (
                    False,
                    f"Scale {actual_scale} exceeds maximum {self.scale} (value: {value})",
                )

        # Check min value
        if self.min_value is not None and decimal_value < Decimal(str(self.min_value)):
            return (
                False,
                f"Value {value} is less than minimum {self.min_value}",
            )

        # Check max value
        if self.max_value is not None and decimal_value > Decimal(str(self.max_value)):
            return (
                False,
                f"Value {value} exceeds maximum {self.max_value}",
            )

        return True, None


@dataclass
class StringConstraints:
    """Constraints for string values."""

    max_length: int | None = None  # Maximum string length
    forbidden_chars: list[str] | None = None  # Characters that invalidate the string
    strip_whitespace: bool = False  # Whether to strip before validation

    def validate(self, value: Any) -> tuple[bool, str | None]:
        """
        Validate a string value against constraints.

        Args:
            value: The value to validate

        Returns:
            Tuple of (is_valid, error_message)
            error_message is None if valid
        """
        # Convert to string
        str_value = str(value)

        # Strip whitespace if requested
        if self.strip_whitespace:
            str_value = str_value.strip()

        # Check max length
        if self.max_length is not None and len(str_value) > self.max_length:
            return (
                False,
                f"String length {len(str_value)} exceeds maximum {self.max_length}",
            )

        # Check for forbidden characters
        if self.forbidden_chars:
            for char in self.forbidden_chars:
                if char in str_value:
                    # Create readable representation
                    char_repr = repr(char) if ord(char) < 32 else char
                    return (
                        False,
                        f"String contains forbidden character: {char_repr}",
                    )

        return True, None


@dataclass
class DateTimeConstraints:
    """Constraints for datetime values."""

    min_date: datetime | None = None  # Minimum allowed date
    max_date: datetime | None = None  # Maximum allowed date
    require_timezone: bool = False  # Whether timezone info is required

    def validate(self, value: Any) -> tuple[bool, str | None]:
        """
        Validate a datetime value against constraints.

        Args:
            value: The value to validate

        Returns:
            Tuple of (is_valid, error_message)
            error_message is None if valid
        """
        if not isinstance(value, datetime):
            return False, f"Expected datetime, got {type(value).__name__}"

        # Check timezone requirement
        if self.require_timezone and value.tzinfo is None:
            return False, "Datetime must include timezone information"

        # Check min date
        if self.min_date is not None and value < self.min_date:
            return (
                False,
                f"Date {value} is before minimum {self.min_date}",
            )

        # Check max date
        if self.max_date is not None and value > self.max_date:
            return (
                False,
                f"Date {value} is after maximum {self.max_date}",
            )

        return True, None


# Common problematic characters for data pipelines
EOF_CHAR = "\x1a"  # End-of-file character (Ctrl-Z)
NULL_BYTE = "\x00"  # NULL byte
CONTROL_CHARS = [chr(i) for i in range(32) if i not in (9, 10, 13)]  # Exclude tab, LF, CR


def get_common_forbidden_chars() -> list[str]:
    """
    Get list of commonly problematic characters in data pipelines.

    Returns:
        List of characters that commonly cause issues:
        - EOF character (\x1a)
        - NULL byte (\x00)
        - Control characters (excluding tab, LF, CR)
    """
    return [EOF_CHAR, NULL_BYTE, *CONTROL_CHARS]


# Database-specific constraint profiles
class DatabaseProfile:
    """Base class for database-specific constraint profiles."""

    @staticmethod
    def get_numeric_constraints() -> NumericConstraints:
        """Get default numeric constraints for this database."""
        raise NotImplementedError

    @staticmethod
    def get_string_constraints() -> StringConstraints:
        """Get default string constraints for this database."""
        raise NotImplementedError


class SnowflakeProfile(DatabaseProfile):
    """Constraint profile for Snowflake data warehouse."""

    # Snowflake limits: https://docs.snowflake.com/en/sql-reference/data-types-numeric
    MAX_DECIMAL_PRECISION = 38
    MAX_DECIMAL_SCALE = 37
    MAX_VARCHAR_LENGTH = 16777216  # 16 MB

    # Integer limits
    INT_MIN = -(2**63)
    INT_MAX = 2**63 - 1

    @staticmethod
    def get_numeric_constraints() -> NumericConstraints:
        """Get Snowflake DECIMAL constraints."""
        return NumericConstraints(
            precision=SnowflakeProfile.MAX_DECIMAL_PRECISION,
            scale=SnowflakeProfile.MAX_DECIMAL_SCALE,
            min_value=None,  # Can be set per-field
            max_value=None,
        )

    @staticmethod
    def get_string_constraints() -> StringConstraints:
        """Get Snowflake VARCHAR constraints."""
        return StringConstraints(
            max_length=SnowflakeProfile.MAX_VARCHAR_LENGTH,
            forbidden_chars=get_common_forbidden_chars(),
        )


class BigQueryProfile(DatabaseProfile):
    """Constraint profile for Google BigQuery."""

    # BigQuery limits: https://cloud.google.com/bigquery/docs/reference/standard-sql/data-types
    MAX_NUMERIC_PRECISION = 38
    MAX_NUMERIC_SCALE = 9
    MAX_BIGNUMERIC_PRECISION = 76
    MAX_BIGNUMERIC_SCALE = 38

    @staticmethod
    def get_numeric_constraints(use_bignumeric: bool = False) -> NumericConstraints:
        """Get BigQuery NUMERIC or BIGNUMERIC constraints."""
        if use_bignumeric:
            return NumericConstraints(
                precision=BigQueryProfile.MAX_BIGNUMERIC_PRECISION,
                scale=BigQueryProfile.MAX_BIGNUMERIC_SCALE,
            )
        else:
            return NumericConstraints(
                precision=BigQueryProfile.MAX_NUMERIC_PRECISION,
                scale=BigQueryProfile.MAX_NUMERIC_SCALE,
            )

    @staticmethod
    def get_string_constraints() -> StringConstraints:
        """Get BigQuery STRING constraints."""
        # BigQuery STRING has no explicit length limit, but we set a practical limit
        return StringConstraints(
            max_length=None,  # No hard limit
            forbidden_chars=[NULL_BYTE],  # BigQuery rejects NULL bytes
        )


class RedshiftProfile(DatabaseProfile):
    """Constraint profile for Amazon Redshift."""

    # Redshift limits: https://docs.aws.amazon.com/redshift/latest/dg/r_Numeric_types201.html
    MAX_DECIMAL_PRECISION = 38
    MAX_DECIMAL_SCALE = 37
    MAX_VARCHAR_LENGTH = 65535

    @staticmethod
    def get_numeric_constraints() -> NumericConstraints:
        """Get Redshift DECIMAL constraints."""
        return NumericConstraints(
            precision=RedshiftProfile.MAX_DECIMAL_PRECISION,
            scale=RedshiftProfile.MAX_DECIMAL_SCALE,
        )

    @staticmethod
    def get_string_constraints() -> StringConstraints:
        """Get Redshift VARCHAR constraints."""
        return StringConstraints(
            max_length=RedshiftProfile.MAX_VARCHAR_LENGTH,
            forbidden_chars=get_common_forbidden_chars(),
        )


# Profile registry for easy lookup
DATABASE_PROFILES: dict[str, type[DatabaseProfile]] = {
    "snowflake": SnowflakeProfile,
    "bigquery": BigQueryProfile,
    "redshift": RedshiftProfile,
}


def get_database_profile(name: str) -> type[DatabaseProfile]:
    """
    Get a database profile by name.

    Args:
        name: Database name ("snowflake", "bigquery", "redshift")

    Returns:
        DatabaseProfile class

    Raises:
        ValueError: If database profile not found
    """
    name_lower = name.lower()
    if name_lower not in DATABASE_PROFILES:
        raise ValueError(
            f"Unknown database profile: {name}. Available: {', '.join(DATABASE_PROFILES.keys())}"
        )
    return DATABASE_PROFILES[name_lower]
