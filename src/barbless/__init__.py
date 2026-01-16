"""
Barbless - Production data quarantine for Airflow.

Catch bad data before it corrupts your warehouse - safely isolate problematic rows
for inspection while letting clean data flow through.
"""

from barbless.guard import guard

# Optional PyFlink native integration (requires apache-flink)
try:
    from barbless.flink import (
        FlinkUDFValidator,
        PyFlinkGuard,
        validate_table,
    )

    __all__ = ["FlinkUDFValidator", "PyFlinkGuard", "guard", "validate_table"]
except ImportError:
    # PyFlink not installed - only export guard decorator
    __all__ = ["guard"]

__version__ = "0.1.0"
