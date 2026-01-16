"""
End-to-end tests for multi-stage pipeline with Barbless guards.

Tests realistic ETL pipelines (Extract → Transform → Load) with quarantine at each stage.
Validates data flow, quarantine isolation, XCom serialization, and task failure propagation.
"""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from barbless.guard import guard


@pytest.fixture
def temp_quarantine_db() -> Path:
    """Create a temporary DuckDB database for quarantine data across all stages."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "multi_stage_quarantine.duckdb"
        yield db_path


@pytest.fixture
def temp_schema_dir() -> Path:
    """Create a temporary directory for schema storage."""
    with tempfile.TemporaryDirectory() as tmpdir:
        schema_dir = Path(tmpdir)
        yield schema_dir


class MockTaskInstance:
    """Mock Airflow TaskInstance for testing."""

    def __init__(self, run_id: str):
        self.run_id = run_id


class TestMultiStagePipelineE2E:
    """End-to-end tests for multi-stage ETL pipeline with Barbless."""

    def test_three_stage_pipeline_with_clean_data(
        self, temp_quarantine_db, temp_schema_dir
    ) -> None:
        """Test complete Extract → Transform → Load pipeline with all clean data."""
        run_id = "clean_pipeline_run_001"
        ti = MockTaskInstance(run_id)

        # Stage 1: Extract
        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "extract_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/extract_quarantine",
        )
        def extract_task(ti: MockTaskInstance) -> pd.DataFrame:
            """Extract raw data from source."""
            return pd.DataFrame(
                {
                    "id": [1, 2, 3, 4, 5],
                    "name": ["Alice", "Bob", "Charlie", "Diana", "Eve"],
                    "raw_value": ["100", "200", "300", "400", "500"],
                }
            )

        # Stage 2: Transform
        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "transform_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/transform_quarantine",
        )
        def transform_task(data: pd.DataFrame, ti: MockTaskInstance) -> pd.DataFrame:
            """Transform data: convert raw_value to int, add calculated field."""
            transformed = data.copy()
            transformed["value"] = transformed["raw_value"].astype(int)
            transformed["value_doubled"] = transformed["value"] * 2
            transformed.drop("raw_value", axis=1, inplace=True)
            return transformed

        # Stage 3: Load
        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "load_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/load_quarantine",
        )
        def load_task(data: pd.DataFrame, ti: MockTaskInstance) -> pd.DataFrame:
            """Load data (in real pipeline, this would write to warehouse)."""
            # In real scenario, would write to warehouse here
            # For test, just validate and return
            return data

        # Execute pipeline
        extract_data = extract_task(ti=ti)
        assert len(extract_data) == 5

        transform_data = transform_task(extract_data, ti=ti)
        assert len(transform_data) == 5
        assert "value" in transform_data.columns
        assert "value_doubled" in transform_data.columns

        load_data = load_task(transform_data, ti=ti)
        assert len(load_data) == 5

        # Verify no quarantine data at any stage
        import duckdb

        conn = duckdb.connect(str(temp_quarantine_db))

        # Check all quarantine tables are empty
        for table in ["extract_quarantine", "transform_quarantine", "load_quarantine"]:
            # Check if table exists
            tables = conn.execute(
                f"SELECT name FROM sqlite_master WHERE type='table' AND name='{table}'"
            ).fetchall()
            if tables:
                count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                assert count == 0, f"Expected no quarantine data in {table}, found {count} rows"

        conn.close()

    def test_extract_stage_quarantines_malformed_source_data(
        self, temp_quarantine_db, temp_schema_dir
    ) -> None:
        """Test that extract stage catches and quarantines malformed source data."""
        run_id = "extract_quarantine_run_001"
        ti = MockTaskInstance(run_id)

        # First run: establish schema with clean data
        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "extract_malformed_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/extract_malformed",
        )
        def extract_task(ti: MockTaskInstance) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "id": [1, 2, 3],
                    "name": ["Alice", "Bob", "Charlie"],
                    "value": [100, 200, 300],
                }
            )

        # Establish schema
        clean_data = extract_task(ti=ti)
        assert len(clean_data) == 3

        # Second run: malformed data (wrong type for 'value')
        run_id_2 = "extract_quarantine_run_002"
        ti_2 = MockTaskInstance(run_id_2)

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "extract_malformed_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/extract_malformed",
        )
        def extract_task_malformed(ti: MockTaskInstance) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "id": [1, 2, 3, 4],
                    "name": ["Alice", "Bob", "Charlie", "Diana"],
                    "value": [
                        100,
                        "INVALID_STRING",
                        300,
                        400,
                    ],  # Row 2 has wrong type
                }
            )

        result = extract_task_malformed(ti=ti_2)

        # Should have quarantined 1 row (invalid value)
        assert len(result) == 3  # Only valid rows returned

        # Verify quarantine contains the bad row
        import duckdb

        conn = duckdb.connect(str(temp_quarantine_db))
        quarantine_df = conn.execute("SELECT * FROM extract_malformed").fetchdf()
        conn.close()

        assert len(quarantine_df) == 1
        assert quarantine_df["name"].iloc[0] == "Bob"
        assert quarantine_df["value"].iloc[0] == "INVALID_STRING"  # Stored as VARCHAR

    def test_transform_stage_quarantines_calculation_errors(
        self, temp_quarantine_db, temp_schema_dir
    ) -> None:
        """Test that transform stage catches and quarantines calculation errors."""
        run_id = "transform_error_run_001"
        ti = MockTaskInstance(run_id)

        # First run: establish schema
        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "transform_error_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/transform_errors",
        )
        def transform_task(ti: MockTaskInstance) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "id": [1, 2, 3],
                    "amount": [100, 200, 300],
                    "quantity": [10, 20, 30],
                }
            )

        clean_data = transform_task(ti=ti)
        assert len(clean_data) == 3

        # Second run: data that causes calculation issues
        run_id_2 = "transform_error_run_002"
        ti_2 = MockTaskInstance(run_id_2)

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "transform_error_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/transform_errors",
        )
        def transform_task_with_errors(ti: MockTaskInstance) -> pd.DataFrame:
            # Simulate transform that produces invalid data types
            return pd.DataFrame(
                {
                    "id": [1, 2, 3, 4],
                    "amount": [100, 200, "INVALID", 400],  # Row 3 has wrong type
                    "quantity": [10, 20, 30, 40],
                }
            )

        result = transform_task_with_errors(ti=ti_2)

        # Should have quarantined row with invalid amount
        assert len(result) == 3

        # Verify quarantine
        import duckdb

        conn = duckdb.connect(str(temp_quarantine_db))
        quarantine_df = conn.execute("SELECT * FROM transform_errors").fetchdf()
        conn.close()

        assert len(quarantine_df) == 1
        assert quarantine_df["id"].iloc[0] == "3"
        assert quarantine_df["amount"].iloc[0] == "INVALID"

    def test_load_stage_quarantines_constraint_violations(
        self, temp_quarantine_db, temp_schema_dir
    ) -> None:
        """Test that load stage catches and quarantines database constraint violations."""
        run_id = "load_constraint_run_001"
        ti = MockTaskInstance(run_id)

        # First run: establish schema
        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "load_constraint_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/load_constraints",
        )
        def load_task(ti: MockTaskInstance) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "customer_id": [1, 2, 3],
                    "order_total": [100.50, 200.75, 300.25],
                    "status": ["completed", "completed", "pending"],
                }
            )

        clean_data = load_task(ti=ti)
        assert len(clean_data) == 3

        # Second run: data with constraint violations (wrong type for order_total)
        run_id_2 = "load_constraint_run_002"
        ti_2 = MockTaskInstance(run_id_2)

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "load_constraint_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/load_constraints",
        )
        def load_task_with_violations(ti: MockTaskInstance) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "customer_id": [1, 2, 3],
                    "order_total": [100.50, "INVALID_TOTAL", 300.25],  # Type violation
                    "status": ["completed", "completed", "pending"],
                }
            )

        result = load_task_with_violations(ti=ti_2)

        # Should have quarantined row with invalid order_total
        assert len(result) == 2

        # Verify quarantine
        import duckdb

        conn = duckdb.connect(str(temp_quarantine_db))
        quarantine_df = conn.execute("SELECT * FROM load_constraints").fetchdf()
        conn.close()

        assert len(quarantine_df) == 1
        assert quarantine_df["customer_id"].iloc[0] == "2"
        assert quarantine_df["order_total"].iloc[0] == "INVALID_TOTAL"

    def test_quarantine_isolation_per_stage(self, temp_quarantine_db, temp_schema_dir) -> None:
        """Test that each stage has isolated quarantine destinations."""
        run_id = "isolation_test_run_001"
        ti = MockTaskInstance(run_id)

        # Create guards for all three stages
        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "isolation_extract_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/isolation_extract",
        )
        def extract(ti: MockTaskInstance) -> pd.DataFrame:
            return pd.DataFrame({"id": [1, 2], "value": [100, 200]})

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "isolation_transform_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/isolation_transform",
        )
        def transform(data: pd.DataFrame, ti: MockTaskInstance) -> pd.DataFrame:
            return pd.DataFrame({"id": [1, 2], "value": [100, 200], "doubled": [200, 400]})

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "isolation_load_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/isolation_load",
        )
        def load(data: pd.DataFrame, ti: MockTaskInstance) -> pd.DataFrame:
            return data

        # First run: establish schemas
        extract_data = extract(ti=ti)
        transform_data = transform(extract_data, ti=ti)
        load(transform_data, ti=ti)

        # Second run: introduce errors at each stage
        run_id_2 = "isolation_test_run_002"
        ti_2 = MockTaskInstance(run_id_2)

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "isolation_extract_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/isolation_extract",
        )
        def extract_with_error(ti: MockTaskInstance) -> pd.DataFrame:
            return pd.DataFrame(
                {"id": [1, 2, 3], "value": [100, "BAD_EXTRACT", 300]}  # Error in extract
            )

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "isolation_transform_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/isolation_transform",
        )
        def transform_with_error(data: pd.DataFrame, ti: MockTaskInstance) -> pd.DataFrame:
            # Add error in transform
            result = data.copy()
            result["doubled"] = ["BAD_TRANSFORM"] * len(data)  # Wrong type
            return result

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "isolation_load_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/isolation_load",
        )
        def load_with_error(data: pd.DataFrame, ti: MockTaskInstance) -> pd.DataFrame:
            # Add error in load
            result = data.copy()
            result.loc[0, "id"] = "BAD_LOAD"  # Wrong type for id
            return result

        # Execute pipeline with errors
        extract_result = extract_with_error(ti=ti_2)
        assert len(extract_result) == 2  # 1 row quarantined

        transform_result = transform_with_error(extract_result, ti=ti_2)
        assert len(transform_result) == 0  # All rows quarantined (wrong type)

        # Can't run load since transform returned empty DataFrame
        # But we can verify quarantine isolation

        import duckdb

        conn = duckdb.connect(str(temp_quarantine_db))

        # Extract quarantine should have 1 row
        extract_q = conn.execute("SELECT * FROM isolation_extract").fetchdf()
        assert len(extract_q) == 1
        assert extract_q["value"].iloc[0] == "BAD_EXTRACT"

        # Transform quarantine should have 2 rows (both failed doubled column type check)
        transform_q = conn.execute("SELECT * FROM isolation_transform").fetchdf()
        assert len(transform_q) == 2
        assert all(transform_q["doubled"] == "BAD_TRANSFORM")

        # Load quarantine should be empty (we didn't execute load stage)
        load_q_tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='isolation_load'"
        ).fetchall()
        if load_q_tables:
            load_q = conn.execute("SELECT * FROM isolation_load").fetchdf()
            assert len(load_q) == 0

        conn.close()

    def test_data_flow_preserves_types_between_stages(
        self, temp_quarantine_db, temp_schema_dir
    ) -> None:
        """Test that data types are preserved correctly when flowing between stages."""
        run_id = "type_preservation_run_001"
        ti = MockTaskInstance(run_id)

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "type_extract_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/type_extract",
        )
        def extract(ti: MockTaskInstance) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "int_col": [1, 2, 3],
                    "float_col": [1.1, 2.2, 3.3],
                    "str_col": ["a", "b", "c"],
                    "bool_col": [True, False, True],
                }
            )

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "type_transform_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/type_transform",
        )
        def transform(data: pd.DataFrame, ti: MockTaskInstance) -> pd.DataFrame:
            # Verify types from extract are preserved
            assert data["int_col"].dtype == "int64"
            assert data["float_col"].dtype == "float64"
            assert data["str_col"].dtype == object
            assert data["bool_col"].dtype == "bool"
            return data

        # Execute
        extract_data = extract(ti=ti)
        transform_data = transform(extract_data, ti=ti)

        # Verify final types
        assert transform_data["int_col"].dtype == "int64"
        assert transform_data["float_col"].dtype == "float64"
        assert transform_data["str_col"].dtype == object
        assert transform_data["bool_col"].dtype == "bool"

    def test_multiple_runs_tracked_separately_per_stage(
        self, temp_quarantine_db, temp_schema_dir
    ) -> None:
        """Test that multiple DAG runs are tracked separately at each stage."""

        # First run: establish schemas
        run_id_1 = "multi_run_001"
        ti_1 = MockTaskInstance(run_id_1)

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "multi_run_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/multi_run_quarantine",
        )
        def process_data(run_num: int, ti: MockTaskInstance) -> pd.DataFrame:
            return pd.DataFrame({"id": [1, 2, 3], "value": [10, 20, 30]})

        # Establish schema
        process_data(1, ti=ti_1)

        # Subsequent runs with errors
        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "multi_run_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/multi_run_quarantine",
        )
        def process_data_with_errors(run_num: int, ti: MockTaskInstance) -> pd.DataFrame:
            # Introduce different errors for different runs
            return pd.DataFrame(
                {
                    "id": [1, 2, 3],
                    "value": [10, f"ERROR_RUN_{run_num}", 30],  # Error in row 2
                }
            )

        # Execute multiple runs
        for i in range(2, 5):
            run_id = f"multi_run_{i:03d}"
            ti = MockTaskInstance(run_id)
            result = process_data_with_errors(i, ti=ti)
            assert len(result) == 2  # 1 row quarantined per run

        # Verify quarantine has data from all runs
        import duckdb

        conn = duckdb.connect(str(temp_quarantine_db))
        quarantine_df = conn.execute(
            "SELECT * FROM multi_run_quarantine ORDER BY _barbless_run_id"
        ).fetchdf()
        conn.close()

        assert len(quarantine_df) == 3  # 3 runs x 1 error each
        assert quarantine_df["_barbless_run_id"].unique().tolist() == [
            "multi_run_002",
            "multi_run_003",
            "multi_run_004",
        ]
        assert quarantine_df["value"].tolist() == ["ERROR_RUN_2", "ERROR_RUN_3", "ERROR_RUN_4"]

    def test_empty_dataframe_flow_between_stages(self, temp_quarantine_db, temp_schema_dir) -> None:
        """Test handling of empty DataFrames flowing between stages."""
        run_id = "empty_flow_run_001"
        ti = MockTaskInstance(run_id)

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "empty_extract_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/empty_extract",
        )
        def extract(ti: MockTaskInstance) -> pd.DataFrame:
            # First run: establish schema
            return pd.DataFrame({"id": [1, 2, 3], "value": [10, 20, 30]})

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "empty_transform_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/empty_transform",
        )
        def transform(data: pd.DataFrame, ti: MockTaskInstance) -> pd.DataFrame:
            # Just pass through
            return data

        # Establish schema
        extract_data = extract(ti=ti)
        transform(extract_data, ti=ti)

        # Second run: all data gets quarantined in extract
        run_id_2 = "empty_flow_run_002"
        ti_2 = MockTaskInstance(run_id_2)

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "empty_extract_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/empty_extract",
        )
        def extract_all_bad(ti: MockTaskInstance) -> pd.DataFrame:
            # All rows have wrong type
            return pd.DataFrame(
                {"id": ["BAD1", "BAD2", "BAD3"], "value": [10, 20, 30]}  # Wrong type for id
            )

        extract_result = extract_all_bad(ti=ti_2)
        assert len(extract_result) == 0  # All quarantined

        # Transform should handle empty DataFrame gracefully
        transform_result = transform(extract_result, ti=ti_2)
        assert len(transform_result) == 0
        assert isinstance(transform_result, pd.DataFrame)


class TestMultiStagePipelineSchemaEvolution:
    """Test schema evolution scenarios across pipeline stages."""

    def test_schema_drift_in_middle_stage(self, temp_quarantine_db, temp_schema_dir) -> None:
        """Test handling of schema drift that occurs in transform stage."""
        run_id = "drift_test_run_001"
        ti = MockTaskInstance(run_id)

        # First run: establish schemas
        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "drift_extract_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/drift_extract",
        )
        def extract(ti: MockTaskInstance) -> pd.DataFrame:
            return pd.DataFrame({"id": [1, 2, 3], "value": [10, 20, 30]})

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "drift_transform_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/drift_transform",
            on_drift="quarantine",
        )
        def transform(data: pd.DataFrame, ti: MockTaskInstance) -> pd.DataFrame:
            result = data.copy()
            result["calculated"] = result["value"] * 2
            return result

        # Establish schemas
        extract_data = extract(ti=ti)
        transform_data = transform(extract_data, ti=ti)
        assert "calculated" in transform_data.columns

        # Second run: transform adds a new column (schema drift)
        run_id_2 = "drift_test_run_002"
        ti_2 = MockTaskInstance(run_id_2)

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "drift_extract_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/drift_extract",
        )
        def extract_run2(ti: MockTaskInstance) -> pd.DataFrame:
            return pd.DataFrame({"id": [1, 2, 3], "value": [10, 20, 30]})

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "drift_transform_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/drift_transform",
            on_drift="quarantine",
        )
        def transform_with_new_column(data: pd.DataFrame, ti: MockTaskInstance) -> pd.DataFrame:
            result = data.copy()
            result["calculated"] = result["value"] * 2
            result["new_column"] = "new_value"  # Schema drift!
            return result

        extract_data_2 = extract_run2(ti=ti_2)
        transform_data_2 = transform_with_new_column(extract_data_2, ti=ti_2)

        # With on_drift="quarantine", all rows should be quarantined
        assert len(transform_data_2) == 0

        # Verify quarantine
        import duckdb

        conn = duckdb.connect(str(temp_quarantine_db))
        quarantine_df = conn.execute("SELECT * FROM drift_transform").fetchdf()
        conn.close()

        assert len(quarantine_df) == 3
        assert "_barbless_run_id" in quarantine_df.columns
        assert all(quarantine_df["_barbless_run_id"] == run_id_2)


class TestMultiStagePipelinePerformance:
    """Test performance characteristics of multi-stage pipelines."""

    def test_large_dataset_through_pipeline(self, temp_quarantine_db, temp_schema_dir) -> None:
        """Test that large datasets flow efficiently through multi-stage pipeline."""
        run_id = "large_pipeline_run_001"
        ti = MockTaskInstance(run_id)

        # Create pipeline with 100K rows
        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "large_extract_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/large_extract",
        )
        def extract(ti: MockTaskInstance) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "id": range(100_000),
                    "value": [i * 10 for i in range(100_000)],
                    "category": [["A", "B", "C"][i % 3] for i in range(100_000)],
                }
            )

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "large_transform_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/large_transform",
        )
        def transform(data: pd.DataFrame, ti: MockTaskInstance) -> pd.DataFrame:
            result = data.copy()
            result["value_doubled"] = result["value"] * 2
            return result

        @guard(
            schema="auto",
            schema_path=str(temp_schema_dir / "large_load_schema.yaml"),
            quarantine_to=f"duckdb://{temp_quarantine_db}/large_load",
        )
        def load(data: pd.DataFrame, ti: MockTaskInstance) -> pd.DataFrame:
            return data

        # Execute pipeline and measure (basic test - not timing)
        extract_data = extract(ti=ti)
        assert len(extract_data) == 100_000

        transform_data = transform(extract_data, ti=ti)
        assert len(transform_data) == 100_000

        load_data = load(transform_data, ti=ti)
        assert len(load_data) == 100_000

        # Verify no quarantine (all data clean)
        import duckdb

        conn = duckdb.connect(str(temp_quarantine_db))
        for table in ["large_extract", "large_transform", "large_load"]:
            tables = conn.execute(
                f"SELECT name FROM sqlite_master WHERE type='table' AND name='{table}'"
            ).fetchall()
            if tables:
                count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                assert count == 0
        conn.close()
