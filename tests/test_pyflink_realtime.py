"""
PyFlink real-time streaming tests with EHR data and Barbless integration.

Demonstrates how to use Barbless with PyFlink for:
1. Real-time stream processing of EHR data
2. Distributed validation using UDFs
3. Stream quarantine to multiple sinks
4. Cross-stream schema consistency
"""

from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from barbless.flink import (
    FlinkFilesystemSink,
    FlinkJDBCSink,
    FlinkUDFValidator,
    PyFlinkGuard,
)
from tests.test_realtime_ehr_e2e import FHIRTestClient, fhir_to_dataframe


class MockFlinkStreamingEnvironment:
    """Mock PyFlink streaming environment for testing real-time scenarios."""

    def __init__(self):
        self.table_env = Mock()
        self.streaming_env = Mock()
        self.sources = {}
        self.sinks = {}

    def create_streaming_source(self, source_name: str, schema: dict[str, Any]) -> Mock:
        """Create a mock streaming source (Kafka, Kinesis, etc.)."""
        source = Mock()

        # Mock schema
        mock_schema = Mock()
        mock_schema.get_field_names.return_value = list(schema.keys())

        def mock_get_field_data_type(field_name: str) -> Mock:
            field_type = Mock()
            logical_type = Mock()
            # Map Python types to Flink types
            python_type = schema[field_name]
            if python_type == str:
                logical_type.__class__.__name__ = "VarCharType"
            elif python_type == int:
                logical_type.__class__.__name__ = "BigIntType"
            elif python_type == float:
                logical_type.__class__.__name__ = "DoubleType"
            else:
                logical_type.__class__.__name__ = "VarCharType"

            field_type.get_logical_type.return_value = logical_type
            return field_type

        mock_schema.get_field_data_type = mock_get_field_data_type
        source.get_schema.return_value = mock_schema

        # Mock streaming operations
        source.select.return_value = source
        source.filter.return_value = source
        source.drop_columns.return_value = source
        source.window.return_value = source
        source.group_by.return_value = source

        self.sources[source_name] = source
        return source

    def create_streaming_sink(self, sink_name: str, sink_type: str = "kafka") -> Mock:
        """Create a mock streaming sink."""
        sink = Mock()
        sink.sink_type = sink_type
        self.sinks[sink_name] = sink
        return sink

    def simulate_stream_data(self, source_name: str, data: pd.DataFrame) -> None:
        """Simulate streaming data arrival."""
        if source_name in self.sources:
            source = self.sources[source_name]
            source.to_pandas.return_value = data


class TestPyFlinkRealTimeEHR:
    """Tests for PyFlink real-time EHR streaming with Barbless."""

    @pytest.fixture
    def flink_env(self) -> MockFlinkStreamingEnvironment:
        """Create mock PyFlink streaming environment."""
        return MockFlinkStreamingEnvironment()

    @pytest.fixture
    def fhir_client(self) -> FHIRTestClient:
        """Create FHIR test client."""
        return FHIRTestClient()

    @pytest.fixture
    def tmp_quarantine_dir(self, tmp_path: Path) -> Path:
        """Create temporary quarantine directory."""
        quarantine_dir = tmp_path / "stream_quarantine"
        quarantine_dir.mkdir()
        return quarantine_dir

    def test_real_time_patient_stream_validation(
        self, flink_env: MockFlinkStreamingEnvironment, fhir_client: FHIRTestClient
    ) -> None:
        """Test real-time patient stream with PyFlinkGuard validation."""
        # Define patient stream schema
        patient_schema = {
            "patient_id": str,
            "mrn": str,
            "family_name": str,
            "given_name": str,
            "gender": str,
            "birth_date": str,
            "resource_type": str,
        }

        # Create streaming source
        patient_stream = flink_env.create_streaming_source("patient_stream", patient_schema)

        # Get live FHIR data for simulation
        fhir_patients = fhir_client.get_patients(count=5)
        patient_df = fhir_to_dataframe(fhir_patients, "Patient")

        # Simulate streaming data
        flink_env.simulate_stream_data("patient_stream", patient_df)

        # Apply PyFlinkGuard validation to the stream
        guard = PyFlinkGuard(
            flink_env.table_env, schema=patient_schema, database_profile="snowflake"
        )

        _valid_stream, _invalid_stream = guard.validate(
            patient_stream, run_id="patient_stream_validation"
        )

        # Verify both streams were created
        assert flink_env.table_env.from_pandas.call_count == 2

        # Verify metadata was added
        calls = flink_env.table_env.from_pandas.call_args_list
        valid_df = calls[0][0][0]
        invalid_df = calls[1][0][0]

        assert "_barbless_run_id" in valid_df.columns
        assert "_barbless_validated_at" in valid_df.columns
        assert all(valid_df["_barbless_run_id"] == "patient_stream_validation")

        assert "_barbless_quarantined_at" in invalid_df.columns

    def test_streaming_udf_validation_with_constraints(
        self, flink_env: MockFlinkStreamingEnvironment
    ) -> None:
        """Test UDF-based validation in streaming context with database constraints."""
        # Setup mock PyFlink modules
        with patch.dict(
            "sys.modules", {"pyflink": Mock(), "pyflink.table": Mock(), "pyflink.table.udf": Mock()}
        ):
            # Mock DataTypes and UDF decorator
            import sys

            sys.modules["pyflink.table"].DataTypes = Mock()
            sys.modules["pyflink.table"].DataTypes.BOOLEAN = Mock(return_value="BOOLEAN")
            sys.modules["pyflink.table.udf"].udf = Mock(return_value=lambda func: func)

            # Define schema with Snowflake constraints
            constrained_schema = {
                "patient_id": {"type": str, "max_length": 50},
                "mrn": {"type": str, "max_length": 20, "forbidden_chars": ["\x00"]},
                "family_name": {"type": str, "max_length": 100, "forbidden_chars": ["\n", "\r"]},
                "age": {"type": int, "min_value": 0, "max_value": 150},
            }

            # Create streaming source
            patient_stream = flink_env.create_streaming_source(
                "constrained_stream",
                {k: v["type"] if isinstance(v, dict) else v for k, v in constrained_schema.items()},
            )

            # Create UDF validator
            validator = FlinkUDFValidator(flink_env.table_env)

            # Apply validation
            _valid_stream, _invalid_stream = validator.validate(patient_stream, constrained_schema)

            # Verify UDFs were registered
            assert flink_env.table_env.create_temporary_function.call_count == 3

            # Verify validation expressions were applied
            assert patient_stream.select.called
            assert patient_stream.filter.call_count == 2  # One for valid, one for invalid

    def test_multi_stream_ehr_pipeline_with_joins(
        self, flink_env: MockFlinkStreamingEnvironment, fhir_client: FHIRTestClient
    ) -> None:
        """Test multi-stream EHR pipeline with stream joins and validation."""
        # Define schemas for different EHR streams
        patient_schema = {"patient_id": str, "mrn": str, "family_name": str, "given_name": str}

        observation_schema = {
            "observation_id": str,
            "patient_id": str,
            "code": str,
            "value": float,
            "unit": str,
            "effective_date_time": str,
        }

        # Create streaming sources
        patient_stream = flink_env.create_streaming_source("patients", patient_schema)
        observation_stream = flink_env.create_streaming_source("observations", observation_schema)

        # Simulate streaming data
        fhir_patients = fhir_client.get_patients(count=3)
        patient_df = fhir_to_dataframe(fhir_patients, "Patient")

        # Get observations for first patient
        if len(fhir_patients) > 0:
            patient_id = fhir_patients[0]["id"]
            fhir_observations = fhir_client.get_observations(patient_id, count=2)
            observation_df = fhir_to_dataframe(fhir_observations, "Observation")
        else:
            observation_df = pd.DataFrame(columns=list(observation_schema.keys()))

        flink_env.simulate_stream_data("patients", patient_df)
        flink_env.simulate_stream_data("observations", observation_df)

        # Apply validation to both streams
        patient_guard = PyFlinkGuard(
            flink_env.table_env, schema=patient_schema, database_profile="snowflake"
        )

        observation_guard = PyFlinkGuard(
            flink_env.table_env, schema=observation_schema, database_profile="snowflake"
        )

        _valid_patients, _invalid_patients = patient_guard.validate(
            patient_stream, run_id="multi_stream_patients"
        )
        _valid_observations, _invalid_observations = observation_guard.validate(
            observation_stream, run_id="multi_stream_observations"
        )

        # Verify validation was applied to both streams
        assert flink_env.table_env.from_pandas.call_count == 4  # 2 streams x 2 outputs each

        # Mock stream join (would be actual join in real Flink)
        Mock()

        # In real scenario, you would join valid_patients and valid_observations
        # joined_stream = valid_patients.join(valid_observations).where("patients.patient_id = observations.patient_id")

    def test_streaming_quarantine_to_multiple_sinks(
        self, flink_env: MockFlinkStreamingEnvironment, tmp_quarantine_dir: Path
    ) -> None:
        """Test streaming quarantine data to multiple sinks (filesystem + database)."""
        # Create quarantine sinks
        fs_sink = FlinkFilesystemSink(
            flink_env.table_env,
            path=f"file://{tmp_quarantine_dir}/stream_quarantine/",
            format="parquet",
        )

        jdbc_sink = FlinkJDBCSink(
            flink_env.table_env,
            jdbc_url="jdbc:postgresql://localhost:5432/test_db",
            table_name="stream_quarantine",
            username="test_user",
            password="test_pass",
        )

        # Mock invalid data stream
        invalid_stream = Mock()
        invalid_stream.get_schema.return_value = Mock()
        invalid_stream.get_schema().get_field_names.return_value = ["patient_id", "error_reason"]

        def mock_get_field_data_type(field_name: str) -> Mock:
            field_type = Mock()
            field_type.__str__ = Mock(return_value="VARCHAR")
            return field_type

        invalid_stream.get_schema().get_field_data_type = mock_get_field_data_type

        # Mock execute_insert
        insert_result = Mock()
        insert_result.wait.return_value = None
        invalid_stream.execute_insert.return_value = insert_result

        # Write to both sinks
        fs_sink.write(invalid_stream, run_id="multi_sink_test")
        jdbc_sink.write(invalid_stream, run_id="multi_sink_test")

        # Verify both sinks were configured
        assert flink_env.table_env.execute_sql.call_count == 2

        # Verify filesystem sink configuration
        fs_create_sql = flink_env.table_env.execute_sql.call_args_list[0][0][0]
        assert "'connector' = 'filesystem'" in fs_create_sql
        assert "stream_quarantine" in fs_create_sql

        # Verify JDBC sink configuration
        jdbc_create_sql = flink_env.table_env.execute_sql.call_args_list[1][0][0]
        assert "'connector' = 'jdbc'" in jdbc_create_sql
        assert "postgresql" in jdbc_create_sql

    def test_windowed_stream_validation(self, flink_env: MockFlinkStreamingEnvironment) -> None:
        """Test validation on windowed streams (e.g., tumbling/sliding windows)."""
        # Setup streaming source with timestamp field
        vitals_schema = {
            "patient_id": str,
            "measurement_type": str,
            "value": float,
            "unit": str,
            "timestamp": str,
            "device_id": str,
        }

        vitals_stream = flink_env.create_streaming_source("vitals", vitals_schema)

        # Mock windowed stream operations
        windowed_stream = Mock()
        windowed_stream.get_schema = vitals_stream.get_schema
        windowed_stream.to_pandas.return_value = pd.DataFrame(
            {
                "patient_id": ["PAT001", "PAT002"],
                "measurement_type": ["heart_rate", "blood_pressure"],
                "value": [72.0, 120.0],
                "unit": ["bpm", "mmHg"],
                "timestamp": ["2024-01-01T10:00:00Z", "2024-01-01T10:01:00Z"],
                "device_id": ["DEV001", "DEV002"],
            }
        )

        # Apply validation to windowed stream
        guard = PyFlinkGuard(
            flink_env.table_env, schema=vitals_schema, database_profile="snowflake"
        )

        _valid_windowed, _invalid_windowed = guard.validate(
            windowed_stream, run_id="windowed_vitals"
        )

        # Verify validation was applied
        assert flink_env.table_env.from_pandas.call_count == 2

    def test_stream_schema_evolution_handling(
        self, flink_env: MockFlinkStreamingEnvironment
    ) -> None:
        """Test handling of schema evolution in streaming context."""
        # Initial schema
        initial_schema = {"patient_id": str, "measurement": str, "value": float}

        # Evolved schema (new field added)
        evolved_schema = {
            "patient_id": str,
            "measurement": str,
            "value": float,
            "confidence_score": float,  # New field
            "data_source": str,  # Another new field
        }

        vitals_stream = flink_env.create_streaming_source("evolving_vitals", initial_schema)

        # First validation with initial schema
        guard = PyFlinkGuard(flink_env.table_env, schema="auto", on_drift="quarantine")

        # Simulate initial data
        initial_data = pd.DataFrame(
            {"patient_id": ["PAT001"], "measurement": ["temperature"], "value": [98.6]}
        )

        vitals_stream.to_pandas.return_value = initial_data
        _valid_v1, _invalid_v1 = guard.validate(vitals_stream, run_id="schema_v1")

        # Simulate evolved data arriving in stream
        evolved_data = pd.DataFrame(
            {
                "patient_id": ["PAT002"],
                "measurement": ["temperature"],
                "value": [99.1],
                "confidence_score": [0.95],
                "data_source": ["sensor_v2"],
            }
        )

        # Create new stream source with evolved schema
        evolved_stream = flink_env.create_streaming_source("evolved_vitals", evolved_schema)
        evolved_stream.to_pandas.return_value = evolved_data

        # Validate evolved data - should detect drift
        _valid_v2, _invalid_v2 = guard.validate(evolved_stream, run_id="schema_v2")

        # Both validations should have run
        assert flink_env.table_env.from_pandas.call_count == 4

    def test_real_time_data_quality_monitoring(
        self, flink_env: MockFlinkStreamingEnvironment
    ) -> None:
        """Test real-time data quality monitoring with streaming metrics."""
        # Schema with quality constraints
        patient_schema = {
            "patient_id": {"type": str, "max_length": 50, "forbidden_chars": ["\x00"]},
            "age": {"type": int, "min_value": 0, "max_value": 150},
            "weight_kg": {"type": float, "min_value": 0.5, "max_value": 500.0},
        }

        patient_stream = flink_env.create_streaming_source(
            "quality_patients",
            {k: v["type"] if isinstance(v, dict) else v for k, v in patient_schema.items()},
        )

        # Simulate data with quality issues
        problematic_data = pd.DataFrame(
            {
                "patient_id": ["PAT001", "PAT\x00002", "PAT003"],  # One with null byte
                "age": [25, 200, 30],  # One over max age
                "weight_kg": [70.5, 80.2, -5.0],  # One negative weight
            }
        )

        patient_stream.to_pandas.return_value = problematic_data

        # Setup UDF validation for quality constraints
        with patch.dict(
            "sys.modules", {"pyflink": Mock(), "pyflink.table": Mock(), "pyflink.table.udf": Mock()}
        ):
            import sys

            sys.modules["pyflink.table"].DataTypes = Mock()
            sys.modules["pyflink.table"].DataTypes.BOOLEAN = Mock(return_value="BOOLEAN")
            sys.modules["pyflink.table.udf"].udf = Mock(return_value=lambda func: func)

            validator = FlinkUDFValidator(flink_env.table_env)
            _valid_stream, _invalid_stream = validator.validate(patient_stream, patient_schema)

            # Verify quality checks were applied
            assert flink_env.table_env.create_temporary_function.call_count == 3

            # Check that validation expressions were created
            assert patient_stream.select.called
            assert "barbless_validate_string_length" in str(patient_stream.select.call_args)
            assert "barbless_validate_forbidden_chars" in str(patient_stream.select.call_args)

    def test_cross_stream_consistency_validation(
        self, flink_env: MockFlinkStreamingEnvironment
    ) -> None:
        """Test consistency validation across multiple related streams."""
        # Patient master data stream
        patient_schema = {"patient_id": str, "mrn": str, "active": bool}
        patient_stream = flink_env.create_streaming_source("patients", patient_schema)

        # Encounter stream that references patients
        encounter_schema = {"encounter_id": str, "patient_id": str, "date": str}
        encounter_stream = flink_env.create_streaming_source("encounters", encounter_schema)

        # Simulate patient data
        patient_data = pd.DataFrame(
            {
                "patient_id": ["PAT001", "PAT002"],
                "mrn": ["MRN001", "MRN002"],
                "active": [True, True],
            }
        )

        # Simulate encounter data (including reference to non-existent patient)
        encounter_data = pd.DataFrame(
            {
                "encounter_id": ["ENC001", "ENC002", "ENC003"],
                "patient_id": ["PAT001", "PAT002", "PAT999"],  # PAT999 doesn't exist
                "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            }
        )

        patient_stream.to_pandas.return_value = patient_data
        encounter_stream.to_pandas.return_value = encounter_data

        # Validate both streams
        patient_guard = PyFlinkGuard(flink_env.table_env, schema=patient_schema)
        encounter_guard = PyFlinkGuard(flink_env.table_env, schema=encounter_schema)

        _valid_patients, _invalid_patients = patient_guard.validate(
            patient_stream, run_id="consistency_test"
        )
        _valid_encounters, _invalid_encounters = encounter_guard.validate(
            encounter_stream, run_id="consistency_test"
        )

        # In real scenario, would add referential integrity checks
        # This demonstrates the framework for cross-stream validation
        assert flink_env.table_env.from_pandas.call_count == 4


class TestStreamingPerformance:
    """Performance and scalability tests for streaming validation."""

    @pytest.fixture
    def flink_env(self) -> MockFlinkStreamingEnvironment:
        """Create mock PyFlink streaming environment."""
        return MockFlinkStreamingEnvironment()

    def test_high_throughput_stream_validation(
        self, flink_env: MockFlinkStreamingEnvironment
    ) -> None:
        """Test validation performance with high-throughput streams."""
        # Large schema with many fields
        large_schema = {f"field_{i}": str for i in range(50)}
        large_schema.update({f"numeric_{i}": float for i in range(20)})

        large_stream = flink_env.create_streaming_source("high_throughput", large_schema)

        # Simulate large batch of data
        large_data = pd.DataFrame(
            {
                col: [f"value_{i}" if col.startswith("field_") else float(i) for i in range(1000)]
                for col in large_schema
            }
        )

        large_stream.to_pandas.return_value = large_data

        # Apply validation
        guard = PyFlinkGuard(flink_env.table_env, schema=large_schema)
        _valid_stream, _invalid_stream = guard.validate(large_stream, run_id="performance_test")

        # Verify processing completed
        assert flink_env.table_env.from_pandas.call_count == 2

    def test_memory_efficient_validation(self, flink_env: MockFlinkStreamingEnvironment) -> None:
        """Test memory-efficient validation for large streams."""
        # Stream with potential memory issues
        memory_schema = {
            "patient_id": str,
            "large_text_field": str,  # Could contain large text blobs
            "timestamp": str,
        }

        memory_stream = flink_env.create_streaming_source("memory_test", memory_schema)

        # Simulate data with large text fields
        large_text = "A" * 10000  # 10KB per field
        memory_data = pd.DataFrame(
            {
                "patient_id": [f"PAT{i:03d}" for i in range(100)],
                "large_text_field": [large_text] * 100,
                "timestamp": ["2024-01-01T10:00:00Z"] * 100,
            }
        )

        memory_stream.to_pandas.return_value = memory_data

        # Apply validation with Snowflake constraints (should handle large text)
        guard = PyFlinkGuard(
            flink_env.table_env, schema=memory_schema, database_profile="snowflake"
        )

        _valid_stream, _invalid_stream = guard.validate(memory_stream, run_id="memory_test")

        # Verify processing handled large data
        assert flink_env.table_env.from_pandas.call_count == 2
