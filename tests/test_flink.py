"""Comprehensive tests for PyFlink integration module."""

from unittest.mock import Mock, patch

import pandas as pd
import pytest

from barbless.flink import (
    FlinkFilesystemSink,
    FlinkJDBCSink,
    FlinkUDFValidator,
    PyFlinkGuard,
    validate_table,
)


class TestPyFlinkGuard:
    """Test PyFlinkGuard class for Flink-native validation."""

    @pytest.fixture
    def mock_table_env(self) -> Mock:
        """Create mock TableEnvironment."""
        env = Mock()
        env.from_pandas.return_value = Mock()
        return env

    @pytest.fixture
    def mock_table(self) -> Mock:
        """Create mock Flink Table."""
        table = Mock()

        # Mock schema
        schema = Mock()
        schema.get_field_names.return_value = ["id", "name", "amount"]

        def mock_get_field_data_type(field_name: str) -> Mock:
            field_type = Mock()
            logical_type = Mock()

            if field_name == "id":
                logical_type.__class__.__name__ = "BigIntType"
            elif field_name == "name":
                logical_type.__class__.__name__ = "VarCharType"
            elif field_name == "amount":
                logical_type.__class__.__name__ = "DoubleType"

            field_type.get_logical_type.return_value = logical_type
            return field_type

        schema.get_field_data_type = mock_get_field_data_type
        table.get_schema.return_value = schema

        # Mock to_pandas with valid data
        table.to_pandas.return_value = pd.DataFrame(
            {"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"], "amount": [100.5, 200.75, 300.0]}
        )

        return table

    @pytest.fixture
    def mock_table_with_invalid_data(self) -> Mock:
        """Create mock table with some invalid data."""
        table = Mock()

        # Mock schema
        schema = Mock()
        schema.get_field_names.return_value = ["id", "name", "amount"]

        def mock_get_field_data_type(field_name: str) -> Mock:
            field_type = Mock()
            logical_type = Mock()
            type_map = {"id": "BigIntType", "name": "VarCharType", "amount": "DoubleType"}
            logical_type.__class__.__name__ = type_map[field_name]
            field_type.get_logical_type.return_value = logical_type
            return field_type

        schema.get_field_data_type = mock_get_field_data_type
        table.get_schema.return_value = schema

        # Include invalid data (wrong types)
        table.to_pandas.return_value = pd.DataFrame(
            {
                "id": [1, "invalid", 3],  # "invalid" is not an int
                "name": ["Alice", "Bob", "Charlie"],
                "amount": [100.5, 200.75, "not_a_number"],  # "not_a_number" is not a float
            }
        )

        return table

    def test_init_with_auto_schema(self, mock_table_env: Mock) -> None:
        guard = PyFlinkGuard(mock_table_env, schema="auto")
        assert guard.schema_config == "auto"
        assert guard.current_schema is None

    def test_init_with_explicit_schema(self, mock_table_env: Mock) -> None:
        schema = {"id": int, "name": str}
        guard = PyFlinkGuard(mock_table_env, schema=schema)
        assert guard.schema_config == schema

    def test_init_with_database_profile(self, mock_table_env: Mock) -> None:
        guard = PyFlinkGuard(mock_table_env, database_profile="snowflake")
        assert guard.database_profile == "snowflake"

    def test_validate_with_auto_schema_infers_on_first_run(
        self, mock_table_env: Mock, mock_table: Mock
    ) -> None:
        guard = PyFlinkGuard(mock_table_env, schema="auto")

        _valid_table, _invalid_table = guard.validate(mock_table)

        # Schema should be inferred
        assert guard.current_schema is not None
        assert "id" in guard.current_schema
        assert "name" in guard.current_schema
        assert "amount" in guard.current_schema

        # Should create two tables
        assert mock_table_env.from_pandas.call_count == 2

    def test_validate_with_explicit_schema(self, mock_table_env: Mock, mock_table: Mock) -> None:
        schema = {"id": int, "name": str, "amount": float}
        guard = PyFlinkGuard(mock_table_env, schema=schema)

        _valid_table, _invalid_table = guard.validate(mock_table)

        # Should validate against explicit schema
        assert guard.current_schema == schema
        assert mock_table_env.from_pandas.call_count == 2

    def test_validate_adds_metadata_columns(self, mock_table_env: Mock, mock_table: Mock) -> None:
        guard = PyFlinkGuard(mock_table_env, schema="auto")

        _valid_table, _invalid_table = guard.validate(mock_table, run_id="test_run_123")

        # Check that from_pandas was called with metadata columns
        calls = mock_table_env.from_pandas.call_args_list
        valid_df = calls[0][0][0]
        invalid_df = calls[1][0][0]

        assert "_barbless_run_id" in valid_df.columns
        assert "_barbless_validated_at" in valid_df.columns
        assert all(valid_df["_barbless_run_id"] == "test_run_123")

        assert "_barbless_run_id" in invalid_df.columns
        assert "_barbless_quarantined_at" in invalid_df.columns
        assert all(invalid_df["_barbless_run_id"] == "test_run_123")

    def test_validate_generates_run_id_if_not_provided(
        self, mock_table_env: Mock, mock_table: Mock
    ) -> None:
        guard = PyFlinkGuard(mock_table_env, schema="auto")

        with patch("barbless.flink.datetime") as mock_datetime:
            mock_now = Mock()
            mock_now.strftime.return_value = "20240101_120000"
            mock_datetime.now.return_value = mock_now

            _valid_table, _invalid_table = guard.validate(mock_table)

            # Verify run_id was generated
            calls = mock_table_env.from_pandas.call_args_list
            valid_df = calls[0][0][0]
            assert all(valid_df["_barbless_run_id"] == "20240101_120000")

    def test_validate_and_filter_returns_only_valid(
        self, mock_table_env: Mock, mock_table_with_invalid_data: Mock
    ) -> None:
        # Mock SchemaValidator to return some invalid rows
        with patch("barbless.flink.SchemaValidator") as mock_validator_class:
            validator_instance = Mock()
            valid_df = pd.DataFrame({"id": [1], "name": ["Alice"], "amount": [100.5]})
            invalid_df = pd.DataFrame(
                {
                    "id": ["invalid", 3],
                    "name": ["Bob", "Charlie"],
                    "amount": [200.75, "not_a_number"],
                }
            )
            validator_instance.validate.return_value = (valid_df, invalid_df)
            mock_validator_class.return_value = validator_instance

            guard = PyFlinkGuard(mock_table_env, schema="auto")
            result = guard.validate_and_filter(mock_table_with_invalid_data)

            # Should return only the valid table
            assert result is not None

    def test_load_or_infer_schema_loads_from_path(
        self, mock_table_env: Mock, mock_table: Mock, tmp_path: "pytest.TempPathFactory"
    ) -> None:
        schema_path = tmp_path / "schema.yaml"

        # Create a pre-existing schema file
        schema_path.write_text("id: int\nname: str\namount: float\n")

        guard = PyFlinkGuard(mock_table_env, schema="auto", schema_path=str(schema_path))

        schema = guard._load_or_infer_schema(mock_table)

        assert schema == {"id": int, "name": str, "amount": float}

    def test_load_or_infer_schema_infers_and_saves_if_not_exists(
        self, mock_table_env: Mock, mock_table: Mock, tmp_path: "pytest.TempPathFactory"
    ) -> None:
        schema_path = tmp_path / "schema.yaml"

        guard = PyFlinkGuard(mock_table_env, schema="auto", schema_path=str(schema_path))

        schema = guard._load_or_infer_schema(mock_table)

        # Should infer schema
        assert "id" in schema
        assert "name" in schema
        assert "amount" in schema

        # Should save schema
        assert schema_path.exists()

    def test_load_or_infer_schema_warns_without_path(
        self, mock_table_env: Mock, mock_table: Mock
    ) -> None:
        guard = PyFlinkGuard(mock_table_env, schema="auto", schema_path=None)

        with patch("barbless.flink.logger") as mock_logger:
            guard._load_or_infer_schema(mock_table)

            # Should warn about not persisting
            mock_logger.warning.assert_called_once()
            assert "not persisting" in mock_logger.warning.call_args[0][0]

    def test_apply_database_profile_enhances_schema(self, mock_table_env: Mock) -> None:
        simple_schema = {"name": str, "amount": float}
        guard = PyFlinkGuard(mock_table_env, schema=simple_schema, database_profile="snowflake")

        enhanced = guard._apply_database_profile(simple_schema)

        # Should have enhanced spec with constraints
        assert isinstance(enhanced["name"], dict)
        assert enhanced["name"]["type"] == str
        assert "max_length" in enhanced["name"]

        assert isinstance(enhanced["amount"], dict)
        assert enhanced["amount"]["type"] == float

    def test_apply_database_profile_preserves_existing_constraints(
        self, mock_table_env: Mock
    ) -> None:
        schema_with_constraints = {
            "name": {"type": str, "max_length": 100},  # Custom max_length
            "amount": float,
        }
        guard = PyFlinkGuard(
            mock_table_env, schema=schema_with_constraints, database_profile="snowflake"
        )

        enhanced = guard._apply_database_profile(schema_with_constraints)

        # Custom constraint should be preserved
        assert enhanced["name"]["max_length"] == 100  # type: ignore[index]

    def test_apply_database_profile_raises_on_invalid_spec(self, mock_table_env: Mock) -> None:
        invalid_schema = {"name": ["not", "a", "valid", "spec"]}  # type: ignore[dict-item]
        guard = PyFlinkGuard(mock_table_env, schema=invalid_schema)

        with pytest.raises(ValueError, match="Invalid schema spec"):
            guard._apply_database_profile(invalid_schema)

    def test_infer_schema_materializes_table(self, mock_table_env: Mock, mock_table: Mock) -> None:
        guard = PyFlinkGuard(mock_table_env, schema="auto")

        schema = guard._infer_schema(mock_table)

        # Should call to_pandas
        assert mock_table.to_pandas.called

        # Should return simple schema
        assert schema["id"] == int
        assert schema["name"] == str
        assert schema["amount"] == float


class TestFlinkUDFValidator:
    """Test FlinkUDFValidator for distributed validation."""

    @pytest.fixture
    def mock_table_env(self) -> Mock:
        """Create mock TableEnvironment."""
        env = Mock()
        return env

    @pytest.fixture
    def mock_table(self) -> Mock:
        """Create mock Flink Table."""
        table = Mock()

        # Mock schema
        schema = Mock()
        schema.get_field_names.return_value = ["id", "name", "amount"]

        def mock_get_field_data_type(field_name: str) -> Mock:
            field_type = Mock()
            return field_type

        schema.get_field_data_type = mock_get_field_data_type
        table.get_schema.return_value = schema

        # Mock select and filter
        table.select.return_value = table
        table.filter.return_value = table
        table.drop_columns.return_value = table

        return table

    @pytest.fixture
    def mock_pyflink_modules(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """
        Create mock pyflink modules and ensure they're cleaned up after the test.

        This fixture prevents sys.modules pollution that would break subsequent tests.
        """
        import sys
        from types import ModuleType

        pyflink_table = ModuleType("pyflink.table")
        pyflink_table_udf = ModuleType("pyflink.table.udf")
        pyflink_table.DataTypes = Mock()
        pyflink_table.DataTypes.BOOLEAN = Mock(return_value="BOOLEAN")
        pyflink_table_udf.udf = Mock(return_value=lambda func: func)

        # Use monkeypatch to ensure cleanup happens automatically
        monkeypatch.setitem(sys.modules, "pyflink", ModuleType("pyflink"))
        monkeypatch.setitem(sys.modules, "pyflink.table", pyflink_table)
        monkeypatch.setitem(sys.modules, "pyflink.table.udf", pyflink_table_udf)

    def test_register_udfs(self, mock_table_env: Mock, mock_pyflink_modules: None) -> None:
        FlinkUDFValidator(mock_table_env)

        # Should register 3 UDFs
        assert mock_table_env.create_temporary_function.call_count == 3

        # Check function names
        calls = [call[0][0] for call in mock_table_env.create_temporary_function.call_args_list]
        assert "barbless_validate_string_length" in calls
        assert "barbless_validate_forbidden_chars" in calls
        assert "barbless_validate_numeric_precision" in calls

    def test_add_validation_column_with_string_constraints(
        self, mock_table_env: Mock, mock_table: Mock, mock_pyflink_modules: None
    ) -> None:
        validator = FlinkUDFValidator(mock_table_env)

        schema = {"name": {"type": str, "max_length": 255}}

        validator.add_validation_column(mock_table, schema)

        # Should call select with validation expression
        assert mock_table.select.called
        select_expr = mock_table.select.call_args[0][0]
        assert "barbless_validate_string_length" in select_expr
        assert "_barbless_valid" in select_expr

    def test_add_validation_column_with_forbidden_chars(
        self, mock_table_env: Mock, mock_table: Mock, mock_pyflink_modules: None
    ) -> None:
        validator = FlinkUDFValidator(mock_table_env)

        schema = {"name": {"type": str, "forbidden_chars": ["\x00", "\n"]}}

        validator.add_validation_column(mock_table, schema)

        select_expr = mock_table.select.call_args[0][0]
        assert "barbless_validate_forbidden_chars" in select_expr

    def test_add_validation_column_with_numeric_precision(
        self, mock_table_env: Mock, mock_table: Mock, mock_pyflink_modules: None
    ) -> None:
        validator = FlinkUDFValidator(mock_table_env)

        schema = {"amount": {"type": float, "precision": 18}}

        validator.add_validation_column(mock_table, schema)

        select_expr = mock_table.select.call_args[0][0]
        assert "barbless_validate_numeric_precision" in select_expr
        assert "CAST(amount AS DOUBLE)" in select_expr

    def test_add_validation_column_no_constraints_returns_all_valid(
        self, mock_table_env: Mock, mock_table: Mock, mock_pyflink_modules: None
    ) -> None:
        validator = FlinkUDFValidator(mock_table_env)

        schema = {"id": int, "name": str}  # Simple schema, no constraints

        validator.add_validation_column(mock_table, schema)

        select_expr = mock_table.select.call_args[0][0]
        assert "TRUE AS _barbless_valid" in select_expr

    def test_validate_splits_into_valid_and_invalid(
        self, mock_table_env: Mock, mock_table: Mock, mock_pyflink_modules: None
    ) -> None:
        validator = FlinkUDFValidator(mock_table_env)

        schema = {"name": {"type": str, "max_length": 255}}

        _valid_table, _invalid_table = validator.validate(mock_table, schema)

        # Should filter on _barbless_valid column
        assert mock_table.filter.call_count == 2
        filter_calls = [call[0][0] for call in mock_table.filter.call_args_list]
        assert "_barbless_valid = TRUE" in filter_calls
        assert "_barbless_valid = FALSE" in filter_calls

        # Should drop _barbless_valid column
        assert mock_table.drop_columns.call_count == 2

    def test_register_udfs_imports_pyflink(self, mock_table_env: Mock) -> None:
        # Patch the import to fail at module level
        import sys

        # Temporarily remove pyflink from sys.modules if it exists
        pyflink_modules = {k: v for k, v in sys.modules.items() if k.startswith("pyflink")}
        for module_name in pyflink_modules:
            del sys.modules[module_name]

        # Patch import to raise ImportError
        import builtins

        original_import = builtins.__import__

        def mock_import(name: str, *args: object, **kwargs: object) -> object:
            if name.startswith("pyflink"):
                raise ImportError("pyflink not found")
            return original_import(name, *args, **kwargs)

        with (
            patch.object(builtins, "__import__", side_effect=mock_import),
            pytest.raises(ImportError, match="pyflink is required"),
        ):
            FlinkUDFValidator(mock_table_env)

        # Restore modules
        sys.modules.update(pyflink_modules)


class TestFlinkFilesystemSink:
    """Test FlinkFilesystemSink for writing quarantined data to filesystem."""

    @pytest.fixture
    def mock_table_env(self) -> Mock:
        """Create mock TableEnvironment."""
        env = Mock()
        env.execute_sql.return_value = Mock()
        return env

    @pytest.fixture
    def mock_table(self) -> Mock:
        """Create mock Flink Table."""
        table = Mock()

        # Mock schema
        schema = Mock()
        schema.get_field_names.return_value = ["id", "name", "amount"]

        def mock_get_field_data_type(field_name: str) -> Mock:
            field_type = Mock()
            field_type.__str__ = Mock(return_value="BIGINT" if field_name == "id" else "VARCHAR")
            return field_type

        schema.get_field_data_type = mock_get_field_data_type
        table.get_schema.return_value = schema

        # Mock execute_insert
        insert_result = Mock()
        insert_result.wait.return_value = None
        table.execute_insert.return_value = insert_result

        return table

    def test_init_with_default_format(self, mock_table_env: Mock) -> None:
        sink = FlinkFilesystemSink(mock_table_env, path="s3://bucket/quarantine/")
        assert sink.path == "s3://bucket/quarantine/"
        assert sink.format == "parquet"

    def test_init_with_custom_format(self, mock_table_env: Mock) -> None:
        sink = FlinkFilesystemSink(mock_table_env, path="/tmp/quarantine/", format="csv")
        assert sink.format == "csv"

    def test_write_creates_sink_and_inserts(self, mock_table_env: Mock, mock_table: Mock) -> None:
        sink = FlinkFilesystemSink(mock_table_env, path="s3://bucket/quarantine/{run_id}/")

        sink.write(mock_table, run_id="test_run_123")

        # Should create temporary table
        assert mock_table_env.execute_sql.called
        create_sql = mock_table_env.execute_sql.call_args[0][0]
        assert "CREATE TEMPORARY TABLE" in create_sql
        assert "quarantine_sink_test_run_123" in create_sql
        assert "'connector' = 'filesystem'" in create_sql
        assert "s3://bucket/quarantine/test_run_123/" in create_sql
        assert "'format' = 'parquet'" in create_sql

        # Should execute insert
        assert mock_table.execute_insert.called
        assert mock_table.execute_insert.call_args[0][0] == "quarantine_sink_test_run_123"

    def test_write_formats_path_with_run_id(self, mock_table_env: Mock, mock_table: Mock) -> None:
        sink = FlinkFilesystemSink(
            mock_table_env, path="/tmp/quarantine/{run_id}/data/", format="json"
        )

        sink.write(mock_table, run_id="run_456")

        create_sql = mock_table_env.execute_sql.call_args[0][0]
        assert "/tmp/quarantine/run_456/data/" in create_sql

    def test_build_columns_ddl(self, mock_table_env: Mock, mock_table: Mock) -> None:
        sink = FlinkFilesystemSink(mock_table_env, path="/tmp/")

        ddl = sink._build_columns_ddl(mock_table)

        assert "id" in ddl
        assert "name" in ddl
        assert "amount" in ddl


class TestFlinkJDBCSink:
    """Test FlinkJDBCSink for writing to databases via JDBC."""

    @pytest.fixture
    def mock_table_env(self) -> Mock:
        """Create mock TableEnvironment."""
        env = Mock()
        env.execute_sql.return_value = Mock()
        return env

    @pytest.fixture
    def mock_table(self) -> Mock:
        """Create mock Flink Table."""
        table = Mock()

        # Mock schema
        schema = Mock()
        schema.get_field_names.return_value = ["id", "name", "amount"]

        def mock_get_field_data_type(field_name: str) -> Mock:
            field_type = Mock()
            field_type.__str__ = Mock(return_value="BIGINT" if field_name == "id" else "VARCHAR")
            return field_type

        schema.get_field_data_type = mock_get_field_data_type
        table.get_schema.return_value = schema

        # Mock execute_insert
        insert_result = Mock()
        insert_result.wait.return_value = None
        table.execute_insert.return_value = insert_result

        return table

    def test_init_with_credentials(self, mock_table_env: Mock) -> None:
        sink = FlinkJDBCSink(
            mock_table_env,
            jdbc_url="jdbc:postgresql://localhost:5432/db",
            table_name="quarantine",
            username="user",
            password="pass",
        )

        assert sink.jdbc_url == "jdbc:postgresql://localhost:5432/db"
        assert sink.table_name == "quarantine"
        assert sink.username == "user"
        assert sink.password == "pass"

    def test_init_without_credentials(self, mock_table_env: Mock) -> None:
        sink = FlinkJDBCSink(
            mock_table_env,
            jdbc_url="jdbc:postgresql://localhost:5432/db",
            table_name="quarantine",
        )

        assert sink.username is None
        assert sink.password is None

    def test_write_creates_jdbc_sink_and_inserts(
        self, mock_table_env: Mock, mock_table: Mock
    ) -> None:
        sink = FlinkJDBCSink(
            mock_table_env,
            jdbc_url="jdbc:postgresql://localhost:5432/db",
            table_name="quarantine_table",
            username="user",
            password="pass",
        )

        sink.write(mock_table, run_id="test_run_789")

        # Should create temporary JDBC table
        assert mock_table_env.execute_sql.called
        create_sql = mock_table_env.execute_sql.call_args[0][0]
        assert "CREATE TEMPORARY TABLE" in create_sql
        assert "quarantine_jdbc_sink_test_run_789" in create_sql
        assert "'connector' = 'jdbc'" in create_sql
        assert "'url' = 'jdbc:postgresql://localhost:5432/db'" in create_sql
        assert "'table-name' = 'quarantine_table'" in create_sql
        assert "'username' = 'user'" in create_sql
        assert "'password' = 'pass'" in create_sql

        # Should execute insert
        assert mock_table.execute_insert.called

    def test_write_without_credentials_omits_from_ddl(
        self, mock_table_env: Mock, mock_table: Mock
    ) -> None:
        sink = FlinkJDBCSink(
            mock_table_env,
            jdbc_url="jdbc:postgresql://localhost:5432/db",
            table_name="quarantine_table",
        )

        sink.write(mock_table, run_id="test_run_999")

        create_sql = mock_table_env.execute_sql.call_args[0][0]
        assert "'username'" not in create_sql
        assert "'password'" not in create_sql


class TestValidateTableFunction:
    """Test the validate_table convenience function."""

    @pytest.fixture
    def mock_table_env(self) -> Mock:
        """Create mock TableEnvironment."""
        env = Mock()
        env.from_pandas.return_value = Mock()
        return env

    @pytest.fixture
    def mock_table(self) -> Mock:
        """Create mock Flink Table."""
        table = Mock()

        # Mock schema
        schema = Mock()
        schema.get_field_names.return_value = ["id", "name"]

        def mock_get_field_data_type(field_name: str) -> Mock:
            field_type = Mock()
            logical_type = Mock()
            logical_type.__class__.__name__ = "BigIntType" if field_name == "id" else "VarCharType"
            field_type.get_logical_type.return_value = logical_type
            return field_type

        schema.get_field_data_type = mock_get_field_data_type
        table.get_schema.return_value = schema

        table.to_pandas.return_value = pd.DataFrame({"id": [1, 2], "name": ["Alice", "Bob"]})

        # Mock select and filter for UDF validation
        table.select.return_value = table
        table.filter.return_value = table
        table.drop_columns.return_value = table

        return table

    def test_validate_table_with_auto_schema(self, mock_table: Mock, mock_table_env: Mock) -> None:
        _valid, _invalid = validate_table(mock_table, mock_table_env, schema="auto")

        # Should use PyFlinkGuard (pandas-based)
        assert mock_table_env.from_pandas.call_count == 2

    def test_validate_table_with_explicit_schema(
        self, mock_table: Mock, mock_table_env: Mock
    ) -> None:
        schema = {"id": int, "name": str}
        _valid, _invalid = validate_table(mock_table, mock_table_env, schema=schema)

        assert mock_table_env.from_pandas.call_count == 2

    def test_validate_table_with_database_profile(
        self, mock_table: Mock, mock_table_env: Mock
    ) -> None:
        _valid, _invalid = validate_table(
            mock_table, mock_table_env, schema="auto", database_profile="snowflake"
        )

        assert mock_table_env.from_pandas.call_count == 2

    @patch("barbless.flink.FlinkUDFValidator")
    @patch("barbless.flink.PyFlinkGuard")
    def test_validate_table_with_udf_mode(
        self,
        mock_guard_class: Mock,
        mock_validator_class: Mock,
        mock_table: Mock,
        mock_table_env: Mock,
    ) -> None:
        schema = {"id": int, "name": {"type": str, "max_length": 255}}

        # Mock validator
        validator_instance = Mock()
        validator_instance.validate.return_value = (Mock(), Mock())
        mock_validator_class.return_value = validator_instance

        # Mock guard for profile application
        guard_instance = Mock()
        guard_instance._apply_database_profile.return_value = schema
        mock_guard_class.return_value = guard_instance

        _valid, _invalid = validate_table(
            mock_table,
            mock_table_env,
            schema=schema,
            database_profile="snowflake",
            use_udf=True,
        )

        # Should use FlinkUDFValidator
        assert mock_validator_class.called
        assert validator_instance.validate.called

    def test_validate_table_udf_mode_requires_explicit_schema(
        self, mock_table: Mock, mock_table_env: Mock
    ) -> None:
        with pytest.raises(ValueError, match="UDF-based validation requires explicit schema"):
            validate_table(mock_table, mock_table_env, schema="auto", use_udf=True)

    @patch("barbless.flink.FlinkUDFValidator")
    def test_validate_table_udf_mode_without_database_profile(
        self, mock_validator_class: Mock, mock_table: Mock, mock_table_env: Mock
    ) -> None:
        schema = {"id": int, "name": {"type": str, "max_length": 255}}

        validator_instance = Mock()
        validator_instance.validate.return_value = (Mock(), Mock())
        mock_validator_class.return_value = validator_instance

        _valid, _invalid = validate_table(mock_table, mock_table_env, schema=schema, use_udf=True)

        # Should use schema as-is without enhancement
        assert validator_instance.validate.call_args[0][1] == schema
