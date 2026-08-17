from __future__ import annotations

import json
import unittest

import _bootstrap

from born_haber.config import ConfigError, validate_config


class FilesAndTemplatesTests(unittest.TestCase):
    def test_json_files_parse(self) -> None:
        for directory in ("schemas", "profiles", "validation_data"):
            for path in (_bootstrap.PROJECT_ROOT / directory).glob("*.json"):
                with self.subTest(path=path):
                    with path.open("r", encoding="utf-8") as handle:
                        json.load(handle)

    def test_templates_are_intentionally_not_executable(self) -> None:
        for path in (_bootstrap.PROJECT_ROOT / "profiles").glob("*.template.json"):
            with self.subTest(path=path):
                with path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)
                with self.assertRaises(ConfigError):
                    validate_config(payload)

    def test_wb97x_3c_is_not_a_profile_method(self) -> None:
        for path in (_bootstrap.PROJECT_ROOT / "profiles").glob("*.json"):
            content = path.read_text(encoding="utf-8").lower()
            self.assertNotIn("wb97x-3c", content)

    def test_run_config_schema_declares_strict_conditional_objects(self) -> None:
        schema_path = _bootstrap.PROJECT_ROOT / "schemas" / "run-config.schema.json"
        with schema_path.open("r", encoding="utf-8") as handle:
            schema = json.load(handle)
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(len(schema["properties"]["calibration"]["oneOf"]), 2)
        self.assertEqual(
            len(schema["properties"]["phases"]["properties"]["solution"]["oneOf"]),
            2,
        )
        for definition in ("conformers", "thermochemistry"):
            self.assertFalse(schema["$defs"][definition]["additionalProperties"])
        self.assertEqual(len(schema["$defs"]["execution"]["oneOf"]), 2)
        self.assertFalse(schema["$defs"]["analyticExecution"]["additionalProperties"])
        self.assertFalse(
            schema["$defs"]["finiteDifferenceExecution"]["additionalProperties"]
        )

    def test_hash_and_reduction_schema_contracts_are_exact(self) -> None:
        schema_directory = _bootstrap.PROJECT_ROOT / "schemas"
        with (schema_directory / "case.schema.json").open("r", encoding="utf-8") as handle:
            case_schema = json.load(handle)
        with (schema_directory / "cycle.schema.json").open("r", encoding="utf-8") as handle:
            cycle_schema = json.load(handle)
        self.assertEqual(
            case_schema["properties"]["structure_id"]["pattern"],
            "^sha256:[0-9a-fA-F]{64}$",
        )
        self.assertEqual(
            cycle_schema["properties"]["transition"]["properties"]["direction"],
            {"const": "reduction"},
        )


if __name__ == "__main__":
    unittest.main()
