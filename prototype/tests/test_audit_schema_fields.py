"""P0-G: section 8.3 audit fields, schema migration and coverage report.

Three things are proved here:

1. an existing version-1 database migrates in place, idempotently, without
   losing rows and with ``PRAGMA integrity_check`` still ``ok``;
2. every §8.3 field has a real carrier that the migration created, and any
   drift between the registry and the live schema is a hard error;
3. a five-arm fake E2E run populates those carriers end to end, and the
   coverage report distinguishes "present", "legitimately empty (nullable)"
   and "missing/violating".
"""

from __future__ import annotations

import hashlib
import sqlite3
import tempfile
import unittest
from pathlib import Path

from mathlang.arm_contract import FIVE_ARM_NAMES
from mathlang.audit_fields import (
    FIELDS,
    AuditFieldError,
    assert_schema_columns,
    coverage_report,
    get_field,
    iter_json_containers,
    to_markdown,
)
from mathlang.llm_provider import LLMProviderError, LLMTruncationError
from mathlang.result_store import SCHEMA_VERSION, ResultStore
from mathlang.r5_fakes import FakeLeanVerifier, ScriptedLLM
from mathlang.r5_runner import execute_unit


TMP_ROOT = Path("F:/wb_tmp")
CODE = {arm: f"X{index + 1}" for index, arm in enumerate(FIVE_ARM_NAMES)}

GOOD_SOURCE = "import Mathlib\ntheorem foo (x : ℕ) : x = x := by rfl\n"
FROZEN = "theorem foo (x : ℕ) : x = x := by sorry"
PROBLEM = {
    "name": "foo",
    "informal_statement": "for every natural number x, x equals x",
    "formal_statement": FROZEN,
}


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


ANALYSIS_PLAN_SHA = _sha("analysis-plan")
VISIBILITY_SHA = _sha("visibility-manifest")
CALIBRATION_SHA = _sha("calibration-manifest")
DATASET_SHA = _sha("dataset")
DECODING = {
    "temperature": 0.7,
    "top_p": 1.0,
    "max_tokens": 16384,
    "prompt_reserve": 4096,
    "unit_token_cap": 61440,
}


LEGACY_SCHEMA = """
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    config_json TEXT NOT NULL,
    config_sha256 TEXT NOT NULL,
    dataset_sha256 TEXT NOT NULL,
    model TEXT,
    code_tag TEXT,
    prompt_hash TEXT,
    temperature REAL,
    max_tokens INTEGER,
    budget_json TEXT,
    seed INTEGER,
    created_at TEXT NOT NULL
);
CREATE TABLE units (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    task_id TEXT NOT NULL,
    experiment_id TEXT NOT NULL,
    arm_spec_id TEXT NOT NULL,
    blinded_arm_code TEXT NOT NULL,
    repeat INTEGER NOT NULL CHECK (repeat >= 0),
    status TEXT NOT NULL CHECK (status IN (
        'queued','reserved','request_prepared','request_sent',
        'response_recorded','verified','terminal',
        'sent_but_response_unknown','needs_reconciliation')),
    payload_json TEXT NOT NULL,
    group_id TEXT,
    stratum TEXT,
    reserved_prompt INTEGER NOT NULL DEFAULT 0 CHECK (reserved_prompt >= 0),
    reserved_completion INTEGER NOT NULL DEFAULT 0 CHECK (reserved_completion >= 0),
    settled_prompt INTEGER NOT NULL DEFAULT 0 CHECK (settled_prompt >= 0),
    settled_completion INTEGER NOT NULL DEFAULT 0 CHECK (settled_completion >= 0),
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    budget_violation INTEGER NOT NULL DEFAULT 0 CHECK (budget_violation IN (0,1)),
    first_pass_success INTEGER CHECK (first_pass_success IN (0,1)),
    pass_at_3 INTEGER CHECK (pass_at_3 IN (0,1)),
    ever_valid_across_repeats INTEGER CHECK (ever_valid_across_repeats IN (0,1)),
    terminal_success INTEGER CHECK (terminal_success IN (0,1)),
    terminal_missed_valid INTEGER CHECK (terminal_missed_valid IN (0,1)),
    final_record_json TEXT,
    error_json TEXT,
    worker_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    finished_at TEXT,
    PRIMARY KEY (run_id, task_id, experiment_id, arm_spec_id, repeat)
);
CREATE TABLE events (
    event_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    task_id TEXT,
    experiment_id TEXT,
    arm_spec_id TEXT,
    repeat INTEGER,
    attempt_no INTEGER,
    kind TEXT NOT NULL,
    detail_json TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE budget_ledger (
    run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
    prompt_reserved INTEGER NOT NULL DEFAULT 0 CHECK (prompt_reserved >= 0),
    prompt_settled INTEGER NOT NULL DEFAULT 0 CHECK (prompt_settled >= 0),
    completion_reserved INTEGER NOT NULL DEFAULT 0 CHECK (completion_reserved >= 0),
    completion_settled INTEGER NOT NULL DEFAULT 0 CHECK (completion_settled >= 0),
    updated_at TEXT NOT NULL
);
CREATE INDEX idx_units_claim ON units(run_id, status, created_at);
"""


def _make_v1_database(path: Path) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(LEGACY_SCHEMA)
    connection.execute(
        """
        INSERT INTO runs (
            run_id, experiment_id, config_json, config_sha256, dataset_sha256,
            model, seed, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "legacy-run",
            "MECH-V1.5-R5",
            "{}",
            _sha("config"),
            DATASET_SHA,
            "legacy-model",
            101,
            "2026-12-01T00:00:00+00:00",
        ),
    )
    connection.execute(
        """
        INSERT INTO units (
            run_id, task_id, experiment_id, arm_spec_id, blinded_arm_code,
            repeat, status, payload_json, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?)
        """,
        (
            "legacy-run", "task-legacy", "MECH-V1.5-R5", "C1_RAW_ERROR", "X1",
            0, '{"informal_statement": "x = x", "source": "legacy"}',
            "2026-12-01T00:00:00+00:00", "2026-12-01T00:00:00+00:00",
        ),
    )
    connection.commit()
    connection.close()


class SchemaMigrationTests(unittest.TestCase):
    def test_v1_database_upgrades_in_place_and_stays_idempotent(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            db_path = Path(tmp) / "legacy.db"
            _make_v1_database(db_path)
            with ResultStore(db_path) as store:
                self.assertEqual(store.schema_version(), SCHEMA_VERSION)
                self.assertEqual(store.integrity_check(), "ok")
                log = store.migration_log()
                self.assertEqual(len(log), 1)
                self.assertEqual(log[0]["version"], SCHEMA_VERSION)
                self.assertEqual(log[0]["detail"]["from_version"], 1)
                added = set(log[0]["detail"]["added_columns"])
                self.assertIn("units.selection_probability", added)
                self.assertIn("units.audit_json", added)
                self.assertIn("runs.analysis_plan_sha256", added)

                # registered columns exist on the migrated tables
                unit_columns = {
                    row["name"]
                    for row in store.connection.execute("PRAGMA table_info(units)")
                }
                for column in (
                    "selection_probability", "pair_id", "pair_missing",
                    "strategy_not_executable", "calibration_manifest_sha256",
                    "terminal_candidate_sha256", "opportunity_eligible",
                    "activation_structured_diagnosis", "audit_json",
                ):
                    self.assertIn(column, unit_columns)

                # the pre-existing row survives untouched and the new columns
                # are NULL rather than invented
                unit = store.get_unit(
                    "legacy-run", "task-legacy", "C1_RAW_ERROR", 0
                )
                self.assertEqual(unit["status"], "queued")
                self.assertEqual(unit["payload"]["source"], "legacy")
                self.assertIsNone(unit["selection_probability"])
                self.assertIsNone(unit["pair_id"])
                self.assertIsNone(unit["audit"])

                # a migrated legacy unit can be annotated through the new API
                store.set_unit_audit_fields(
                    "legacy-run", "task-legacy", "C1_RAW_ERROR", 0,
                    selection_probability=1.0, pair_id="pair-legacy",
                )
                unit = store.get_unit(
                    "legacy-run", "task-legacy", "C1_RAW_ERROR", 0
                )
                self.assertEqual(unit["selection_probability"], 1.0)
                self.assertEqual(unit["pair_id"], "pair-legacy")

            # reopening does not re-apply the migration
            with ResultStore(db_path) as store:
                self.assertEqual(store.schema_version(), SCHEMA_VERSION)
                self.assertEqual(len(store.migration_log()), 1)
                self.assertEqual(store.integrity_check(), "ok")

    def test_drift_between_registry_and_schema_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            db_path = Path(tmp) / "v1-only.db"
            _make_v1_database(db_path)
            connection = sqlite3.connect(db_path)
            try:
                with self.assertRaises(AuditFieldError) as caught:
                    assert_schema_columns(connection)
                self.assertIn("units.selection_probability", str(caught.exception))
            finally:
                connection.close()

    def test_every_registered_field_has_a_live_carrier(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "fresh.db") as store:
                assert_schema_columns(store.connection)
                for spec in FIELDS:
                    columns = {
                        row["name"]
                        for row in store.connection.execute(
                            f"PRAGMA table_info({spec.table})"
                        )
                    }
                    if spec.carrier == "column":
                        self.assertIn(spec.column, columns, spec.field_id)
                for table, column, spec in iter_json_containers():
                    columns = {
                        row["name"]
                        for row in store.connection.execute(
                            f"PRAGMA table_info({table})"
                        )
                    }
                    self.assertIn(column, columns, spec.field_id)

    def test_static_coverage_report_covers_the_section_8_3_groups(self) -> None:
        report = coverage_report()
        self.assertEqual(report["field_count"], len(FIELDS))
        self.assertEqual(
            report["by_carrier"]["column"] + report["by_carrier"]["json"],
            report["field_count"],
        )
        for group in (
            "identity", "data", "repeat", "model", "token", "status", "lean",
            "formal", "diagnosis", "critic", "rollback", "result", "audit",
            "opportunity", "failure",
        ):
            self.assertIn(group, report["by_group"])
        self.assertGreater(report["by_carrier"]["column"], 0)
        self.assertGreater(report["by_carrier"]["json"], 0)
        self.assertIn("§8.3", to_markdown(report))
        # no free-form carrier may be registered as a §8.3 path
        for row in report["fields"]:
            self.assertNotIn("payload_json", row["carrier_ref"].replace(
                "payload_json.source", ""
            ))
            self.assertNotIn("final_record_json", row["carrier_ref"])


class ValidationTests(unittest.TestCase):
    def test_unknown_field_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run("r", config={}, dataset_sha256=DATASET_SHA)
                with self.assertRaises(AuditFieldError):
                    store.set_run_audit_fields("r", payload_json={"anything": 1})

    def test_type_and_range_violations_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run("r", config={}, dataset_sha256=DATASET_SHA)
                with self.assertRaises(AuditFieldError):
                    store.set_run_audit_fields("r", analysis_plan_sha256="NOTHEX")
                store.register_unit(
                    "r", task_id="t", arm_spec_id="C1_RAW_ERROR",
                    blinded_arm_code="X1", repeat=0, payload={"source": "dev"},
                )
                with self.assertRaises(AuditFieldError):
                    store.set_unit_audit_fields(
                        "r", "t", "C1_RAW_ERROR", 0, selection_probability=1.5
                    )
                with self.assertRaises(AuditFieldError):
                    store.record_unit_attempt(
                        "r", "t", "C1_RAW_ERROR", 0, 1, generation_state="nonsense"
                    )
                with self.assertRaises(AuditFieldError):
                    # a sub-path inside a JSON container is not writable alone
                    store.set_unit_audit_fields(
                        "r", "t", "C1_RAW_ERROR", 0, diagnosis_reason="R01"
                    )

    def test_declared_check_constraints_reject_bad_writes(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run("r", config={}, dataset_sha256=DATASET_SHA)
                store.register_unit(
                    "r", task_id="t", arm_spec_id="C1_RAW_ERROR",
                    blinded_arm_code="X1", repeat=0, payload={"source": "dev"},
                )
                # columns added by the migration carry their CHECK constraints
                for statement in (
                    "UPDATE units SET calibration_manifest_sha256='short' "
                    "WHERE run_id='r'",
                    "UPDATE units SET strategy_not_executable=7 WHERE run_id='r'",
                    "UPDATE units SET selection_probability=1.5 WHERE run_id='r'",
                ):
                    with self.assertRaises(sqlite3.IntegrityError):
                        store.connection.execute(statement)

    def test_unit_attempt_upsert_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run("r", config={}, dataset_sha256=DATASET_SHA)
                store.register_unit(
                    "r", task_id="t", arm_spec_id="C1_RAW_ERROR",
                    blinded_arm_code="X1", repeat=0, payload={"source": "dev"},
                )
                store.record_unit_attempt(
                    "r", "t", "C1_RAW_ERROR", 0, 1,
                    generation_state="completed", prompt_tokens=10,
                )
                store.record_unit_attempt(
                    "r", "t", "C1_RAW_ERROR", 0, 1,
                    completion_tokens=20,
                )
                rows = store.list_unit_attempts("r")
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["prompt_tokens"], 10)
                self.assertEqual(rows[0]["completion_tokens"], 20)

    def test_coverage_requires_a_known_run(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                with self.assertRaises(KeyError):
                    store.audit_field_coverage("missing-run")


class FakeEndToEndTests(unittest.TestCase):
    """Five arms plus the two failure paths, then the coverage report."""

    def _prepare(self, store: ResultStore) -> None:
        store.create_run("run-g", config={}, dataset_sha256=DATASET_SHA)
        store.set_run_audit_fields(
            "run-g",
            analysis_plan_sha256=ANALYSIS_PLAN_SHA,
            endpoint="https://endpoint.invalid/v1",
            template_version="R5-TEMPLATE-v1",
            input_visibility_manifest_sha256=VISIBILITY_SHA,
            decoding=DECODING,
            model="deepseek-flash-fake",
            prompt_sha256=_sha("prompt"),
            seed=101,
        )

    def _unit(
        self,
        store: ResultStore,
        run_id: str,
        task_id: str,
        arm: str,
        *,
        stratum: str = "repair_opportunity",
        pair_id: str | None = "pair-1",
        pair_missing: int = 0,
    ) -> None:
        store.register_unit(
            run_id,
            task_id=task_id,
            arm_spec_id=arm,
            blinded_arm_code=CODE[arm],
            repeat=0,
            payload={"source": "lean_workbook", "informal_statement": PROBLEM["informal_statement"]},
            group_id="group-1",
            stratum=stratum,
        )
        store.set_unit_audit_fields(
            run_id, task_id, arm, 0,
            selection_probability=0.25,
            pair_id=pair_id,
            pair_missing=pair_missing,
            input_visibility_manifest_sha256=VISIBILITY_SHA,
            calibration_manifest_sha256=CALIBRATION_SHA,
        )

    def test_five_arm_e2e_fills_every_section_8_3_carrier(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "e2e.db") as store:
                self._prepare(store)
                run_id = "run-g"
                self._unit(store, run_id, "t-c1", "C1_RAW_ERROR")
                self._unit(store, run_id, "t-c2", "C2_DIAG_ROUTED")
                self._unit(store, run_id, "t-c2c", "C2C_DIAG_FORCED_C")
                self._unit(store, run_id, "t-c2v", "C2V_DIAG_PLACEBO")
                self._unit(store, run_id, "t-c2r", "C2R_DIAG_SAME_ITEM_RANDOM")
                self._unit(store, run_id, "t-trunc", "C1_RAW_ERROR", pair_id=None)
                self._unit(store, run_id, "t-empty", "C1_RAW_ERROR", pair_id=None)

                def run(task_id: str, arm: str, provider, verifier) -> str:
                    outcome = execute_unit(
                        store,
                        run_id=run_id,
                        task_id=task_id,
                        arm_spec_id=arm,
                        repeat=0,
                        problem=PROBLEM,
                        provider=provider,
                        verifier=verifier,
                        worker_id="worker-1",
                    )
                    return outcome.status

                self.assertEqual(
                    run("t-c1", "C1_RAW_ERROR",
                        ScriptedLLM([GOOD_SOURCE]), FakeLeanVerifier([True])),
                    "verified",
                )
                for task_id, arm in (
                    ("t-c2", "C2_DIAG_ROUTED"),
                    ("t-c2c", "C2C_DIAG_FORCED_C"),
                    ("t-c2v", "C2V_DIAG_PLACEBO"),
                    ("t-c2r", "C2R_DIAG_SAME_ITEM_RANDOM"),
                ):
                    self.assertEqual(
                        run(
                            task_id,
                            arm,
                            ScriptedLLM([GOOD_SOURCE, GOOD_SOURCE]),
                            FakeLeanVerifier([False, True]),
                        ),
                        "verified",
                        arm,
                    )

                # truncation and empty response still leave one audited row
                self.assertEqual(
                    run("t-trunc", "C1_RAW_ERROR",
                        ScriptedLLM([LLMTruncationError("finish_reason=length")]),
                        FakeLeanVerifier([])),
                    "failed",
                )
                self.assertEqual(
                    run("t-empty", "C1_RAW_ERROR",
                        ScriptedLLM([None]), FakeLeanVerifier([])),
                    "failed",
                )

                attempts = store.list_unit_attempts(run_id)
                self.assertEqual(len(attempts), 11)

                # the failing attempts are attributed, not dropped
                truncated = [
                    row for row in attempts
                    if row["generation_state"] == "truncated"
                ]
                self.assertEqual(len(truncated), 1)
                self.assertEqual(truncated[0]["truncation_attribution"],
                                 "generation_truncated")
                self.assertEqual(truncated[0]["finish_reason"], "length")
                self.assertEqual(truncated[0]["error"]["kind"], "truncation")

                empty = [
                    row for row in attempts
                    if row["generation_state"] == "empty_response"
                ]
                self.assertEqual(len(empty), 1)
                self.assertIsNone(empty[0]["truncation_attribution"])

                # per-attempt tokens and diagnostic-block accounting
                c2_rows = [
                    row for row in attempts if row["task_id"] == "t-c2"
                ]
                c2_rows.sort(key=lambda row: row["attempt"])
                first_attempt, retried = c2_rows[0], c2_rows[1]
                self.assertEqual(first_attempt["verification_class"], "kernel_rejected")
                # the structured diagnosis is attached to the failed attempt and
                # its block is what the retry actually sees
                self.assertIsNone(first_attempt["diagnosis"]["status"])
                self.assertIs(first_attempt["diagnosis"]["opportunity"], True)
                self.assertIn(
                    first_attempt["diagnosis"]["strategy"], {"A", "B", "C"}
                )
                self.assertGreater(retried["diag_block_tokens"], 0)
                self.assertEqual(
                    retried["total_prompt_tokens"],
                    retried["prompt_tokens"] + retried["diag_block_tokens"],
                )
                self.assertEqual(retried["batch_reserved_tokens"], 4096 + 16384)
                self.assertEqual(retried["batch_settled_tokens"],
                                 retried["prompt_tokens"] + retried["completion_tokens"])
                self.assertEqual(retried["verification_class"], "kernel_accepted")
                self.assertEqual(retried["statement_equivalent"], 1)
                self.assertEqual(retried["proof_kernel_accepted"], 1)
                self.assertEqual(retried["extraction_state"], "lexical")

                # unit counters derived from the structured diagnosis
                unit = store.get_unit(run_id, "t-c2", "C2_DIAG_ROUTED", 0)
                self.assertEqual(unit["activation_structured_diagnosis"], 1)
                self.assertEqual(unit["opportunity_strategy"], 1)
                self.assertIsNotNone(unit["terminal_candidate_sha256"])
                self.assertEqual(
                    len(unit["terminal_candidate_sha256"]), 64
                )
                c1 = store.get_unit(run_id, "t-c1", "C1_RAW_ERROR", 0)
                self.assertIsNone(c1["activation_structured_diagnosis"])
                self.assertEqual(c1["strategy_not_executable"], None)

                # blind-audit block is recorded for the audited unit only
                store.record_unit_audit(
                    run_id, "t-c2", "C2_DIAG_ROUTED", 0,
                    audit={
                        "dual_annotation": [
                            {"annotator": "A", "verdict": "equivalent",
                             "guessed_arm_code": "X2"},
                            {"annotator": "B", "verdict": "equivalent",
                             "guessed_arm_code": "X2"},
                        ],
                        "cohen_kappa": 0.8,
                        "guessed_arm_code": {"t-c2": "X2"},
                        "adjudication": {
                            "adjudicator": "C", "verdict": "equivalent",
                        },
                        "per_arm_rates": {"C2_DIAG_ROUTED": {"false_reject": 0.0}},
                    },
                )

                coverage = store.audit_field_coverage(run_id)
                self.assertEqual(coverage["schema_version"], SCHEMA_VERSION)
                self.assertEqual(coverage["row_counts"]["runs"], 1)
                self.assertEqual(coverage["row_counts"]["units"], 7)
                self.assertEqual(coverage["row_counts"]["unit_attempts"], 11)
                self.assertTrue(coverage["ok"], coverage["summary"])
                self.assertNotIn("missing", coverage["summary"])
                self.assertNotIn("violation", coverage["summary"])

                rows_by_table = {
                    "runs": coverage["row_counts"]["runs"],
                    "units": coverage["row_counts"]["units"],
                    "unit_attempts": coverage["row_counts"]["unit_attempts"],
                }
                for entry in coverage["fields"]:
                    spec = get_field(*entry["field_id"].split(".", 1))
                    if entry["status"] == "nullable_empty":
                        self.assertTrue(spec.nullable, entry["field_id"])
                    if not spec.nullable:
                        self.assertEqual(
                            entry["present"], rows_by_table[spec.table],
                            entry["field_id"],
                        )
                        self.assertEqual(entry["status"], "ok", entry["field_id"])

                audit_entry = [
                    entry for entry in coverage["fields"]
                    if entry["field_id"] == "unit.audit"
                ][0]
                self.assertEqual(audit_entry["present"], 1)
                self.assertEqual(audit_entry["status"], "ok")

                # a required field that is left empty is reported as missing
                store.connection.execute(
                    "UPDATE runs SET decoding_json=NULL WHERE run_id=?", (run_id,)
                )
                empty_coverage = store.audit_field_coverage(run_id)
                decoding = [
                    entry for entry in empty_coverage["fields"]
                    if entry["field_id"] == "run.decoding"
                ][0]
                self.assertEqual(decoding["status"], "missing")
                self.assertFalse(empty_coverage["ok"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
