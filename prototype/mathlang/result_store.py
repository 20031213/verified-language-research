"""Crash-safe SQLite persistence for auditable autoformalization runs.

A billable call is committed as ``request_sent`` before it is made. After a
restart that state becomes ``request_unknown`` and is never resent
automatically; explicit reconciliation is the only way forward.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from .arm_contract import (
    EXPERIMENT_ID,
    FIVE_ARM_NAMES,
    LEGACY_EXPERIMENT_ID,
    validate_blinded_arm_code,
)
from .audit_fields import (
    FIELDS,
    AuditFieldError,
    assert_schema_columns,
    column_check,
    get_field,
    iter_column_specs,
    iter_json_containers,
    resolve_json_path,
    validate_fields,
    validate_value,
)


# Frozen schema version.  Version 1 is the pre-OI-011 layout; version 2 adds
# every section 8.3 column plus the ``unit_attempts`` audit table.
SCHEMA_VERSION = 2


_REQUEST_STATUSES = {
    "prepared",
    "request_sent",
    "request_unknown",
    "response_received",
    "failed_before_send",
    "not_processed",
}
_TASK_STATUSES = {"pending", "running", "needs_reconciliation", "completed", "failed"}
_ATTEMPT_STATUSES = {"running", "verified", "failed", "error", "truncated_error"}

# Unit state machine, spec section 8.2.  ``terminal`` is the only absorbing state.
UNIT_STATUSES = {
    "queued",
    "reserved",
    "request_prepared",
    "request_sent",
    "response_recorded",
    "verified",
    "terminal",
    "sent_but_response_unknown",
    "needs_reconciliation",
}
_UNIT_TRANSITIONS = {
    "queued": {"reserved"},
    "reserved": {"request_prepared", "queued", "terminal"},
    "request_prepared": {"request_sent", "queued", "terminal"},
    "request_sent": {"response_recorded", "sent_but_response_unknown", "terminal"},
    "response_recorded": {"verified", "terminal"},
    "verified": {"terminal"},
    "sent_but_response_unknown": {"needs_reconciliation"},
    "needs_reconciliation": {"queued", "response_recorded", "terminal"},
    "terminal": set(),
}

_UNIT_RECONCILIATION_RULINGS = {"settle", "release", "requeue"}

UNIT_TOKEN_CAP = 61_440
BATCH_COMPLETION_STOP = 120_000_000
BATCH_PROMPT_STOP = 25_000_000
BATCH_WARN_RATIO = 0.80


class ResultStoreError(RuntimeError):
    """Base error for invalid persistence operations."""


class InvalidStateError(ResultStoreError):
    """A state-machine transition is not legal from the current state."""


class UnitBudgetError(ResultStoreError):
    """A reservation or settlement violates the per-unit token cap."""


class BatchBudgetStop(ResultStoreError):
    """A reservation would cross the frozen batch stop line."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _json_load(value: str | None) -> Any:
    return json.loads(value) if value is not None else None


def _validate_identity(
    experiment_id: str, arm_spec_id: str, blinded_arm_code: str | None
) -> tuple[str, str, str | None]:
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("experiment_id must be a non-empty string")
    if not isinstance(arm_spec_id, str) or not arm_spec_id.strip():
        raise ValueError("arm_spec_id must be a non-empty string")
    if blinded_arm_code is not None and (
        not isinstance(blinded_arm_code, str) or not blinded_arm_code.strip()
    ):
        raise ValueError("blinded_arm_code must be a non-empty string or None")
    if experiment_id == EXPERIMENT_ID:
        if arm_spec_id not in FIVE_ARM_NAMES:
            raise ValueError(f"unknown five-arm experiment arm: {arm_spec_id}")
        validate_blinded_arm_code(blinded_arm_code)
    elif experiment_id == LEGACY_EXPERIMENT_ID:
        if blinded_arm_code is not None and blinded_arm_code != arm_spec_id:
            raise ValueError("legacy records use the mode as their non-blinded code")
    else:
        raise ValueError(f"unknown experiment_id: {experiment_id}")
    return experiment_id, arm_spec_id, blinded_arm_code


def _task_key(
    run_id: str,
    task_id: str,
    arm_spec_id: str,
    repeat: int,
    *,
    experiment_id: str = EXPERIMENT_ID,
    blinded_arm_code: str | None = None,
) -> tuple[str, str, str, str, int]:
    experiment_id, arm_spec_id, blinded_arm_code = _validate_identity(
        experiment_id, arm_spec_id, blinded_arm_code
    )
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 0:
        raise ValueError("repeat must be an integer >= 0")
    return run_id, task_id, experiment_id, arm_spec_id, repeat


class ResultStore:
    """SQLite ledger with WAL, FULL synchronization and explicit transitions."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(
            self.db_path,
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.execute("PRAGMA busy_timeout=5000")
        self._create_schema()

    def _create_schema(self) -> None:
        columns = {
            row["name"]
            for row in self.connection.execute("PRAGMA table_info(tasks)")
        }
        if columns and "experiment_id" not in columns:
            raise ResultStoreError(
                "legacy arm-only schema found; preserve it and migrate explicitly "
                "before using the three-part identity schema"
            )
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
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

            CREATE TABLE IF NOT EXISTS tasks (
                run_id TEXT NOT NULL REFERENCES runs(run_id),
                task_id TEXT NOT NULL,
                experiment_id TEXT NOT NULL,
                arm_spec_id TEXT NOT NULL,
                blinded_arm_code TEXT NOT NULL,
                repeat INTEGER NOT NULL CHECK (repeat >= 0),
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN
                    ('pending','running','needs_reconciliation','completed','failed')),
                worker_id TEXT,
                first_pass_success INTEGER CHECK (first_pass_success IN (0,1)),
                terminal_success INTEGER CHECK (terminal_success IN (0,1)),
                final_record_json TEXT,
                error_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                finished_at TEXT,
                PRIMARY KEY (run_id, task_id, experiment_id, arm_spec_id, repeat)
            );

            CREATE TABLE IF NOT EXISTS requests (
                request_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                experiment_id TEXT NOT NULL,
                arm_spec_id TEXT NOT NULL,
                blinded_arm_code TEXT NOT NULL,
                repeat INTEGER NOT NULL,
                attempt INTEGER NOT NULL CHECK (attempt >= 1),
                request_seq INTEGER NOT NULL CHECK (request_seq >= 1),
                status TEXT NOT NULL CHECK (status IN
                    ('prepared','request_sent','request_unknown','response_received',
                     'failed_before_send','not_processed')),
                prompt_hash TEXT,
                request_json TEXT NOT NULL,
                response_json TEXT,
                usage_json TEXT,
                error_json TEXT,
                provider_request_id TEXT,
                reconciliation_note TEXT,
                created_at TEXT NOT NULL,
                sent_at TEXT,
                received_at TEXT,
                reconciled_at TEXT,
                FOREIGN KEY (run_id, task_id, experiment_id, arm_spec_id, repeat)
                    REFERENCES tasks(run_id, task_id, experiment_id, arm_spec_id, repeat),
                UNIQUE (run_id, task_id, experiment_id, arm_spec_id, repeat,
                        attempt, request_seq)
            );

            CREATE TABLE IF NOT EXISTS attempts (
                run_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                experiment_id TEXT NOT NULL,
                arm_spec_id TEXT NOT NULL,
                blinded_arm_code TEXT NOT NULL,
                repeat INTEGER NOT NULL,
                attempt INTEGER NOT NULL CHECK (attempt >= 1),
                status TEXT NOT NULL CHECK (status IN
                    ('running','verified','failed','error','truncated_error')),
                request_id TEXT REFERENCES requests(request_id),
                candidate_json TEXT,
                critic_json TEXT,
                lean_json TEXT,
                diagnostics_json TEXT,
                error_json TEXT,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                PRIMARY KEY (run_id, task_id, experiment_id, arm_spec_id, repeat, attempt),
                FOREIGN KEY (run_id, task_id, experiment_id, arm_spec_id, repeat)
                    REFERENCES tasks(run_id, task_id, experiment_id, arm_spec_id, repeat)
            );

            CREATE TABLE IF NOT EXISTS summaries (
                run_id TEXT NOT NULL REFERENCES runs(run_id),
                arm_spec_id TEXT NOT NULL,
                summary_json TEXT NOT NULL,
                PRIMARY KEY (run_id, arm_spec_id)
            );

            CREATE TABLE IF NOT EXISTS units (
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

            CREATE TABLE IF NOT EXISTS events (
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

            CREATE TABLE IF NOT EXISTS budget_ledger (
                run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
                prompt_reserved INTEGER NOT NULL DEFAULT 0 CHECK (prompt_reserved >= 0),
                prompt_settled INTEGER NOT NULL DEFAULT 0 CHECK (prompt_settled >= 0),
                completion_reserved INTEGER NOT NULL DEFAULT 0 CHECK (completion_reserved >= 0),
                completion_settled INTEGER NOT NULL DEFAULT 0 CHECK (completion_settled >= 0),
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_tasks_claim
                ON tasks(run_id, status, created_at);
            CREATE INDEX IF NOT EXISTS idx_requests_recovery
                ON requests(status, created_at);
            CREATE INDEX IF NOT EXISTS idx_units_claim
                ON units(run_id, status, created_at);
            CREATE INDEX IF NOT EXISTS idx_events_run
                ON events(run_id, created_at);

            CREATE TABLE IF NOT EXISTS schema_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL,
                detail_json TEXT
            );

            -- Section 8.3 per-attempt audit rows for the unit track.  The
            -- legacy ``attempts`` table is bound to ``tasks`` by foreign key
            -- and is not written by r5_runner, so unit runs need their own
            -- table.  Its data columns are added by the migration below from
            -- the single §8.3 registry in ``audit_fields``.
            CREATE TABLE IF NOT EXISTS unit_attempts (
                run_id TEXT NOT NULL REFERENCES runs(run_id),
                task_id TEXT NOT NULL,
                experiment_id TEXT NOT NULL,
                arm_spec_id TEXT NOT NULL,
                repeat INTEGER NOT NULL CHECK (repeat >= 0),
                attempt INTEGER NOT NULL CHECK (attempt >= 1),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (run_id, task_id, experiment_id, arm_spec_id, repeat, attempt),
                FOREIGN KEY (run_id, task_id, experiment_id, arm_spec_id, repeat)
                    REFERENCES units(run_id, task_id, experiment_id, arm_spec_id, repeat)
            );

            CREATE INDEX IF NOT EXISTS idx_unit_attempts_run
                ON unit_attempts(run_id, task_id, arm_spec_id, repeat);
            """
        )
        self._migrate()

    # -- schema migration --------------------------------------------------

    def _schema_version(self) -> int:
        row = self.connection.execute(
            "SELECT value FROM schema_meta WHERE key='schema_version'"
        ).fetchone()
        return int(row["value"]) if row is not None else 1

    def _column_exists(self, table: str, column: str) -> bool:
        rows = self.connection.execute(f"PRAGMA table_info({table})").fetchall()
        return any(row["name"] == column for row in rows)

    def _migrate(self) -> None:
        """Bring an existing database to ``SCHEMA_VERSION`` in place.

        The step is idempotent: it only adds columns the registry declares and
        the table does not already have, and the version row is written in the
        same transaction.  Re-running on an up-to-date database is a no-op
        (plus the drift assertion below).
        """

        current = self._schema_version()
        if current > SCHEMA_VERSION:
            raise ResultStoreError(
                f"database schema version {current} is newer than this code "
                f"({SCHEMA_VERSION}); downgrade is not supported"
            )
        if current < SCHEMA_VERSION:
            added: list[str] = []
            with self._transaction():
                for spec in iter_column_specs():
                    if self._column_exists(spec.table, spec.column):
                        continue
                    ddl = (
                        f"ALTER TABLE {spec.table} ADD COLUMN "
                        f"{spec.column} {spec.sql_type}"
                    )
                    check = column_check(spec)
                    if check:
                        ddl = f"{ddl} {check}"
                    self.connection.execute(ddl)
                    added.append(spec.carrier_ref)
                for table, column, _spec in iter_json_containers():
                    if self._column_exists(table, column):
                        continue
                    self.connection.execute(
                        f"ALTER TABLE {table} ADD COLUMN {column} TEXT"
                    )
                    added.append(f"{table}.{column}")
                self.connection.execute(
                    """
                    INSERT OR REPLACE INTO schema_meta (key, value)
                    VALUES ('schema_version', ?)
                    """,
                    (str(SCHEMA_VERSION),),
                )
                self.connection.execute(
                    """
                    INSERT OR REPLACE INTO schema_migrations
                        (version, applied_at, detail_json)
                    VALUES (?, ?, ?)
                    """,
                    (
                        SCHEMA_VERSION,
                        _now(),
                        _json_dump(
                            {
                                "from_version": current,
                                "to_version": SCHEMA_VERSION,
                                "added_columns": added,
                                "registry_field_count": len(FIELDS),
                            }
                        ),
                    ),
                )
        # Registry and live schema must not drift apart, whatever the path was.
        assert_schema_columns(self.connection)

    def schema_version(self) -> int:
        return self._schema_version()

    def migration_log(self) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT version, applied_at, detail_json FROM schema_migrations
            ORDER BY version
            """
        ).fetchall()
        return [
            {
                "version": row["version"],
                "applied_at": row["applied_at"],
                "detail": _json_load(row["detail_json"]),
            }
            for row in rows
        ]

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.connection.rollback()
            raise
        else:
            self.connection.commit()

    def create_run(
        self,
        run_id: str,
        *,
        config: Mapping[str, Any],
        dataset_sha256: str,
        experiment_id: str = EXPERIMENT_ID,
        model: str | None = None,
        code_tag: str | None = None,
        prompt_hash: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        budget: Mapping[str, Any] | None = None,
        seed: int | None = None,
    ) -> None:
        if experiment_id not in {EXPERIMENT_ID, LEGACY_EXPERIMENT_ID}:
            raise ValueError(f"unknown experiment_id: {experiment_id}")
        config_json = _json_dump(dict(config))
        config_sha256 = hashlib.sha256(config_json.encode("utf-8")).hexdigest()
        with self._transaction():
            self.connection.execute(
                """
                INSERT INTO runs (
                    run_id, experiment_id, config_json, config_sha256,
                    dataset_sha256, model, code_tag, prompt_hash, temperature,
                    max_tokens, budget_json, seed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    experiment_id,
                    config_json,
                    config_sha256,
                    dataset_sha256,
                    model,
                    code_tag,
                    prompt_hash,
                    temperature,
                    max_tokens,
                    _json_dump(dict(budget)) if budget is not None else None,
                    seed,
                    _now(),
                ),
            )

    def get_run(self, run_id: str) -> dict[str, Any]:
        row = self.connection.execute(
            "SELECT * FROM runs WHERE run_id=?", (run_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown run: {run_id}")
        data = dict(row)
        data["config"] = _json_load(data.pop("config_json"))
        data["budget"] = _json_load(data.pop("budget_json"))
        return data

    def register_task(
        self,
        run_id: str,
        *,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        payload: Mapping[str, Any],
        experiment_id: str = EXPERIMENT_ID,
        blinded_arm_code: str | None = None,
    ) -> None:
        with self._transaction():
            self._register_task(
                run_id,
                task_id=task_id,
                arm_spec_id=arm_spec_id,
                repeat=repeat,
                payload=payload,
                experiment_id=experiment_id,
                blinded_arm_code=blinded_arm_code,
            )

    def _register_task(
        self,
        run_id: str,
        *,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        payload: Mapping[str, Any],
        experiment_id: str,
        blinded_arm_code: str | None,
    ) -> None:
        if experiment_id == LEGACY_EXPERIMENT_ID and blinded_arm_code is None:
            blinded_arm_code = arm_spec_id
        key = _task_key(
            run_id,
            task_id,
            arm_spec_id,
            repeat,
            experiment_id=experiment_id,
            blinded_arm_code=blinded_arm_code,
        )
        if experiment_id == EXPERIMENT_ID and blinded_arm_code is None:
            raise ValueError("MECH-V1.5-R5 requires a blinded_arm_code")
        run = self.connection.execute(
            "SELECT experiment_id FROM runs WHERE run_id=?", (run_id,)
        ).fetchone()
        if run is None or run["experiment_id"] != experiment_id:
            raise ValueError("task experiment_id does not match its run")
        now = _now()
        self.connection.execute(
            """
            INSERT INTO tasks (
                run_id, task_id, experiment_id, arm_spec_id, blinded_arm_code,
                repeat, payload_json, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
            """,
            (
                key[0], key[1], key[2], key[3], blinded_arm_code, key[4],
                _json_dump(dict(payload)), now, now,
            ),
        )

    def register_tasks(
        self,
        run_id: str,
        tasks: Sequence[Mapping[str, Any]],
        *,
        experiment_id: str = EXPERIMENT_ID,
        skip_existing: bool = False,
    ) -> None:
        with self._transaction():
            seen: set[tuple[str, str, str, str, int]] = set()
            for task in tasks:
                key = _task_key(
                    run_id,
                    str(task["task_id"]),
                    str(task["arm_spec_id"]),
                    int(task["repeat"]),
                    experiment_id=experiment_id,
                    blinded_arm_code=task.get("blinded_arm_code"),
                )
                if key in seen:
                    raise InvalidStateError("duplicate task in registration batch")
                seen.add(key)
                existing = self.connection.execute(
                    """
                    SELECT status, payload_json FROM tasks
                    WHERE run_id=? AND task_id=? AND experiment_id=?
                      AND arm_spec_id=? AND repeat=?
                    """,
                    key,
                ).fetchone()
                if existing is not None:
                    if existing["status"] in {"completed", "failed"}:
                        continue
                    if skip_existing or existing["status"] == "needs_reconciliation":
                        raise InvalidStateError(
                            "skip-existing cannot resume an incomplete task; "
                            "reconcile or finish it explicitly first"
                            if skip_existing
                            else "task requires explicit request reconciliation"
                        )
                    if _json_load(existing["payload_json"]) != dict(task["payload"]):
                        raise InvalidStateError(
                            "existing incomplete task payload does not match registration"
                        )
                    continue
                self._register_task(
                    run_id,
                    task_id=str(task["task_id"]),
                    arm_spec_id=str(task["arm_spec_id"]),
                    repeat=int(task["repeat"]),
                    payload=task["payload"],
                    experiment_id=experiment_id,
                    blinded_arm_code=task.get("blinded_arm_code"),
                )

    def claim_task(self, run_id: str, *, worker_id: str) -> dict[str, Any] | None:
        with self._transaction():
            row = self.connection.execute(
                """
                SELECT run_id, task_id, experiment_id, arm_spec_id, repeat
                FROM tasks
                WHERE run_id = ? AND status = 'pending'
                ORDER BY created_at, task_id, experiment_id, arm_spec_id, repeat
                LIMIT 1
                """,
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            self.connection.execute(
                """
                UPDATE tasks
                SET status = 'running', worker_id = ?, updated_at = ?
                WHERE run_id = ? AND task_id = ? AND experiment_id = ?
                  AND arm_spec_id = ? AND repeat = ? AND status = 'pending'
                """,
                (worker_id, _now(), *row),
            )
            return {
                **self._task_dict(
                    self.connection.execute(
                        """
                        SELECT * FROM tasks
                        WHERE run_id=? AND task_id=? AND experiment_id=?
                          AND arm_spec_id=? AND repeat=?
                        """,
                        row,
                    ).fetchone()
                )
            }

    def get_task(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        experiment_id: str = EXPERIMENT_ID,
    ) -> dict[str, Any]:
        key = _task_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        row = self.connection.execute(
            """
            SELECT * FROM tasks
            WHERE run_id=? AND task_id=? AND experiment_id=? AND arm_spec_id=? AND repeat=?
            """,
            key,
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown task: {key}")
        return self._task_dict(row)

    def list_tasks(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM tasks WHERE run_id=? ORDER BY created_at, task_id",
            (run_id,),
        ).fetchall()
        return [self._task_dict(row) for row in rows]

    @staticmethod
    def _task_dict(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["payload"] = _json_load(data.pop("payload_json"))
        data["final_record"] = _json_load(data.pop("final_record_json"))
        data["error"] = _json_load(data.pop("error_json"))
        return data

    def start_attempt(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        attempt: int,
        *,
        request_id: str | None = None,
        experiment_id: str = EXPERIMENT_ID,
    ) -> None:
        key = _task_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
            raise ValueError("attempt must be an integer >= 1")
        with self._transaction():
            task = self.get_task(
                run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
            )
            if task["status"] != "running":
                raise InvalidStateError("attempts require a running task")
            self.connection.execute(
                """
                INSERT INTO attempts (
                    run_id, task_id, experiment_id, arm_spec_id, blinded_arm_code,
                    repeat, attempt, status, request_id, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?, ?)
                """,
                (
                    key[0], key[1], key[2], key[3], task["blinded_arm_code"],
                    key[4], attempt, request_id, _now(),
                ),
            )

    def finish_attempt(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        attempt: int,
        *,
        status: str,
        candidate: Mapping[str, Any] | None = None,
        critic: Mapping[str, Any] | None = None,
        lean: Mapping[str, Any] | None = None,
        diagnostics: Sequence[str] | None = None,
        error: Any = None,
        experiment_id: str = EXPERIMENT_ID,
    ) -> None:
        key = _task_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        if status not in _ATTEMPT_STATUSES:
            raise ValueError(f"unknown attempt status: {status}")
        with self._transaction():
            cursor = self.connection.execute(
                """
                UPDATE attempts
                SET status=?, candidate_json=?, critic_json=?, lean_json=?,
                    diagnostics_json=?, error_json=?, finished_at=?
                WHERE run_id=? AND task_id=? AND experiment_id=? AND arm_spec_id=?
                  AND repeat=? AND attempt=? AND status='running'
                """,
                (
                    status,
                    _json_dump(dict(candidate)) if candidate is not None else None,
                    _json_dump(dict(critic)) if critic is not None else None,
                    _json_dump(dict(lean)) if lean is not None else None,
                    _json_dump(list(diagnostics)) if diagnostics is not None else None,
                    _json_dump(error) if error is not None else None,
                    _now(),
                    *key,
                    attempt,
                ),
            )
            if cursor.rowcount != 1:
                raise InvalidStateError("attempt is missing or already finished")

    def list_attempts(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        experiment_id: str = EXPERIMENT_ID,
    ) -> list[dict[str, Any]]:
        key = _task_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        rows = self.connection.execute(
            """
            SELECT * FROM attempts
            WHERE run_id=? AND task_id=? AND experiment_id=? AND arm_spec_id=? AND repeat=?
            ORDER BY attempt
            """,
            key,
        ).fetchall()
        return [self._attempt_dict(row) for row in rows]

    @staticmethod
    def _attempt_dict(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        for field in ("candidate", "critic", "lean", "diagnostics", "error"):
            data[field] = _json_load(data.pop(f"{field}_json"))
        return data

    def finish_task(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        status: str,
        first_pass_success: bool,
        terminal_success: bool,
        final_record: Mapping[str, Any] | None = None,
        error: Any = None,
        experiment_id: str = EXPERIMENT_ID,
    ) -> None:
        key = _task_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        if status not in {"completed", "failed"}:
            raise ValueError("task terminal status must be completed or failed")
        now = _now()
        with self._transaction():
            cursor = self.connection.execute(
                """
                UPDATE tasks
                SET status=?, first_pass_success=?, terminal_success=?,
                    final_record_json=?, error_json=?, worker_id=NULL,
                    updated_at=?, finished_at=?
                WHERE run_id=? AND task_id=? AND experiment_id=? AND arm_spec_id=?
                  AND repeat=? AND status IN ('running','needs_reconciliation')
                """,
                (
                    status,
                    int(first_pass_success),
                    int(terminal_success),
                    _json_dump(dict(final_record)) if final_record is not None else None,
                    _json_dump(error) if error is not None else None,
                    now,
                    now,
                    *key,
                ),
            )
            if cursor.rowcount != 1:
                raise InvalidStateError("task is missing or already terminal")

    def prepare_request(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        attempt: int,
        *,
        request_seq: int = 1,
        request: Mapping[str, Any],
        prompt_hash: str | None = None,
        experiment_id: str = EXPERIMENT_ID,
    ) -> str:
        key = _task_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        request_id = f"req_{uuid.uuid4().hex}"
        with self._transaction():
            task_row = self.connection.execute(
                """
                SELECT * FROM tasks
                WHERE run_id=? AND task_id=? AND experiment_id=? AND arm_spec_id=? AND repeat=?
                """,
                key,
            ).fetchone()
            if task_row is None or task_row["status"] != "running":
                raise InvalidStateError("requests require a running task")
            self.connection.execute(
                """
                INSERT INTO requests (
                    request_id, run_id, task_id, experiment_id, arm_spec_id,
                    blinded_arm_code, repeat, attempt, request_seq, status,
                    prompt_hash, request_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'prepared', ?, ?, ?)
                """,
                (
                    request_id,
                    key[0], key[1], key[2], key[3],
                    task_row["blinded_arm_code"],
                    key[4],
                    attempt,
                    request_seq,
                    prompt_hash,
                    _json_dump(dict(request)),
                    _now(),
                ),
            )
            self.connection.execute(
                """
                UPDATE attempts SET request_id=?
                WHERE run_id=? AND task_id=? AND experiment_id=?
                  AND arm_spec_id=? AND repeat=? AND attempt=?
                  AND request_id IS NULL
                """,
                (request_id, *key, attempt),
            )
        return request_id

    def list_requests(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        experiment_id: str = EXPERIMENT_ID,
    ) -> list[dict[str, Any]]:
        key = _task_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        rows = self.connection.execute(
            "SELECT * FROM requests WHERE run_id=? AND task_id=? "
            "AND experiment_id=? AND arm_spec_id=? AND repeat=? "
            "ORDER BY attempt, request_seq",
            key,
        ).fetchall()
        return [self._request_dict(row) for row in rows]

    def task_token_total(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        experiment_id: str = EXPERIMENT_ID,
    ) -> int:
        """Sum all persisted request usage, including interrupted prior attempts."""

        key = _task_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        rows = self.connection.execute(
            "SELECT usage_json FROM requests WHERE run_id=? AND task_id=? "
            "AND experiment_id=? AND arm_spec_id=? AND repeat=?",
            key,
        ).fetchall()
        total = 0
        for row in rows:
            usage = _json_load(row["usage_json"])
            if not isinstance(usage, dict):
                continue
            tokens = usage.get("total_tokens")
            if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0:
                total += tokens
        return total

    def task_elapsed_ms(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        experiment_id: str = EXPERIMENT_ID,
    ) -> int:
        """Sum finished attempt durations for cumulative resumed-task timing."""

        key = _task_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        rows = self.connection.execute(
            "SELECT started_at, finished_at FROM attempts "
            "WHERE run_id=? AND task_id=? AND experiment_id=? AND arm_spec_id=? "
            "AND repeat=? AND finished_at IS NOT NULL",
            key,
        ).fetchall()
        elapsed_ms = 0
        for row in rows:
            try:
                started = datetime.fromisoformat(row["started_at"])
                finished = datetime.fromisoformat(row["finished_at"])
            except (TypeError, ValueError):
                continue
            elapsed_ms += max(0, int(round((finished - started).total_seconds() * 1000)))
        return elapsed_ms

    def get_request(self, request_id: str) -> dict[str, Any]:
        row = self.connection.execute(
            "SELECT * FROM requests WHERE request_id=?", (request_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown request: {request_id}")
        return self._request_dict(row)

    @staticmethod
    def _request_dict(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        for field in ("request", "response", "usage", "error"):
            data[field] = _json_load(data.pop(f"{field}_json"))
        return data

    def can_send(self, request_id: str) -> bool:
        return self.get_request(request_id)["status"] == "prepared"

    def mark_request_sent(self, request_id: str) -> None:
        with self._transaction():
            cursor = self.connection.execute(
                """
                UPDATE requests
                SET status='request_sent', sent_at=?
                WHERE request_id=? AND status='prepared'
                """,
                (_now(), request_id),
            )
            if cursor.rowcount != 1:
                raise InvalidStateError("only a prepared request can be marked sent")

    def record_pre_send_failure(self, request_id: str, error: Any) -> None:
        with self._transaction():
            cursor = self.connection.execute(
                """
                UPDATE requests
                SET status='failed_before_send', error_json=?, received_at=?
                WHERE request_id=? AND status='prepared'
                """,
                (_json_dump(error), _now(), request_id),
            )
            if cursor.rowcount != 1:
                raise InvalidStateError("only a prepared request can fail before send")

    def record_response(
        self,
        request_id: str,
        *,
        response: Mapping[str, Any],
        usage: Mapping[str, Any] | None = None,
        provider_request_id: str | None = None,
    ) -> None:
        with self._transaction():
            cursor = self.connection.execute(
                """
                UPDATE requests
                SET status='response_received', response_json=?, usage_json=?,
                    provider_request_id=?, received_at=?
                WHERE request_id=? AND status='request_sent'
                """,
                (
                    _json_dump(dict(response)),
                    _json_dump(dict(usage)) if usage is not None else None,
                    provider_request_id,
                    _now(),
                    request_id,
                ),
            )
            if cursor.rowcount != 1:
                raise InvalidStateError("response requires a sent request")

    def record_request_error(self, request_id: str, error: Any) -> None:
        """Attach an error without claiming that an already-sent call was not processed."""

        with self._transaction():
            cursor = self.connection.execute(
                """
                UPDATE requests SET error_json=?
                WHERE request_id=? AND status='request_sent'
                """,
                (_json_dump(error), request_id),
            )
            if cursor.rowcount != 1:
                raise InvalidStateError("request error requires a sent request")

    def unresolved_requests(self, run_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM requests WHERE status='request_unknown'"
        params: tuple[Any, ...] = ()
        if run_id is not None:
            sql += " AND run_id=?"
            params = (run_id,)
        rows = self.connection.execute(sql + " ORDER BY created_at", params).fetchall()
        return [self._request_dict(row) for row in rows]

    def recover(
        self,
        run_id: str | None = None,
        *,
        fail_on_running: bool = False,
    ) -> dict[str, int]:
        """Recover after restart without ever replaying an uncertain request.

        By default a caller may explicitly reclaim interrupted running tasks.
        Evaluation startup passes ``fail_on_running=True`` unless the operator
        confirms recovery, so a second live worker cannot invalidate the first
        worker's in-flight requests.
        """

        now = _now()
        request_filter = " AND run_id=?" if run_id is not None else ""
        request_params = (run_id,) if run_id is not None else ()
        task_filter = " AND run_id=?" if run_id is not None else ""
        task_params = (run_id,) if run_id is not None else ()
        with self._transaction():
            if fail_on_running:
                active = self.connection.execute(
                    f"SELECT COUNT(*) FROM tasks WHERE status='running'{task_filter}",
                    task_params,
                ).fetchone()[0]
                if active:
                    raise InvalidStateError(
                        "active workers hold running tasks; retry with explicit "
                        "interrupted recovery only after confirming they are stopped"
                    )
            prepared = self.connection.execute(
                f"""
                UPDATE requests
                SET status='failed_before_send', error_json=?, received_at=?
                WHERE status='prepared'{request_filter}
                """,
                (_json_dump({"code": "interrupted_before_send"}), now, *request_params),
            ).rowcount
            unknown = self.connection.execute(
                f"""
                UPDATE requests
                SET status='request_unknown', reconciled_at=?
                WHERE status='request_sent'{request_filter}
                """,
                (now, *request_params),
            ).rowcount
            self.connection.execute(
                f"""
                UPDATE tasks
                SET status='needs_reconciliation', updated_at=?
                WHERE status='running'{task_filter} AND EXISTS (
                    SELECT 1 FROM requests
                    WHERE requests.run_id=tasks.run_id
                      AND requests.task_id=tasks.task_id
                      AND requests.experiment_id=tasks.experiment_id
                      AND requests.arm_spec_id=tasks.arm_spec_id
                      AND requests.repeat=tasks.repeat
                      AND requests.status='request_unknown'
                )
                """,
                (now, *task_params),
            )
            reclaimed = self.connection.execute(
                f"""
                UPDATE tasks
                SET status='pending', worker_id=NULL, updated_at=?
                WHERE status='running'{task_filter} AND NOT EXISTS (
                    SELECT 1 FROM requests
                    WHERE requests.run_id=tasks.run_id
                      AND requests.task_id=tasks.task_id
                      AND requests.experiment_id=tasks.experiment_id
                      AND requests.arm_spec_id=tasks.arm_spec_id
                      AND requests.repeat=tasks.repeat
                      AND requests.status='request_unknown'
                )
                """,
                (now, *task_params),
            ).rowcount
            self.connection.execute(
                f"""
                UPDATE attempts
                SET status='error', error_json=?, finished_at=?
                WHERE status='running'{task_filter} AND EXISTS (
                    SELECT 1 FROM tasks
                    WHERE tasks.run_id=attempts.run_id
                      AND tasks.task_id=attempts.task_id
                      AND tasks.experiment_id=attempts.experiment_id
                      AND tasks.arm_spec_id=attempts.arm_spec_id
                      AND tasks.repeat=attempts.repeat
                      AND tasks.status IN ('pending', 'needs_reconciliation')
                )
                """,
                (_json_dump({"code": "interrupted_attempt"}), now, *task_params),
            )
        return {
            "prepared_to_failed_before_send": prepared,
            "sent_to_request_unknown": unknown,
            "running_tasks_reclaimed": reclaimed,
        }

    def reconcile_request(
        self,
        request_id: str,
        *,
        processed: bool,
        response: Mapping[str, Any] | None = None,
        usage: Mapping[str, Any] | None = None,
        provider_request_id: str | None = None,
        note: str,
    ) -> None:
        if processed and response is None:
            raise ValueError("processed reconciliation requires the provider response")
        if not isinstance(note, str) or not note.strip():
            raise ValueError("reconciliation requires a non-empty audit note")
        with self._transaction():
            row = self.connection.execute(
                "SELECT * FROM requests WHERE request_id=?", (request_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown request: {request_id}")
            if row["status"] != "request_unknown":
                raise InvalidStateError("only request_unknown can be reconciled")
            now = _now()
            self.connection.execute(
                """
                UPDATE requests
                SET status=?, response_json=?, usage_json=?, provider_request_id=?,
                    reconciliation_note=?, reconciled_at=?
                WHERE request_id=? AND status='request_unknown'
                """,
                (
                    "response_received" if processed else "not_processed",
                    _json_dump(dict(response)) if response is not None else None,
                    _json_dump(dict(usage)) if usage is not None else None,
                    provider_request_id,
                    note,
                    now,
                    request_id,
                ),
            )
            self.connection.execute(
                """
                UPDATE tasks
                SET status='pending', worker_id=NULL, updated_at=?
                WHERE run_id=? AND task_id=? AND experiment_id=?
                  AND arm_spec_id=? AND repeat=? AND status='needs_reconciliation'
                  AND NOT EXISTS (
                      SELECT 1 FROM requests sibling
                      WHERE sibling.run_id=tasks.run_id
                        AND sibling.task_id=tasks.task_id
                        AND sibling.experiment_id=tasks.experiment_id
                        AND sibling.arm_spec_id=tasks.arm_spec_id
                        AND sibling.repeat=tasks.repeat
                        AND sibling.status='request_unknown'
                  )
                """,
                (
                    now,
                    row["run_id"],
                    row["task_id"],
                    row["experiment_id"],
                    row["arm_spec_id"],
                    row["repeat"],
                ),
            )

    def _record_event(
        self,
        *,
        run_id: str,
        kind: str,
        task_id: str | None = None,
        experiment_id: str | None = None,
        arm_spec_id: str | None = None,
        repeat: int | None = None,
        attempt_no: int | None = None,
        detail: Any = None,
        event_id: str | None = None,
    ) -> str:
        event_id = event_id or f"evt_{uuid.uuid4().hex}"
        self.connection.execute(
            """
            INSERT INTO events (
                event_id, run_id, task_id, experiment_id, arm_spec_id,
                repeat, attempt_no, kind, detail_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                run_id,
                task_id,
                experiment_id,
                arm_spec_id,
                repeat,
                attempt_no,
                kind,
                _json_dump(detail) if detail is not None else None,
                _now(),
            ),
        )
        return event_id

    def _unit_key(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        experiment_id: str,
    ) -> tuple[str, str, str, str, int]:
        return _task_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )

    def register_unit(
        self,
        run_id: str,
        *,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        payload: Mapping[str, Any],
        experiment_id: str = EXPERIMENT_ID,
        blinded_arm_code: str | None = None,
        group_id: str | None = None,
        stratum: str | None = None,
    ) -> None:
        """Register one task-arm-repeat unit in state ``queued``."""

        if experiment_id == LEGACY_EXPERIMENT_ID and blinded_arm_code is None:
            blinded_arm_code = arm_spec_id
        key = self._unit_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        if experiment_id == EXPERIMENT_ID and blinded_arm_code is None:
            raise ValueError("MECH-V1.5-R5 requires a blinded_arm_code")
        run = self.connection.execute(
            "SELECT experiment_id FROM runs WHERE run_id=?", (run_id,)
        ).fetchone()
        if run is None or run["experiment_id"] != experiment_id:
            raise ValueError("unit experiment_id does not match its run")
        with self._transaction():
            existing = self.connection.execute(
                """
                SELECT 1 FROM units
                WHERE run_id=? AND task_id=? AND experiment_id=?
                  AND arm_spec_id=? AND repeat=?
                """,
                key,
            ).fetchone()
            if existing is not None:
                raise InvalidStateError("unit is already registered")
            now = _now()
            payload_json = _json_dump(dict(payload))
            self.connection.execute(
                """
                INSERT INTO units (
                    run_id, task_id, experiment_id, arm_spec_id, blinded_arm_code,
                    repeat, status, payload_json, group_id, stratum,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?)
                """,
                (
                    key[0], key[1], key[2], key[3], blinded_arm_code, key[4],
                    payload_json, group_id, stratum, now, now,
                ),
            )
            self.connection.execute(
                """
                INSERT OR IGNORE INTO budget_ledger (run_id, updated_at)
                VALUES (?, ?)
                """,
                (run_id, now),
            )
            self._record_event(
                run_id=run_id,
                kind="unit_queued",
                task_id=task_id,
                experiment_id=experiment_id,
                arm_spec_id=arm_spec_id,
                repeat=repeat,
                detail={
                    "blinded_arm_code": blinded_arm_code,
                    "payload_sha256": hashlib.sha256(
                        payload_json.encode("utf-8")
                    ).hexdigest(),
                },
            )

    @staticmethod
    def _unit_dict(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["payload"] = _json_load(data.pop("payload_json"))
        data["final_record"] = _json_load(data.pop("final_record_json"))
        data["error"] = _json_load(data.pop("error_json"))
        data["audit"] = _json_load(data.pop("audit_json", None))
        data["budget_violation"] = bool(data["budget_violation"])
        return data

    def get_unit(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        experiment_id: str = EXPERIMENT_ID,
    ) -> dict[str, Any]:
        key = self._unit_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        row = self.connection.execute(
            """
            SELECT * FROM units
            WHERE run_id=? AND task_id=? AND experiment_id=? AND arm_spec_id=? AND repeat=?
            """,
            key,
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown unit: {key}")
        return self._unit_dict(row)

    def list_units(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM units WHERE run_id=? ORDER BY created_at, task_id",
            (run_id,),
        ).fetchall()
        return [self._unit_dict(row) for row in rows]

    def list_events(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM events WHERE run_id=? ORDER BY created_at, event_id",
            (run_id,),
        ).fetchall()
        events = []
        for row in rows:
            data = dict(row)
            data["detail"] = _json_load(data.pop("detail_json"))
            events.append(data)
        return events

    def record_event(
        self,
        run_id: str,
        kind: str,
        *,
        task_id: str | None = None,
        experiment_id: str | None = None,
        arm_spec_id: str | None = None,
        repeat: int | None = None,
        attempt_no: int | None = None,
        detail: Any = None,
    ) -> str:
        """Persist one audit event without changing unit state."""

        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("event kind must be a non-empty string")
        with self._transaction():
            return self._record_event(
                run_id=run_id,
                kind=kind,
                task_id=task_id,
                experiment_id=experiment_id,
                arm_spec_id=arm_spec_id,
                repeat=repeat,
                attempt_no=attempt_no,
                detail=detail,
            )

    def _apply_transition(
        self,
        key: tuple[str, str, str, str, int],
        *,
        expected: str,
        target: str,
        worker_id: str | None | object = None,
        detail: Any = None,
    ) -> None:
        if target not in UNIT_STATUSES:
            raise ValueError(f"unknown unit status: {target}")
        if target not in _UNIT_TRANSITIONS.get(expected, set()):
            raise InvalidStateError(f"illegal unit transition: {expected} -> {target}")
        now = _now()
        if target in {"queued", "terminal"}:
            cursor = self.connection.execute(
                """
                UPDATE units SET status=?, worker_id=NULL, updated_at=?
                WHERE run_id=? AND task_id=? AND experiment_id=?
                  AND arm_spec_id=? AND repeat=? AND status=?
                """,
                (target, now, *key, expected),
            )
        elif worker_id is not None:
            cursor = self.connection.execute(
                """
                UPDATE units SET status=?, worker_id=?, updated_at=?
                WHERE run_id=? AND task_id=? AND experiment_id=?
                  AND arm_spec_id=? AND repeat=? AND status=?
                """,
                (target, worker_id, now, *key, expected),
            )
        else:
            cursor = self.connection.execute(
                """
                UPDATE units SET status=?, updated_at=?
                WHERE run_id=? AND task_id=? AND experiment_id=?
                  AND arm_spec_id=? AND repeat=? AND status=?
                """,
                (target, now, *key, expected),
            )
        if cursor.rowcount != 1:
            raise InvalidStateError(
                f"unit is missing or not in expected status {expected}"
            )
        self._record_event(
            run_id=key[0],
            kind=f"unit_{target}",
            task_id=key[1],
            experiment_id=key[2],
            arm_spec_id=key[3],
            repeat=key[4],
            detail=detail,
        )

    def transition_unit(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        expected: str,
        target: str,
        experiment_id: str = EXPERIMENT_ID,
        detail: Any = None,
    ) -> None:
        key = self._unit_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        with self._transaction():
            self._apply_transition(
                key, expected=expected, target=target, detail=detail
            )

    def claim_unit(
        self,
        run_id: str,
        *,
        worker_id: str,
        task_id: str | None = None,
        arm_spec_id: str | None = None,
        repeat: int | None = None,
    ) -> dict[str, Any] | None:
        """Atomically move one queued unit to ``reserved``.

        Optional identity filters let a runner claim one specific unit without
        guessing queue order; omitted filters keep FIFO behaviour.
        """

        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string")
        clauses = ["run_id=?", "status='queued'"]
        params: list[Any] = [run_id]
        if task_id is not None:
            clauses.append("task_id=?")
            params.append(task_id)
        if arm_spec_id is not None:
            clauses.append("arm_spec_id=?")
            params.append(arm_spec_id)
        if repeat is not None:
            clauses.append("repeat=?")
            params.append(repeat)
        with self._transaction():
            row = self.connection.execute(
                """
                SELECT run_id, task_id, experiment_id, arm_spec_id, repeat
                FROM units
                WHERE """
                + " AND ".join(clauses)
                + """
                ORDER BY created_at, rowid
                LIMIT 1
                """,
                tuple(params),
            ).fetchone()
            if row is None:
                return None
            key = tuple(row)
            self._apply_transition(
                key,
                expected="queued",
                target="reserved",
                worker_id=worker_id,
                detail={"worker_id": worker_id},
            )
            return self.get_unit(
                key[0], key[1], key[3], key[4], experiment_id=key[2]
            )

    def _ledger_row(self, run_id: str) -> sqlite3.Row:
        row = self.connection.execute(
            "SELECT * FROM budget_ledger WHERE run_id=?", (run_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown budget ledger for run: {run_id}")
        return row

    def reserve_unit_budget(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        experiment_id: str = EXPERIMENT_ID,
        attempt_no: int | None = None,
        detail: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Transactionally reserve prompt+completion tokens before a call."""

        for name, value in (
            ("prompt_tokens", prompt_tokens),
            ("completion_tokens", completion_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if prompt_tokens + completion_tokens <= 0:
            raise ValueError("a reservation must reserve at least one token")
        key = self._unit_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        with self._transaction():
            unit = self.connection.execute(
                """
                SELECT * FROM units
                WHERE run_id=? AND task_id=? AND experiment_id=?
                  AND arm_spec_id=? AND repeat=?
                """,
                key,
            ).fetchone()
            if unit is None:
                raise KeyError(f"unknown unit: {key}")
            if unit["status"] not in {"reserved", "request_prepared"}:
                raise InvalidStateError(
                    "budget can only be reserved for a reserved unit"
                )
            unit_total = (
                unit["reserved_prompt"]
                + unit["reserved_completion"]
                + unit["settled_prompt"]
                + unit["settled_completion"]
            )
            if unit_total + prompt_tokens + completion_tokens > UNIT_TOKEN_CAP:
                raise UnitBudgetError(
                    f"unit token cap {UNIT_TOKEN_CAP} would be exceeded "
                    f"({unit_total + prompt_tokens + completion_tokens})"
                )
            ledger = self._ledger_row(run_id)
            prompt_total = ledger["prompt_reserved"] + ledger["prompt_settled"]
            completion_total = (
                ledger["completion_reserved"] + ledger["completion_settled"]
            )
            if prompt_total + prompt_tokens > BATCH_PROMPT_STOP:
                raise BatchBudgetStop(
                    f"batch prompt stop line {BATCH_PROMPT_STOP} would be crossed "
                    f"({prompt_total + prompt_tokens})"
                )
            if completion_total + completion_tokens > BATCH_COMPLETION_STOP:
                raise BatchBudgetStop(
                    f"batch completion stop line {BATCH_COMPLETION_STOP} would be crossed "
                    f"({completion_total + completion_tokens})"
                )
            now = _now()
            self.connection.execute(
                """
                UPDATE units
                SET reserved_prompt = reserved_prompt + ?,
                    reserved_completion = reserved_completion + ?,
                    attempt_count = attempt_count + 1,
                    updated_at = ?
                WHERE run_id=? AND task_id=? AND experiment_id=?
                  AND arm_spec_id=? AND repeat=?
                """,
                (prompt_tokens, completion_tokens, now, *key),
            )
            self.connection.execute(
                """
                UPDATE budget_ledger
                SET prompt_reserved = prompt_reserved + ?,
                    completion_reserved = completion_reserved + ?,
                    updated_at = ?
                WHERE run_id=?
                """,
                (prompt_tokens, completion_tokens, now, run_id),
            )
            unit_after = unit_total + prompt_tokens + completion_tokens
            prompt_after = prompt_total + prompt_tokens
            completion_after = completion_total + completion_tokens
            self._record_event(
                run_id=run_id,
                kind="budget_reserved",
                task_id=task_id,
                experiment_id=experiment_id,
                arm_spec_id=arm_spec_id,
                repeat=repeat,
                attempt_no=attempt_no,
                detail={
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "unit_total_after": unit_after,
                    "unit_remaining": UNIT_TOKEN_CAP - unit_after,
                    **dict(detail or {}),
                },
            )
            warn = (
                prompt_after / BATCH_PROMPT_STOP >= BATCH_WARN_RATIO
                or completion_after / BATCH_COMPLETION_STOP >= BATCH_WARN_RATIO
            )
            if warn:
                self._record_event(
                    run_id=run_id,
                    kind="budget_warning",
                    task_id=task_id,
                    experiment_id=experiment_id,
                    arm_spec_id=arm_spec_id,
                    repeat=repeat,
                    detail={
                        "prompt_ratio": prompt_after / BATCH_PROMPT_STOP,
                        "completion_ratio": completion_after / BATCH_COMPLETION_STOP,
                    },
                )
            return {
                "unit_total_after": unit_after,
                "unit_remaining": UNIT_TOKEN_CAP - unit_after,
                "prompt_ratio": prompt_after / BATCH_PROMPT_STOP,
                "completion_ratio": completion_after / BATCH_COMPLETION_STOP,
                "warning": warn,
            }

    def settle_unit_budget(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        prompt_reserved: int,
        completion_reserved: int,
        actual_prompt: int,
        actual_completion: int,
        experiment_id: str = EXPERIMENT_ID,
        attempt_no: int | None = None,
    ) -> dict[str, Any]:
        """Release a reservation and record the actual usage."""

        for name, value in (
            ("prompt_reserved", prompt_reserved),
            ("completion_reserved", completion_reserved),
            ("actual_prompt", actual_prompt),
            ("actual_completion", actual_completion),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        key = self._unit_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        with self._transaction():
            return self._settle_unit_budget_locked(
                key,
                run_id=run_id,
                task_id=task_id,
                arm_spec_id=arm_spec_id,
                repeat=repeat,
                experiment_id=experiment_id,
                prompt_reserved=prompt_reserved,
                completion_reserved=completion_reserved,
                actual_prompt=actual_prompt,
                actual_completion=actual_completion,
                attempt_no=attempt_no,
            )

    def _settle_unit_budget_locked(
        self,
        key: tuple[str, str, str, str, int],
        *,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        experiment_id: str,
        prompt_reserved: int,
        completion_reserved: int,
        actual_prompt: int,
        actual_completion: int,
        attempt_no: int | None,
    ) -> dict[str, Any]:
        """Settlement body for callers that already hold ``BEGIN IMMEDIATE``.

        Extracted verbatim from ``settle_unit_budget`` so unit reconciliation can
        settle and change state in one transaction without changing the public
        method's signature or semantics.
        """

        unit = self.connection.execute(
            """
            SELECT * FROM units
            WHERE run_id=? AND task_id=? AND experiment_id=?
              AND arm_spec_id=? AND repeat=?
            """,
            key,
        ).fetchone()
        if unit is None:
            raise KeyError(f"unknown unit: {key}")
        if (
            unit["reserved_prompt"] < prompt_reserved
            or unit["reserved_completion"] < completion_reserved
        ):
            raise InvalidStateError("settlement exceeds the recorded reservation")
        ledger = self._ledger_row(run_id)
        if (
            ledger["prompt_reserved"] < prompt_reserved
            or ledger["completion_reserved"] < completion_reserved
        ):
            raise InvalidStateError("ledger reservation is inconsistent")
        settled_prompt = unit["settled_prompt"] + actual_prompt
        settled_completion = unit["settled_completion"] + actual_completion
        violation = settled_prompt + settled_completion > UNIT_TOKEN_CAP
        now = _now()
        self.connection.execute(
            """
            UPDATE units
            SET reserved_prompt = reserved_prompt - ?,
                reserved_completion = reserved_completion - ?,
                settled_prompt = settled_prompt + ?,
                settled_completion = settled_completion + ?,
                budget_violation = CASE WHEN ? THEN 1 ELSE budget_violation END,
                updated_at = ?
            WHERE run_id=? AND task_id=? AND experiment_id=?
              AND arm_spec_id=? AND repeat=?
            """,
            (
                prompt_reserved, completion_reserved,
                actual_prompt, actual_completion,
                1 if violation else 0,
                now, *key,
            ),
        )
        self.connection.execute(
            """
            UPDATE budget_ledger
            SET prompt_reserved = prompt_reserved - ?,
                completion_reserved = completion_reserved - ?,
                prompt_settled = prompt_settled + ?,
                completion_settled = completion_settled + ?,
                updated_at = ?
            WHERE run_id=?
            """,
            (
                prompt_reserved, completion_reserved,
                actual_prompt, actual_completion, now, run_id,
            ),
        )
        detail = {
            "prompt_reserved": prompt_reserved,
            "completion_reserved": completion_reserved,
            "actual_prompt": actual_prompt,
            "actual_completion": actual_completion,
            "unit_settled_total": settled_prompt + settled_completion,
            "budget_violation": violation,
        }
        self._record_event(
            run_id=run_id,
            kind="budget_settled",
            task_id=task_id,
            experiment_id=experiment_id,
            arm_spec_id=arm_spec_id,
            repeat=repeat,
            attempt_no=attempt_no,
            detail=detail,
        )
        if violation:
            self._record_event(
                run_id=run_id,
                kind="budget_violation",
                task_id=task_id,
                experiment_id=experiment_id,
                arm_spec_id=arm_spec_id,
                repeat=repeat,
                attempt_no=attempt_no,
                detail=detail,
            )
        ledger_after = self._ledger_row(run_id)
        if (
            ledger_after["prompt_settled"] > BATCH_PROMPT_STOP
            or ledger_after["completion_settled"] > BATCH_COMPLETION_STOP
        ):
            self._record_event(
                run_id=run_id,
                kind="batch_stop_exceeded",
                task_id=task_id,
                experiment_id=experiment_id,
                arm_spec_id=arm_spec_id,
                repeat=repeat,
                attempt_no=attempt_no,
                detail={
                    "prompt_settled": ledger_after["prompt_settled"],
                    "completion_settled": ledger_after["completion_settled"],
                },
            )
        return detail

    def reconcile_unit(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        ruling: str,
        note: str,
        reconciliation_id: str,
        actual_prompt: int = 0,
        actual_completion: int = 0,
        prompt_reserved: int | None = None,
        completion_reserved: int | None = None,
        first_pass_success: bool = False,
        pass_at_3: bool = False,
        terminal_success: bool = False,
        final_record: Mapping[str, Any] | None = None,
        error: Any = None,
        experiment_id: str = EXPERIMENT_ID,
    ) -> dict[str, Any]:
        """Apply one audited manual ruling to a ``needs_reconciliation`` unit.

        ``settle`` records actual usage and closes the unit as terminal;
        ``release`` closes it without claiming usage; ``requeue`` releases the
        reservation and returns the unit to ``queued``.  ``reconciliation_id``
        is the durable idempotency key: replaying an identical ruling returns
        the persisted result without settling or transitioning twice.
        """

        if ruling not in _UNIT_RECONCILIATION_RULINGS:
            raise ValueError(f"unknown reconciliation ruling: {ruling}")
        if not isinstance(note, str) or not note.strip():
            raise ValueError("reconciliation requires a non-empty audit note")
        if not isinstance(reconciliation_id, str) or not reconciliation_id.strip():
            raise ValueError("reconciliation_id must be a non-empty string")
        for name, value in (
            ("actual_prompt", actual_prompt),
            ("actual_completion", actual_completion),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name, value in (
            ("prompt_reserved", prompt_reserved),
            ("completion_reserved", completion_reserved),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer or None")
        for name, value in (
            ("first_pass_success", first_pass_success),
            ("pass_at_3", pass_at_3),
            ("terminal_success", terminal_success),
        ):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a bool")
        if terminal_success and not pass_at_3:
            raise ValueError("terminal_success implies pass_at_3")
        try:
            final_json = (
                _json_dump(dict(final_record)) if final_record is not None else None
            )
            error_json = _json_dump(error) if error is not None else None
        except (TypeError, ValueError) as exc:
            raise ValueError("final_record and error must be JSON-serializable") from exc

        key = self._unit_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        fingerprint = hashlib.sha256(
            _json_dump(
                {
                    "key": key,
                    "ruling": ruling,
                    "note": note,
                    "reconciliation_id": reconciliation_id,
                    "actual_prompt": actual_prompt,
                    "actual_completion": actual_completion,
                    "prompt_reserved": prompt_reserved,
                    "completion_reserved": completion_reserved,
                    "first_pass_success": first_pass_success,
                    "pass_at_3": pass_at_3,
                    "terminal_success": terminal_success,
                    "final_json": final_json,
                    "error_json": error_json,
                }
            ).encode("utf-8")
        ).hexdigest()
        event_id = f"rec_{reconciliation_id}"

        with self._transaction():
            prior = self.connection.execute(
                "SELECT detail_json FROM events WHERE event_id=?", (event_id,)
            ).fetchone()
            if prior is not None:
                detail = _json_load(prior["detail_json"]) or {}
                if detail.get("fingerprint") != fingerprint:
                    raise InvalidStateError(
                        "reconciliation_id was already used with different parameters"
                    )
                unit = self.connection.execute(
                    """
                    SELECT * FROM units
                    WHERE run_id=? AND task_id=? AND experiment_id=?
                      AND arm_spec_id=? AND repeat=?
                    """,
                    key,
                ).fetchone()
                if unit is None:
                    raise KeyError(f"unknown unit: {key}")
                result = dict(detail.get("result") or {})
                if ruling == "requeue":
                    if unit["status"] == "needs_reconciliation":
                        raise InvalidStateError(
                            "reconciliation replay found an unrequeued unit"
                        )
                elif unit["status"] != "terminal":
                    raise InvalidStateError(
                        "reconciliation replay unit status no longer matches the ruling"
                    )
                if ruling != "requeue":
                    for field in (
                        "reserved_prompt", "reserved_completion",
                        "settled_prompt", "settled_completion",
                    ):
                        if unit[field] != result.get(field):
                            raise InvalidStateError(
                                f"reconciliation replay budget field changed: {field}"
                            )
                self._record_event(
                    run_id=run_id,
                    kind="unit_reconciliation_replay",
                    task_id=task_id,
                    experiment_id=experiment_id,
                    arm_spec_id=arm_spec_id,
                    repeat=repeat,
                    detail={
                        "reconciliation_id": reconciliation_id,
                        "original_event_id": event_id,
                        "ruling": ruling,
                        "fingerprint": fingerprint,
                    },
                )
                return result

            unit = self.connection.execute(
                """
                SELECT * FROM units
                WHERE run_id=? AND task_id=? AND experiment_id=?
                  AND arm_spec_id=? AND repeat=?
                """,
                key,
            ).fetchone()
            if unit is None:
                raise KeyError(f"unknown unit: {key}")
            if unit["status"] != "needs_reconciliation":
                raise InvalidStateError(
                    "only needs_reconciliation units can be reconciled"
                )
            reserved_prompt = (
                unit["reserved_prompt"]
                if prompt_reserved is None
                else prompt_reserved
            )
            reserved_completion = (
                unit["reserved_completion"]
                if completion_reserved is None
                else completion_reserved
            )
            if (
                reserved_prompt > unit["reserved_prompt"]
                or reserved_completion > unit["reserved_completion"]
            ):
                raise InvalidStateError("settlement exceeds the recorded reservation")

            if ruling == "requeue":
                self._apply_transition(
                    key,
                    expected="needs_reconciliation",
                    target="queued",
                    detail={
                        "reason": "manual_reconciliation",
                        "ruling": ruling,
                        "note": note,
                        "reconciliation_id": reconciliation_id,
                    },
                )
                settlement = self._settle_unit_budget_locked(
                    key,
                    run_id=run_id,
                    task_id=task_id,
                    arm_spec_id=arm_spec_id,
                    repeat=repeat,
                    experiment_id=experiment_id,
                    prompt_reserved=reserved_prompt,
                    completion_reserved=reserved_completion,
                    actual_prompt=0,
                    actual_completion=0,
                    attempt_no=None,
                )
                target_status = "queued"
            else:
                settlement = self._settle_unit_budget_locked(
                    key,
                    run_id=run_id,
                    task_id=task_id,
                    arm_spec_id=arm_spec_id,
                    repeat=repeat,
                    experiment_id=experiment_id,
                    prompt_reserved=reserved_prompt,
                    completion_reserved=reserved_completion,
                    actual_prompt=actual_prompt,
                    actual_completion=actual_completion,
                    attempt_no=None,
                )
                self._apply_transition(
                    key,
                    expected="needs_reconciliation",
                    target="terminal",
                    detail={
                        "reason": "manual_reconciliation",
                        "ruling": ruling,
                        "note": note,
                        "reconciliation_id": reconciliation_id,
                    },
                )
                target_status = "terminal"
                record = dict(final_record or {})
                record.setdefault("reconciliation_id", reconciliation_id)
                record.setdefault("ruling", ruling)
                record.setdefault("note", note)
                effective_error = error if error is not None else (
                    {"kind": "manual_release", "message": note}
                    if ruling == "release"
                    else None
                )
                now = _now()
                cursor = self.connection.execute(
                    """
                    UPDATE units
                    SET first_pass_success=?, pass_at_3=?,
                        ever_valid_across_repeats=?, terminal_success=?,
                        terminal_missed_valid=?, final_record_json=?, error_json=?,
                        finished_at=?, updated_at=?
                    WHERE run_id=? AND task_id=? AND experiment_id=?
                      AND arm_spec_id=? AND repeat=? AND status='terminal'
                    """,
                    (
                        int(first_pass_success), int(pass_at_3), int(pass_at_3),
                        int(terminal_success), int(pass_at_3 and not terminal_success),
                        _json_dump(record),
                        _json_dump(effective_error) if effective_error is not None else None,
                        now, now, *key,
                    ),
                )
                if cursor.rowcount != 1:
                    raise InvalidStateError("could not persist reconciliation result flags")

            unit_after = self.connection.execute(
                """
                SELECT status, reserved_prompt, reserved_completion,
                       settled_prompt, settled_completion
                FROM units
                WHERE run_id=? AND task_id=? AND experiment_id=?
                  AND arm_spec_id=? AND repeat=?
                """,
                key,
            ).fetchone()
            result = {
                "ruling": ruling,
                "reconciliation_id": reconciliation_id,
                "status": target_status,
                "reserved_prompt": unit_after["reserved_prompt"],
                "reserved_completion": unit_after["reserved_completion"],
                "settled_prompt": unit_after["settled_prompt"],
                "settled_completion": unit_after["settled_completion"],
                "settlement": settlement,
            }
            self._record_event(
                run_id=run_id,
                kind="unit_reconciliation",
                task_id=task_id,
                experiment_id=experiment_id,
                arm_spec_id=arm_spec_id,
                repeat=repeat,
                detail={
                    "reconciliation_id": reconciliation_id,
                    "ruling": ruling,
                    "note": note,
                    "fingerprint": fingerprint,
                    "result": result,
                },
                event_id=event_id,
            )
            return result

    def settle_unit(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        reconciliation_id: str,
        note: str,
        actual_prompt: int,
        actual_completion: int,
        prompt_reserved: int | None = None,
        completion_reserved: int | None = None,
        first_pass_success: bool = False,
        pass_at_3: bool = False,
        terminal_success: bool = False,
        final_record: Mapping[str, Any] | None = None,
        error: Any = None,
        experiment_id: str = EXPERIMENT_ID,
    ) -> dict[str, Any]:
        """Settle usage and close a reconciled unit as terminal."""

        return self.reconcile_unit(
            run_id, task_id, arm_spec_id, repeat,
            ruling="settle",
            note=note,
            reconciliation_id=reconciliation_id,
            actual_prompt=actual_prompt,
            actual_completion=actual_completion,
            prompt_reserved=prompt_reserved,
            completion_reserved=completion_reserved,
            first_pass_success=first_pass_success,
            pass_at_3=pass_at_3,
            terminal_success=terminal_success,
            final_record=final_record,
            error=error,
            experiment_id=experiment_id,
        )

    def release_unit(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        reconciliation_id: str,
        note: str,
        error: Any = None,
        experiment_id: str = EXPERIMENT_ID,
    ) -> dict[str, Any]:
        """Release the reservation and close the unit without claiming usage."""

        return self.reconcile_unit(
            run_id, task_id, arm_spec_id, repeat,
            ruling="release",
            note=note,
            reconciliation_id=reconciliation_id,
            error=(
                error if error is not None
                else {"kind": "manual_release", "message": note}
            ),
            experiment_id=experiment_id,
        )

    def requeue_unit(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        reconciliation_id: str,
        note: str,
        experiment_id: str = EXPERIMENT_ID,
    ) -> dict[str, Any]:
        """Release the reservation and return a reconciled unit to ``queued``."""

        return self.reconcile_unit(
            run_id, task_id, arm_spec_id, repeat,
            ruling="requeue",
            note=note,
            reconciliation_id=reconciliation_id,
            experiment_id=experiment_id,
        )

    def batch_budget_status(self, run_id: str) -> dict[str, Any]:
        ledger = self._ledger_row(run_id)
        prompt_used = ledger["prompt_reserved"] + ledger["prompt_settled"]
        completion_used = (
            ledger["completion_reserved"] + ledger["completion_settled"]
        )
        return {
            "prompt_settled": ledger["prompt_settled"],
            "prompt_reserved": ledger["prompt_reserved"],
            "completion_settled": ledger["completion_settled"],
            "completion_reserved": ledger["completion_reserved"],
            "prompt_ratio": prompt_used / BATCH_PROMPT_STOP,
            "completion_ratio": completion_used / BATCH_COMPLETION_STOP,
            "warning": (
                prompt_used / BATCH_PROMPT_STOP >= BATCH_WARN_RATIO
                or completion_used / BATCH_COMPLETION_STOP >= BATCH_WARN_RATIO
            ),
            "prompt_stopped": prompt_used >= BATCH_PROMPT_STOP,
            "completion_stopped": completion_used >= BATCH_COMPLETION_STOP,
        }

    def finalize_unit(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        first_pass_success: bool,
        pass_at_3: bool,
        terminal_success: bool,
        ever_valid_across_repeats: bool | None = None,
        terminal_missed_valid: bool | None = None,
        final_record: Mapping[str, Any] | None = None,
        error: Any = None,
        experiment_id: str = EXPERIMENT_ID,
    ) -> None:
        """Close a unit as ``terminal`` and persist its result flags."""

        if terminal_success and not pass_at_3:
            raise ValueError("terminal_success implies pass_at_3")
        if terminal_missed_valid is None:
            terminal_missed_valid = bool(pass_at_3 and not terminal_success)
        if ever_valid_across_repeats is None:
            ever_valid_across_repeats = bool(pass_at_3)
        key = self._unit_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        now = _now()
        with self._transaction():
            row = self.connection.execute(
                """
                SELECT status FROM units
                WHERE run_id=? AND task_id=? AND experiment_id=?
                  AND arm_spec_id=? AND repeat=?
                """,
                key,
            ).fetchone()
            if row is None or row["status"] not in {"verified", "response_recorded"}:
                raise InvalidStateError(
                    "only a verified or response_recorded unit can be finalized"
                )
            self.connection.execute(
                """
                UPDATE units
                SET status='terminal', first_pass_success=?, pass_at_3=?,
                    ever_valid_across_repeats=?, terminal_success=?,
                    terminal_missed_valid=?, final_record_json=?, error_json=?,
                    worker_id=NULL, updated_at=?, finished_at=?
                WHERE run_id=? AND task_id=? AND experiment_id=?
                  AND arm_spec_id=? AND repeat=?
                """,
                (
                    int(first_pass_success), int(pass_at_3),
                    int(ever_valid_across_repeats), int(terminal_success),
                    int(terminal_missed_valid),
                    _json_dump(dict(final_record)) if final_record is not None else None,
                    _json_dump(error) if error is not None else None,
                    now, now, *key,
                ),
            )
            self._record_event(
                run_id=run_id,
                kind="unit_terminal",
                task_id=task_id,
                experiment_id=experiment_id,
                arm_spec_id=arm_spec_id,
                repeat=repeat,
                detail={
                    "first_pass_success": bool(first_pass_success),
                    "pass_at_3": bool(pass_at_3),
                    "terminal_success": bool(terminal_success),
                    "terminal_missed_valid": bool(terminal_missed_valid),
                },
            )

    # -- §8.3 audit-field write paths and coverage -------------------------

    @staticmethod
    def _audit_assignments(
        scope: str, validated: Mapping[str, Any]
    ) -> tuple[list[str], list[Any]]:
        """Turn validated registry values into ``col=?`` assignments."""

        assignments: list[str] = []
        params: list[Any] = []
        for name, value in validated.items():
            spec = get_field(scope, name)
            if spec.carrier == "column":
                target = spec.column
            else:
                if "." in (spec.json_path or ""):
                    raise AuditFieldError(
                        f"{spec.field_id} is a sub-path inside a container and "
                        "cannot be written on its own"
                    )
                target = spec.json_path
                value = _json_dump(value) if value is not None else None
            assignments.append(f"{target}=?")
            params.append(value)
        return assignments, params

    def set_run_audit_fields(self, run_id: str, **fields: Any) -> dict[str, Any]:
        """Persist run-level section 8.3 fields (analysis plan, endpoint, ...)."""

        validated = validate_fields("run", fields)
        if not validated:
            raise AuditFieldError("no §8.3 run-level fields supplied")
        assignments, params = self._audit_assignments("run", validated)
        with self._transaction():
            if (
                self.connection.execute(
                    "SELECT 1 FROM runs WHERE run_id=?", (run_id,)
                ).fetchone()
                is None
            ):
                raise KeyError(f"unknown run: {run_id}")
            self.connection.execute(
                f"UPDATE runs SET {', '.join(assignments)} WHERE run_id=?",
                (*params, run_id),
            )
            self._record_event(
                run_id=run_id,
                kind="audit_run_fields_written",
                detail={"fields": sorted(validated)},
            )
        return dict(validated)

    def set_unit_audit_fields(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        experiment_id: str = EXPERIMENT_ID,
        **fields: Any,
    ) -> dict[str, Any]:
        """Persist unit-level section 8.3 fields (analysis, status, counters)."""

        key = self._unit_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        validated = validate_fields("unit", fields)
        if not validated:
            raise AuditFieldError("no §8.3 unit-level fields supplied")
        assignments, params = self._audit_assignments("unit", validated)
        with self._transaction():
            unit = self.connection.execute(
                """
                SELECT 1 FROM units
                WHERE run_id=? AND task_id=? AND experiment_id=?
                  AND arm_spec_id=? AND repeat=?
                """,
                key,
            ).fetchone()
            if unit is None:
                raise KeyError(f"unknown unit: {key}")
            self.connection.execute(
                f"""
                UPDATE units SET {', '.join(assignments)}, updated_at=?
                WHERE run_id=? AND task_id=? AND experiment_id=?
                  AND arm_spec_id=? AND repeat=?
                """,
                (*params, _now(), *key),
            )
            self._record_event(
                run_id=run_id,
                kind="audit_unit_fields_written",
                task_id=task_id,
                experiment_id=experiment_id,
                arm_spec_id=arm_spec_id,
                repeat=repeat,
                detail={"fields": sorted(validated)},
            )
        return dict(validated)

    def record_unit_audit(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        *,
        audit: Mapping[str, Any],
        experiment_id: str = EXPERIMENT_ID,
    ) -> None:
        """Persist the blind-audit block (dual annotation, kappa, guesses)."""

        self.set_unit_audit_fields(
            run_id,
            task_id,
            arm_spec_id,
            repeat,
            experiment_id=experiment_id,
            audit=audit,
        )
        self.record_event(
            run_id,
            "unit_audit_recorded",
            task_id=task_id,
            experiment_id=experiment_id,
            arm_spec_id=arm_spec_id,
            repeat=repeat,
            detail={"cohen_kappa": audit.get("cohen_kappa")},
        )

    def record_unit_attempt(
        self,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        attempt: int,
        *,
        experiment_id: str = EXPERIMENT_ID,
        **fields: Any,
    ) -> dict[str, Any]:
        """Upsert one per-attempt section 8.3 row for the unit track."""

        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
            raise ValueError("attempt must be an integer >= 1")
        payload = dict(fields)
        payload["attempt"] = attempt
        validated = validate_fields("attempt", payload)
        validated.pop("attempt")
        key = self._unit_key(
            run_id, task_id, arm_spec_id, repeat, experiment_id=experiment_id
        )
        assignments, params = self._audit_assignments("attempt", validated)
        now = _now()
        base_columns = [
            "run_id", "task_id", "experiment_id", "arm_spec_id",
            "repeat", "attempt", "created_at", "updated_at",
        ]
        base_values: list[Any] = [*key, attempt, now, now]
        with self._transaction():
            unit = self.connection.execute(
                """
                SELECT 1 FROM units
                WHERE run_id=? AND task_id=? AND experiment_id=?
                  AND arm_spec_id=? AND repeat=?
                """,
                key,
            ).fetchone()
            if unit is None:
                raise KeyError(f"unknown unit: {key}")
            if assignments:
                targets = ", ".join(
                    item.split("=", 1)[0] for item in assignments
                )
                update_set = ", ".join([*assignments, "updated_at=?"])
                self.connection.execute(
                    f"""
                    INSERT INTO unit_attempts ({', '.join(base_columns)}, {targets})
                    VALUES ({', '.join('?' for _ in base_columns)},
                            {', '.join('?' for _ in assignments)})
                    ON CONFLICT (run_id, task_id, experiment_id, arm_spec_id,
                                 repeat, attempt)
                    DO UPDATE SET {update_set}
                    """,
                    (*base_values, *params, *params, now),
                )
            else:
                self.connection.execute(
                    f"""
                    INSERT INTO unit_attempts ({', '.join(base_columns)})
                    VALUES ({', '.join('?' for _ in base_columns)})
                    ON CONFLICT (run_id, task_id, experiment_id, arm_spec_id,
                                 repeat, attempt) DO NOTHING
                    """,
                    tuple(base_values),
                )
            self._record_event(
                run_id=run_id,
                kind="unit_attempt_audit_written",
                task_id=task_id,
                experiment_id=experiment_id,
                arm_spec_id=arm_spec_id,
                repeat=repeat,
                attempt_no=attempt,
                detail={"fields": sorted(validated)},
            )
        return dict(validated)

    def list_unit_attempts(
        self,
        run_id: str,
        *,
        task_id: str | None = None,
        arm_spec_id: str | None = None,
        repeat: int | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM unit_attempts WHERE run_id=?"
        params: list[Any] = [run_id]
        if task_id is not None:
            sql += " AND task_id=?"
            params.append(task_id)
        if arm_spec_id is not None:
            sql += " AND arm_spec_id=?"
            params.append(arm_spec_id)
        if repeat is not None:
            sql += " AND repeat=?"
            params.append(repeat)
        sql += " ORDER BY task_id, arm_spec_id, repeat, attempt"
        rows = self.connection.execute(sql, params).fetchall()
        return [self._unit_attempt_dict(row) for row in rows]

    @staticmethod
    def _unit_attempt_dict(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        for field in ("lean", "diagnosis", "critic", "rollback", "error"):
            data[field] = _json_load(data.pop(f"{field}_json", None))
        return data

    @staticmethod
    def _coverage_source(spec: Any) -> tuple[str, str | None]:
        if spec.carrier == "column":
            return spec.column, None
        head, _, remainder = str(spec.json_path).partition(".")
        return head, (remainder or None)

    @staticmethod
    def _validate_leaf(spec: Any, value: Any) -> None:
        """Type-check one JSON leaf without re-validating its container."""

        name = spec.field_id
        if spec.kind == "text":
            if not isinstance(value, str) or not value:
                raise AuditFieldError(f"{name} must be a non-empty string")
        elif spec.kind == "int":
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise AuditFieldError(f"{name} must be a non-negative integer")
        elif spec.kind == "bool_int":
            if value not in (0, 1) or isinstance(value, float):
                raise AuditFieldError(f"{name} must be 0 or 1")
        elif spec.kind == "enum":
            if value not in spec.allowed:
                raise AuditFieldError(f"{name} must be one of {spec.allowed}")
        elif spec.kind == "json":
            if not isinstance(value, (list, Mapping)):
                raise AuditFieldError(f"{name} must be a JSON list or object")
        else:
            validate_value(spec, value)

    def audit_field_coverage(self, run_id: str) -> dict[str, Any]:
        """Report, field by field, whether the run persisted §8.3 correctly.

        This is the machine-checkable half of the field-coverage report: it
        reads real rows and re-applies the registry validator, so a column
        that exists but only ever holds ``NULL`` where the field is required
        is reported as ``missing`` rather than ``ok``.
        """

        if (
            self.connection.execute(
                "SELECT 1 FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()
            is None
        ):
            raise KeyError(f"unknown run: {run_id}")
        assert_schema_columns(self.connection)
        row_counts = {
            table: self.connection.execute(
                f"SELECT COUNT(*) AS n FROM {table} WHERE run_id=?", (run_id,)
            ).fetchone()["n"]
            for table in ("runs", "units", "unit_attempts")
        }
        entries: list[dict[str, Any]] = []
        for spec in FIELDS:
            column, remainder = self._coverage_source(spec)
            rows = self.connection.execute(
                f"SELECT {column} AS value FROM {spec.table} WHERE run_id=?",
                (run_id,),
            ).fetchall()
            present = 0
            violations: list[str] = []
            for row in rows:
                raw = row["value"]
                if raw is None:
                    continue
                if remainder is not None:
                    found, value = resolve_json_path(_json_load(raw), remainder)
                    if not found or value is None:
                        continue
                    try:
                        self._validate_leaf(spec, value)
                    except AuditFieldError as exc:
                        violations.append(str(exc))
                        continue
                else:
                    value = _json_load(raw) if spec.carrier == "json" else raw
                    try:
                        validate_value(spec, value)
                    except AuditFieldError as exc:
                        violations.append(str(exc))
                        continue
                present += 1
            if violations:
                status = "violation"
            elif not rows:
                status = "no_rows"
            elif present:
                status = "ok"
            elif spec.nullable:
                status = "nullable_empty"
            else:
                status = "missing"
            entries.append(
                {
                    "field_id": spec.field_id,
                    "carrier": spec.carrier,
                    "carrier_ref": spec.carrier_ref,
                    "nullable": spec.nullable,
                    "rows": len(rows),
                    "present": present,
                    "status": status,
                    "violations": sorted(set(violations)),
                }
            )
        summary: dict[str, int] = {}
        for entry in entries:
            summary[entry["status"]] = summary.get(entry["status"], 0) + 1
        return {
            "run_id": run_id,
            "schema_version": self._schema_version(),
            "row_counts": row_counts,
            "field_count": len(entries),
            "summary": dict(sorted(summary.items())),
            "ok": not ({"missing", "violation"} & set(summary)),
            "fields": entries,
        }

    def recover_units(self, run_id: str) -> dict[str, int]:
        """Recover unit state after restart without replaying sent calls."""

        counts = {
            "request_sent_to_reconciliation": 0,
            "prepared_back_to_queued": 0,
        }
        now = _now()
        with self._transaction():
            rows = self.connection.execute(
                "SELECT run_id, task_id, experiment_id, arm_spec_id, repeat "
                "FROM units WHERE run_id=? AND status='request_sent'",
                (run_id,),
            ).fetchall()
            for row in rows:
                key = tuple(row)
                self._apply_transition(
                    key,
                    expected="request_sent",
                    target="sent_but_response_unknown",
                    detail={"reason": "restart_without_response"},
                )
                self._apply_transition(
                    key,
                    expected="sent_but_response_unknown",
                    target="needs_reconciliation",
                    detail={"reason": "manual_reconciliation_required"},
                )
                counts["request_sent_to_reconciliation"] += 1
            rows = self.connection.execute(
                "SELECT run_id, task_id, experiment_id, arm_spec_id, repeat, status "
                "FROM units WHERE run_id=? AND status IN ('reserved','request_prepared')",
                (run_id,),
            ).fetchall()
            for row in rows:
                key = tuple(row[:5])
                self._apply_transition(
                    key,
                    expected=row["status"],
                    target="queued",
                    detail={"reason": "interrupted_before_send"},
                )
                counts["prepared_back_to_queued"] += 1
            self.connection.execute(
                "UPDATE units SET updated_at=? WHERE run_id=?", (now, run_id)
            )
        return counts

    def save_summary(
        self, run_id: str, arm_spec_id: str, summary: Mapping[str, Any]
    ) -> None:
        with self._transaction():
            self.connection.execute(
                """
                INSERT INTO summaries (run_id, arm_spec_id, summary_json)
                VALUES (?, ?, ?)
                ON CONFLICT(run_id, arm_spec_id) DO UPDATE SET summary_json=excluded.summary_json
                """,
                (run_id, arm_spec_id, _json_dump(dict(summary))),
            )

    def get_summary(self, run_id: str, arm_spec_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT summary_json FROM summaries WHERE run_id=? AND arm_spec_id=?",
            (run_id, arm_spec_id),
        ).fetchone()
        return _json_load(row["summary_json"]) if row is not None else None

    def integrity_check(self) -> str:
        row = self.connection.execute("PRAGMA integrity_check").fetchone()
        return str(row[0])

    def backup(self, destination: str | Path) -> None:
        destination_path = Path(destination)
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        target = sqlite3.connect(destination_path)
        try:
            self.connection.backup(target)
        finally:
            target.close()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "ResultStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
