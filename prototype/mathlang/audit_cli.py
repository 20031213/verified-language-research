"""P0-G evidence CLI: §8.3 static coverage and a five-arm fake E2E.

Both subcommands are offline and deterministic.  They write canonical JSON
artifacts so the evidence document can quote hashes instead of prose.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from .arm_contract import FIVE_ARM_NAMES
from .audit_fields import coverage_report, to_markdown
from .llm_provider import LLMTruncationError
from .r5_fakes import FakeLeanVerifier, ScriptedLLM
from .r5_runner import execute_unit
from .result_store import SCHEMA_VERSION, ResultStore

__all__ = ["main"]

GOOD_SOURCE = "import Mathlib\ntheorem foo (x : ℕ) : x = x := by rfl\n"
FROZEN = "theorem foo (x : ℕ) : x = x := by sorry"
PROBLEM = {
    "name": "foo",
    "informal_statement": "for every natural number x, x equals x",
    "formal_statement": FROZEN,
}
DECODING = {
    "temperature": 0.7,
    "top_p": 1.0,
    "max_tokens": 16384,
    "prompt_reserve": 4096,
    "unit_token_cap": 61440,
}
CODE = {arm: f"X{index + 1}" for index, arm in enumerate(FIVE_ARM_NAMES)}


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _reconfigure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # pragma: no cover - console without reconfigure
                pass


def _dump(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode(
        "utf-8"
    )


def _write(out_dir: Path, name: str, payload: bytes) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    path.write_bytes(payload)
    return path


def _prepare_run(store: ResultStore, run_id: str) -> None:
    store.create_run(run_id, config={}, dataset_sha256=_sha("dataset"))
    store.set_run_audit_fields(
        run_id,
        analysis_plan_sha256=_sha("analysis-plan"),
        endpoint="https://endpoint.invalid/v1",
        template_version="R5-TEMPLATE-v1",
        input_visibility_manifest_sha256=_sha("visibility-manifest"),
        decoding=DECODING,
        model="deepseek-flash-fake",
        prompt_sha256=_sha("prompt"),
        seed=101,
    )


def _register(
    store: ResultStore,
    run_id: str,
    task_id: str,
    arm: str,
    *,
    pair_id: str | None = "pair-1",
) -> None:
    store.register_unit(
        run_id,
        task_id=task_id,
        arm_spec_id=arm,
        blinded_arm_code=CODE[arm],
        repeat=0,
        payload={
            "source": "lean_workbook",
            "informal_statement": PROBLEM["informal_statement"],
        },
        group_id="group-1",
        stratum="repair_opportunity",
    )
    store.set_unit_audit_fields(
        run_id, task_id, arm, 0,
        selection_probability=0.25,
        pair_id=pair_id,
        pair_missing=0,
        input_visibility_manifest_sha256=_sha("visibility-manifest"),
        calibration_manifest_sha256=_sha("calibration-manifest"),
    )


def _run(
    store: ResultStore,
    run_id: str,
    task_id: str,
    arm: str,
    provider: Any,
    verifier: Any,
) -> str:
    return execute_unit(
        store,
        run_id=run_id,
        task_id=task_id,
        arm_spec_id=arm,
        repeat=0,
        problem=PROBLEM,
        provider=provider,
        verifier=verifier,
        worker_id="worker-1",
    ).status


def command_coverage(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    report = coverage_report()
    payload = _dump(report)
    json_path = _write(out_dir, "field-coverage.json", payload)
    md_path = _write(
        out_dir, "field-coverage.md", to_markdown(report).encode("utf-8")
    )
    print(f"fields={report['field_count']} "
          f"column={report['by_carrier']['column']} "
          f"json={report['by_carrier']['json']}")
    print(f"by_scope={report['by_scope']}")
    print(f"json={json_path} sha256={hashlib.sha256(payload).hexdigest()}")
    print(f"md={md_path} sha256={hashlib.sha256(md_path.read_bytes()).hexdigest()}")
    return 0


def command_fake_e2e(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "audit-e2e.db"
    if db_path.exists():
        db_path.unlink()
    run_id = "run-p0g-e2e"
    with ResultStore(db_path) as store:
        _prepare_run(store, run_id)
        for arm in FIVE_ARM_NAMES:
            _register(store, run_id, f"t-{arm}", arm)
        _register(store, run_id, "t-trunc", "C1_RAW_ERROR", pair_id=None)
        _register(store, run_id, "t-empty", "C1_RAW_ERROR", pair_id=None)

        statuses = {}
        statuses["C1_RAW_ERROR"] = _run(
            store, run_id, "t-C1_RAW_ERROR", "C1_RAW_ERROR",
            ScriptedLLM([GOOD_SOURCE]), FakeLeanVerifier([True]),
        )
        for arm in FIVE_ARM_NAMES[1:]:
            statuses[arm] = _run(
                store, run_id, f"t-{arm}", arm,
                ScriptedLLM([GOOD_SOURCE, GOOD_SOURCE]),
                FakeLeanVerifier([False, True]),
            )
        statuses["truncation"] = _run(
            store, run_id, "t-trunc", "C1_RAW_ERROR",
            ScriptedLLM([LLMTruncationError("finish_reason=length")]),
            FakeLeanVerifier([]),
        )
        statuses["empty_response"] = _run(
            store, run_id, "t-empty", "C1_RAW_ERROR",
            ScriptedLLM([None]), FakeLeanVerifier([]),
        )

        store.record_unit_audit(
            run_id, "t-C2_DIAG_ROUTED", "C2_DIAG_ROUTED", 0,
            audit={
                "dual_annotation": [
                    {"annotator": "A", "verdict": "equivalent",
                     "guessed_arm_code": "X2"},
                    {"annotator": "B", "verdict": "equivalent",
                     "guessed_arm_code": "X2"},
                ],
                "cohen_kappa": 0.8,
                "guessed_arm_code": {"t-C2_DIAG_ROUTED": "X2"},
                "adjudication": {"adjudicator": "C", "verdict": "equivalent"},
                "per_arm_rates": {"C2_DIAG_ROUTED": {"false_reject": 0.0}},
            },
        )

        coverage = store.audit_field_coverage(run_id)
        attempts = store.list_unit_attempts(run_id)
        raw_migration = store.migration_log()
        # ``applied_at`` is wall-clock, so it is kept in the log file but not in
        # the artifact: the artifact stays byte-stable across re-runs.
        migration = [
            {
                "version": entry["version"],
                "from_version": entry["detail"].get("from_version"),
                "to_version": entry["detail"].get("to_version"),
                "added_columns": entry["detail"].get("added_columns", []),
            }
            for entry in raw_migration
        ]
        integrity = store.integrity_check()

    attempt_view = [
        {
            key: row[key]
            for key in (
                "task_id", "arm_spec_id", "attempt", "generation_state",
                "extraction_state", "verification_class", "truncation_attribution",
                "prompt_tokens", "completion_tokens", "diag_block_tokens",
                "total_prompt_tokens", "batch_reserved_tokens",
                "batch_settled_tokens", "statement_equivalent",
                "proof_kernel_accepted", "finish_reason",
            )
        }
        for row in attempts
    ]
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "statuses": statuses,
        "integrity_check": integrity,
        "migration_log": migration,
        "coverage": coverage,
        "attempts": attempt_view,
    }
    payload = _dump(artifact)
    json_path = _write(out_dir, "audit-e2e.json", payload)
    _write(out_dir, "migration-log.json", _dump(raw_migration))

    print(f"statuses={statuses}")
    print(f"attempts={len(attempts)} coverage_summary={coverage['summary']} "
          f"ok={coverage['ok']}")
    print(f"schema_version={SCHEMA_VERSION} integrity={integrity}")
    print(f"artifact={json_path} sha256={hashlib.sha256(payload).hexdigest()}")
    return 0 if coverage["ok"] and integrity == "ok" else 1


def main(argv: Sequence[str] | None = None) -> int:
    _reconfigure_stdout()
    parser = argparse.ArgumentParser(prog="audit_cli", description=__doc__)
    parser.add_argument(
        "command", choices=("coverage", "fake-e2e"), help="subcommand"
    )
    parser.add_argument("--out", default="results/p0g_evidence", help="output dir")
    args = parser.parse_args(argv)
    if args.command == "coverage":
        return command_coverage(args)
    return command_fake_e2e(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
