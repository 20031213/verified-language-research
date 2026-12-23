"""Persistent worker CLI for the R5 production runner (OI-M2-006).

The CLI is the frozen entry point that runs the five-arm fake E2E and the
no-network smoke through *independent* LLM and Lean process pools.  It is
invoked as::

    python -m mathlang.r5_worker_cli e2e --out <dir>
    python -m mathlang.r5_worker_cli smoke --out <dir>
    python -m mathlang.r5_worker_cli identity --out <dir>

Every invocation writes a JSON evidence log containing the pool process
identities, the unit outcomes and the network-guard probe result.  No real or
paid endpoint is referenced: only :mod:`mathlang.r5_fakes` doubles are used.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .arm_contract import FIVE_ARM_NAMES
from .r5_fakes import FakeLeanVerifier, ScriptedLLM
from .r5_pools import (
    LLMProcessPool,
    LeanProcessPool,
    NetworkAccessDenied,
    install_network_guard,
)
from .r5_runner import execute_unit
from .result_store import ResultStore

__all__ = [
    "DEFAULT_OUT_DIR",
    "run_e2e",
    "run_identity",
    "run_no_network_smoke",
    "main",
]

# The evidence directory lives inside the code repository but outside the
# frozen M2 package.  Temporary scratch goes to F:/wb_tmp only.
DEFAULT_OUT_DIR = Path("results/p0d_evidence")
SCRATCH_ROOT = Path("F:/wb_tmp")

GOOD_SOURCE = "import Mathlib\ntheorem foo (x : ℕ) : x = x := by rfl\n"
PROBLEM = {
    "name": "foo",
    "informal_statement": "for every natural number x, x equals x",
    "formal_statement": "theorem foo (x : ℕ) : x = x := by sorry",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_log(out_dir: Path, name: str, payload: Mapping[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{name}-{stamp}.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def _pool_identity(llm: LLMProcessPool, lean: LeanProcessPool) -> dict[str, Any]:
    parent = os.getpid()
    llm_pids = list(llm.stats().worker_pids)
    lean_pids = list(lean.stats().worker_pids)
    return {
        "parent_pid": parent,
        "llm_worker_pids": llm_pids,
        "lean_worker_pids": lean_pids,
        "disjoint_from_parent": parent not in llm_pids + lean_pids,
        "pools_disjoint": not (set(llm_pids) & set(lean_pids)),
    }


def _run_units(
    *,
    out_dir: Path,
    db_path: Path,
    network_guard: bool,
    arms: Sequence[str],
) -> dict[str, Any]:
    """Run one pooled unit per arm; each arm owns a fresh pair of pools.

    Fresh pools per unit keep usage accounting identical to the M2-5 fake
    E2E (one ScriptedLLM per unit) and still prove that the LLM and Lean
    workers are separate processes for every unit.
    """

    identities: list[dict[str, Any]] = []
    units: list[dict[str, Any]] = []
    with ResultStore(db_path) as store:
        store.create_run("r5-p0d", config={"source": "r5_worker_cli"},
                         dataset_sha256="p0d-fake")
        for index, arm in enumerate(arms):
            store.register_unit(
                "r5-p0d",
                task_id=f"t-{index}",
                arm_spec_id=arm,
                blinded_arm_code=f"X{index + 1}",
                repeat=0,
                payload={"informal_statement": PROBLEM["informal_statement"]},
            )
            with (
                LLMProcessPool(
                    [GOOD_SOURCE] * 3, network_guard=network_guard
                ) as llm,
                LeanProcessPool([True] * 3, network_guard=network_guard) as lean,
            ):
                identities.append(_pool_identity(llm, lean))
                outcome = execute_unit(
                    store,
                    run_id="r5-p0d",
                    task_id=f"t-{index}",
                    arm_spec_id=arm,
                    repeat=0,
                    problem=PROBLEM,
                    provider=llm,
                    verifier=lean,
                    worker_id=f"pool-worker-{index}",
                )
                units.append({"arm": arm, **outcome.to_dict()})
        integrity = store.integrity_check()

    return {
        "created_at": _utc_now(),
        "experiment_id": "MECH-V1.5-R5",
        "backend": "fake_llm+fake_lean via independent process pools",
        "network_guard": network_guard,
        "identities": identities,
        "units": units,
        "integrity_check": integrity,
        "all_verified": all(unit["status"] == "verified" for unit in units),
        "db_path": str(db_path),
    }


def _probe_network_guard() -> dict[str, Any]:
    """Prove that outbound sockets are refused after installing the guard."""

    install_network_guard()
    refused = False
    detail = ""
    try:
        socket.create_connection(("127.0.0.1", 1), timeout=0.2)
    except NetworkAccessDenied as exc:
        refused = True
        detail = str(exc)
    except OSError as exc:  # connection refused would mean guard is absent
        refused = False
        detail = f"unexpected OSError (guard may be absent): {exc}"
    return {"installed": True, "connection_refused": refused, "detail": detail}


def _scratch_db(name: str) -> Path:
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        prefix=f"r5-p0d-{name}-", suffix=".db", dir=SCRATCH_ROOT, delete=False
    )
    handle.close()
    return Path(handle.name)


def run_e2e(*, out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    """Five-arm fake E2E over independent pools; writes a JSON evidence log."""

    db_path = _scratch_db("e2e")
    payload = _run_units(
        out_dir=out_dir, db_path=db_path, network_guard=False, arms=FIVE_ARM_NAMES
    )
    payload["command"] = "e2e"
    payload["log_path"] = str(
        _write_log(out_dir, "fake-e2e", payload)
    )
    return payload


def _probe_worker_guards() -> list[dict[str, Any]]:
    """Run the guard probe inside both worker pools, not just the parent."""

    results: list[dict[str, Any]] = []
    with (
        LLMProcessPool([GOOD_SOURCE], network_guard=True) as llm,
        LeanProcessPool([True], network_guard=True) as lean,
    ):
        for label, pool in (("llm", llm), ("lean", lean)):
            result = dict(pool.probe_network_guard())
            result["role"] = label
            results.append(result)
    return results


def run_no_network_smoke(*, out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    """No-network smoke: guard sockets in parent and workers, then run E2E."""

    probe = _probe_network_guard()
    worker_probes = _probe_worker_guards()
    db_path = _scratch_db("no-network")
    payload = _run_units(
        out_dir=out_dir,
        db_path=db_path,
        network_guard=True,
        arms=("C1_RAW_ERROR", "C2_DIAG_ROUTED"),
    )
    payload["command"] = "smoke"
    payload["network_probe"] = probe
    payload["worker_network_probes"] = worker_probes
    workers_refused = bool(worker_probes) and all(
        item["guard_installed"] and item["connection_refused"]
        for item in worker_probes
    )
    payload["passed"] = (
        probe["connection_refused"]
        and workers_refused
        and payload["all_verified"]
        and payload["integrity_check"] == "ok"
        and all(
            item["disjoint_from_parent"] and item["pools_disjoint"]
            for item in payload["identities"]
        )
    )
    payload["log_path"] = str(_write_log(out_dir, "no-network-smoke", payload))
    return payload


def run_identity(*, out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    """Report one pair of pools' process identities without running a unit."""

    with (
        LLMProcessPool([GOOD_SOURCE], network_guard=False) as llm,
        LeanProcessPool([True], network_guard=False) as lean,
    ):
        payload = {
            "created_at": _utc_now(),
            "command": "identity",
            "identity": _pool_identity(llm, lean),
        }
    payload["log_path"] = str(_write_log(out_dir, "pool-identity", payload))
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mathlang-r5-worker")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("e2e", "five-arm fake E2E through independent process pools"),
        ("smoke", "no-network smoke through independent process pools"),
        ("identity", "report LLM/Lean worker process identities"),
    ):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    runners = {
        "e2e": run_e2e,
        "smoke": run_no_network_smoke,
        "identity": run_identity,
    }
    payload = runners[args.command](out_dir=args.out)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    if args.command == "smoke":
        return 0 if payload["passed"] else 1
    if args.command in {"e2e", "identity"}:
        ok_key = "all_verified" if args.command == "e2e" else None
        if ok_key and not payload[ok_key]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
