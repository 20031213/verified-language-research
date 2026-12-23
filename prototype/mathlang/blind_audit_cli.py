"""Offline CLI for the sealed blind-audit executor (OI-M2-008).

    python -m mathlang.blind_audit_cli fake-e2e --out results/p0f_evidence

The command writes one canonical audit artifact and one timestamped JSON log.
Only :mod:`mathlang.blind_audit_fakes` doubles are used; no endpoint is
referenced.  stdout is explicitly reconfigured to UTF-8 on real consoles.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .blind_audit_executor import execute_blind_audit
from .blind_audit_fakes import (
    fake_adjudicator,
    fake_annotator_a,
    fake_annotator_b,
    fake_batch,
)


__all__ = ["DEFAULT_OUT_DIR", "run_fake_e2e", "main"]


DEFAULT_OUT_DIR = Path("results/p0f_evidence")


def _write_log(out_dir: Path, payload: Mapping[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"fake-e2e-{stamp}.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
        newline="\n",
    )
    return path


def run_fake_e2e(
    *, out_dir: Path = DEFAULT_OUT_DIR, size: int = 10
) -> dict[str, Any]:
    """Run the frozen-rule audit chain with deterministic fake annotators."""

    tasks, gold, truth = fake_batch(size=size)
    artifact_path = out_dir / "blind-audit-artifact.json"
    report = execute_blind_audit(
        run_id=f"blind-audit-fake-{size}",
        tasks=tasks,
        gold=gold,
        truth=truth,
        annotator_a=fake_annotator_a,
        annotator_b=fake_annotator_b,
        adjudicator=fake_adjudicator,
        out_path=artifact_path,
    )
    payload = {
        "command": "fake-e2e",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "size": size,
        "status": report["status"],
        "kappa": report["kappa"],
        "blinding": report["blinding"],
        "gates": report["gates"],
        "artifact_path": str(artifact_path),
        "artifact_sha256": report["artifact_sha256"],
        "zero_api": True,
    }
    payload["log_path"] = str(_write_log(out_dir, payload))
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    # P0-D lesson: real Windows consoles otherwise mangle Chinese gate labels.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass
    parser = argparse.ArgumentParser(prog="mathlang-blind-audit")
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("fake-e2e", help="sealed offline blind-audit fake E2E")
    cmd.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    cmd.add_argument("--size", type=int, default=10)
    args = parser.parse_args(argv)

    if args.command == "fake-e2e":
        payload = run_fake_e2e(out_dir=args.out, size=args.size)
    else:  # pragma: no cover - argparse enforces the choice
        return 2
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if payload["status"] == "completed" and not payload["blinding"]["blinding_failure"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
