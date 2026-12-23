"""P0-H command line: dress rehearsal and power grid, fully offline.

Both subcommands are deterministic and never touch a network or a paid
endpoint.  Standard output is reconfigured to UTF-8 so the Windows console
cannot mangle the Chinese status lines (P0-D SOFT 2).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

from .dress_rehearsal import DR_SEED, dumps, run_dress_rehearsal
from .power_simulation import (
    REPS_MIN,
    artifact_bytes,
    build_artifact,
    scenario_from_rehearsal,
    to_csv,
)

__all__ = ["main"]


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (ValueError, OSError):  # pragma: no cover - console specific
                pass


def _write(path: Path, payload: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, bytes):
        path.write_bytes(payload)
    else:
        path.write_text(payload, encoding="utf-8", newline="\n")


def _dress_rehearsal(args: argparse.Namespace) -> int:
    started = time.time()
    artifact = run_dress_rehearsal(args.out, seed=args.seed)
    target = Path(args.out) / "dress-rehearsal.json"
    _write(target, dumps(artifact))
    elapsed = time.time() - started
    print(f"[dress-rehearsal] units={artifact['units']} integrity={artifact['integrity_check']}")
    for arm, metrics in artifact["arm_metrics"].items():
        print(f"  {arm}: first_pass={metrics['first_pass_rate']:.3f}")
    print(f"  lattice={artifact['observed_score_lattice']}")
    print(f"  output={target}")
    print(f"  elapsed={elapsed:.2f}s")
    return 0


def _power(args: argparse.Namespace) -> int:
    started = time.time()
    rehearsal_path = (
        Path(args.rehearsal)
        if args.rehearsal
        else Path(args.out) / "dress-rehearsal.json"
    )
    if not rehearsal_path.exists():
        print(f"missing dress-rehearsal artifact: {rehearsal_path}", file=sys.stderr)
        return 2
    artifact_in = json.loads(rehearsal_path.read_text(encoding="utf-8"))
    scenario = scenario_from_rehearsal(artifact_in)
    reps = args.reps
    if reps < REPS_MIN:
        print(f"reps must be >= {REPS_MIN}", file=sys.stderr)
        return 2
    grid = build_artifact(scenario=scenario, reps=reps, seed=args.seed)

    payload = artifact_bytes(grid)
    _write(Path(args.out) / "power-grid.json", payload)
    _write(Path(args.out) / "power-grid.csv", to_csv(grid["cells"]))
    elapsed = time.time() - started
    decision = grid["decision"]
    print(
        f"[power] cells={len(grid['cells'])} reps={reps} "
        f"infeasible={sum(1 for cell in grid['cells'] if not cell['lattice_feasible'])}"
    )
    print(
        f"  design cell={decision['decision_cell']} "
        f"power30={decision['power_at_30']:.4f} power45={decision['power_at_45']:.4f}"
    )
    print(f"  verdict={decision['verdict']} chosen={decision['chosen']}")
    print(f"  output={Path(args.out) / 'power-grid.json'}")
    print(f"  elapsed={elapsed:.2f}s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="power_cli", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    rehearsal = sub.add_parser("dress-rehearsal", help="run the 16x5x3 fake rehearsal")
    rehearsal.add_argument("--out", default="results/p0h_evidence")
    rehearsal.add_argument("--seed", type=int, default=DR_SEED)

    power = sub.add_parser("power", help="run the conservative power grid")
    power.add_argument("--out", default="results/p0h_evidence")
    power.add_argument("--seed", type=int, default=DR_SEED)
    power.add_argument("--reps", type=int, default=REPS_MIN)
    power.add_argument(
        "--rehearsal",
        default=None,
        help="dress-rehearsal.json path (defaults to <out>/dress-rehearsal.json)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "dress-rehearsal":
        return _dress_rehearsal(args)
    if args.command == "power":
        return _power(args)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
