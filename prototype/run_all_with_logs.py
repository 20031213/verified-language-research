"""Run Dev and Smoke experiments with live UTF-8 console/file logging."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import TextIO


ROOT = Path(__file__).resolve().parent
DEV_DIR = ROOT / "results" / "exp_dev_5arm"
SMOKE_DIR = ROOT / "results" / "exp_smoke_5arm"


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _write_logged(text: str, log_stream: TextIO) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()
    log_stream.write(text)
    log_stream.flush()


def run_logged(command: list[str], log_stream: TextIO) -> int:
    """Stream one child process's combined output to console and UTF-8 log."""

    _write_logged(
        f"\n[{_timestamp()}] RUN: {subprocess.list2cmdline(command)}\n",
        log_stream,
    )
    child_env = os.environ.copy()
    child_env["PYTHONIOENCODING"] = "utf-8"
    child_env["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    try:
        for line in process.stdout:
            _write_logged(line, log_stream)
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        _write_logged(f"\n[{_timestamp()}] 用户中断实验\n", log_stream)
        return 130
    finally:
        process.stdout.close()
    return process.wait()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    DEV_DIR.mkdir(parents=True, exist_ok=True)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    log_path = DEV_DIR / f"run_log_{datetime.now():%Y%m%d_%H%M%S}.log"

    dev_command = [
        sys.executable,
        "-u",
        str(ROOT / "tools" / "run_dev_experiments.py"),
        "--dataset",
        "datasets/minif2f_dev.jsonl",
        "--out-dir",
        str(DEV_DIR),
        "--seeds",
        "42",
        "--arm-budget-ms",
        "7200000",
        "--max-tokens",
        "16384",
    ]
    smoke_command = [
        sys.executable,
        "-u",
        str(ROOT / "tools" / "run_dev_experiments.py"),
        "--dataset",
        "datasets/minif2f_smoke.jsonl",
        "--out-dir",
        str(SMOKE_DIR),
        "--seeds",
        "42",
        "43",
        "44",
        "--arm-budget-ms",
        "7200000",
        "--max-tokens",
        "16384",
    ]

    with log_path.open("a", encoding="utf-8", buffering=1) as log_stream:
        _write_logged(f"[{_timestamp()}] 日志文件: {log_path}\n", log_stream)
        _write_logged(
            f"\n[{_timestamp()}] 开始 Dev 五臂实验（seed 42）\n",
            log_stream,
        )
        exit_code = run_logged(dev_command, log_stream)
        if exit_code != 0:
            return exit_code

        _write_logged(
            f"\n[{_timestamp()}] 开始 Smoke 三 seed 五臂实验（42/43/44）\n",
            log_stream,
        )
        exit_code = run_logged(smoke_command, log_stream)
        if exit_code != 0:
            return exit_code

        _write_logged(
            f"\n[{_timestamp()}] 全部实验完成\n",
            log_stream,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
