"""Small, strict Lean 4 verifier used by benchmark runners.

The verifier intentionally depends only on the Python standard library.  It
writes one candidate at a time into a caller-supplied directory and invokes
``lake env lean`` so that the active Lake project's mathlib dependency is used.

【研究定位 / 中文注释】
"可审计正确性"的最终裁判——真调 Lean 4 类型检查，不是 mock（单元测试才用 fake）。
两个严格性设计：
  1. 调 Lean 之前先用正则拒绝 sorry/admit/sorryAx 占位符——否则"通过"是假的；
  2. 每次把候选写到临时 .lean 文件，在 project_dir 里跑 `lake env lean <file>`，
     用真实 Lake 项目的 mathlib 依赖；跑完即删临时文件。
本机可用的 project_dir 必须是 `mathlib-project`（自带完整 .lake/build），
临时包装项目依赖残缺会报 Batteries.olean 缺失——详见验收清单第 7 节。
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence


# 占位符正则：出现在候选源码里直接拒绝，不等 Lean 跑完才发现"证明"是空的。
_PLACEHOLDER_RE = re.compile(r"\b(?:sorry|admit|sorryAx)\b")

# 诊断解析：把 Lean 的 `file:line:col: error/warning: message` 抽成结构化 dict。
_DIAGNOSTIC_RE = re.compile(
    r"^(?P<file>.*?):(?P<line>\d+):(?P<col>\d+):\s*"
    r"(?P<severity>error|warning)(?:\([^)\r\n]+\))?:\s*(?P<message>.*)$",
    re.MULTILINE,
)


_IDENTIFIER_RE = re.compile(
    r"[^\W\d][\w']*(?:\.[^\W\d][\w']*|\.«[^»\r\n]+»)+"
    r"|«[^»\r\n]+»(?:\.[^\W\d][\w']*|\.«[^»\r\n]+»)+"
)
_UNKNOWN_CONSTANT_RE = re.compile(r"Unknown constant\s+`([^`]+)`")
_ERROR_RE = re.compile(r"\berror(?:\([^)\r\n]+\))?:")


class LeanEnvironmentError(RuntimeError):
    """Raised when symbol confirmation cannot be trusted because Lean failed."""

    def __init__(
        self,
        message: str,
        *,
        result: LeanVerificationResult | None = None,
        source: str = "",
        checked: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.result = result
        self.source = source
        self.checked = list(checked)

    def to_dict(self) -> dict[str, object] | None:
        if self.result is None:
            return None
        return {
            "method": "lean_check",
            "checked": list(self.checked),
            "source": self.source,
            "confirmation_completed": False,
            "environment_ok": False,
            **self.result.to_dict(),
        }


@dataclass
class LeanVerificationResult:
    ok: bool
    returncode: int | None
    timed_out: bool
    duration_sec: float
    stdout: str = ""
    stderr: str = ""
    diagnostics: list[dict[str, str]] = field(default_factory=list)
    rejected_reason: str | None = None
    command: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "returncode": self.returncode,
            "timed_out": self.timed_out,
            "duration_sec": round(self.duration_sec, 6),
            "stdout": self.stdout,
            "stderr": self.stderr,
            "diagnostics": self.diagnostics,
            "rejected_reason": self.rejected_reason,
            "command": self.command,
        }


@dataclass(frozen=True)
class LeanSymbolConfirmation:
    """Auditable result of checking requested names in the real Lean environment."""

    checked: list[str]
    missing: set[str]
    source: str
    lean: LeanVerificationResult

    def to_dict(self) -> dict[str, object]:
        return {
            "method": "lean_check",
            "checked": list(self.checked),
            "missing": sorted(self.missing),
            "source": self.source,
            "confirmation_completed": True,
            "environment_ok": True,
            "lean_exit_ok": self.lean.ok,
            **self.lean.to_dict(),
        }


class LeanVerifier:
    """Verify Lean source files through a Lake project."""

    def __init__(
        self,
        project_dir: str | Path,
        work_dir: str | Path,
        timeout_sec: float = 120.0,
        lake_command: Sequence[str] | None = None,
    ) -> None:
        self.project_dir = Path(project_dir).resolve()
        self.work_dir = Path(work_dir).resolve()
        self.timeout_sec = timeout_sec
        self.lake_command = list(lake_command or ["lake"])
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def check_environment(self) -> dict[str, object]:
        """Return Lean/Lake versions without modifying the project."""

        versions: dict[str, object] = {"ok": False, "lean": None, "lake": None}
        succeeded: dict[str, bool] = {"lean": False, "lake": False}
        for name, command in (("lean", ["lean", "--version"]), ("lake", ["lake", "--version"])):
            try:
                completed = subprocess.run(
                    command,
                    cwd=self.project_dir,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    capture_output=True,
                    check=False,
                    timeout=30,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                versions[name] = f"unavailable: {exc}"
                continue
            succeeded[name] = completed.returncode == 0
            if succeeded[name]:
                versions[name] = (completed.stdout or completed.stderr).strip()
            else:
                detail = (completed.stderr or completed.stdout).strip()
                versions[name] = f"error (exit {completed.returncode}): {detail}"
        versions["ok"] = all(succeeded.values())
        return versions

    def confirm_symbols(
        self, names: Sequence[str], stem: str = "SymbolCheck"
    ) -> LeanSymbolConfirmation:
        """Ask Lean which of ``names`` are absent from the active environment.

        The source index is only a retrieval aid: core/dependency declarations and
        generated aliases may be absent from Mathlib source. A ``#check`` failure
        for an individual requested name is expected, but timeouts, launch failures,
        broken imports, and other Lean errors must remain infrastructure errors.
        """

        requested = list(dict.fromkeys(names))
        if not requested:
            return LeanSymbolConfirmation(
                checked=[],
                missing=set(),
                source="",
                lean=LeanVerificationResult(
                    ok=True,
                    returncode=0,
                    timed_out=False,
                    duration_sec=0.0,
                ),
            )
        for name in requested:
            if _IDENTIFIER_RE.fullmatch(name) is None:
                raise ValueError(f"invalid qualified Lean identifier: {name!r}")

        source = "import Mathlib\n" + "".join(f"#check {name}\n" for name in requested)
        result = self.verify(source, stem=stem)
        output = "\n".join(part for part in (result.stdout, result.stderr) if part)
        missing = set(_UNKNOWN_CONSTANT_RE.findall(output)).intersection(requested)
        requested_set = set(requested)
        other_errors = "\n".join(
            line
            for line in output.splitlines()
            if (
                not _UNKNOWN_CONSTANT_RE.search(line)
                or not set(_UNKNOWN_CONSTANT_RE.findall(line)).issubset(requested_set)
            )
            and _ERROR_RE.search(line)
        )
        if (
            result.timed_out
            or result.rejected_reason is not None
            or other_errors
            or (not result.ok and not missing)
            or (result.ok and missing)
        ):
            detail = result.rejected_reason or other_errors or output or "Lean returned no diagnostics"
            raise LeanEnvironmentError(
                f"Lean symbol confirmation failed (exit {result.returncode}): {detail}",
                result=result,
                source=source,
                checked=requested,
            )
        return LeanSymbolConfirmation(
            checked=requested, missing=missing, source=source, lean=result
        )

    def find_missing_symbols(self, names: Sequence[str], stem: str = "SymbolCheck") -> set[str]:
        """Compatibility seam returning only the names Lean confirmed missing."""

        return self.confirm_symbols(names, stem=stem).missing

    def verify(self, source: str, stem: str = "Candidate") -> LeanVerificationResult:
        """Type-check one Lean source string.

        Placeholders are rejected before Lean is invoked.  A successful result
        therefore means that Lean accepted the file and no explicit proof
        placeholder was present.
        """

        started = time.perf_counter()
        placeholder = _PLACEHOLDER_RE.search(source)
        if placeholder is not None:
            return LeanVerificationResult(
                ok=False,
                returncode=None,
                timed_out=False,
                duration_sec=time.perf_counter() - started,
                rejected_reason=f"proof placeholder not allowed: {placeholder.group(0)}",
            )

        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._") or "Candidate"
        file_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".lean",
                prefix=f"{safe_stem}_",
                dir=self.work_dir,
                delete=False,
            ) as handle:
                handle.write(source)
                file_path = Path(handle.name)

            command = [*self.lake_command, "env", "lean", str(file_path)]
            completed = subprocess.run(
                command,
                cwd=self.project_dir,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                check=False,
                timeout=self.timeout_sec,
            )
            diagnostics = [
                match.groupdict()
                for match in _DIAGNOSTIC_RE.finditer(
                    "\n".join(part for part in (completed.stdout, completed.stderr) if part)
                )
            ]
            return LeanVerificationResult(
                ok=completed.returncode == 0,
                returncode=completed.returncode,
                timed_out=False,
                duration_sec=time.perf_counter() - started,
                stdout=completed.stdout,
                stderr=completed.stderr,
                diagnostics=diagnostics,
                command=command,
            )
        except subprocess.TimeoutExpired as exc:
            return LeanVerificationResult(
                ok=False,
                returncode=None,
                timed_out=True,
                duration_sec=time.perf_counter() - started,
                stdout=_as_text(exc.stdout),
                stderr=_as_text(exc.stderr),
                rejected_reason=f"Lean verification timed out after {self.timeout_sec:g}s",
                command=[*self.lake_command, "env", "lean", str(file_path or "")],
            )
        except OSError as exc:
            return LeanVerificationResult(
                ok=False,
                returncode=None,
                timed_out=False,
                duration_sec=time.perf_counter() - started,
                stderr=str(exc),
                rejected_reason=f"failed to execute Lean: {exc}",
                command=[*self.lake_command, "env", "lean", str(file_path or "")],
            )
        finally:
            if file_path is not None:
                file_path.unlink(missing_ok=True)


def _as_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value
