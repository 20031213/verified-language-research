"""Frozen external canonical Lean statement-AST extractor (OI-M2-005).

Wraps ``mathlang/lean_ast_extractor.lean``: a Lean-side program that parses a
theorem/lemma declaration with ``Parser.parseCommand`` (no elaboration of the
proof body) and emits a deterministic s-expression for the declaration
signature (parameters + result type).

The callable returned by :func:`make_lean_ast_extractor` matches the
``statement_ast_extractor`` hook in ``run_autoformalization``.  Failures raise
:class:`LeanAstError`; the production caller catches them and falls back to
the conservative lexical equivalence path (ast=None).

Batch mode (:func:`extract_many`) canonicalizes many declarations in one Lean
invocation, keeping repeated extraction cheap.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

__all__ = [
    "LeanAstError",
    "canonical_statement",
    "canonical_statement_digest",
    "extract_many",
    "make_lean_ast_extractor",
    "statement_ast_extractor",
]

_DEFAULT_LEAN = r"D:\Lean4\lean-4.36.0-windows\bin\lean.exe"
_EXTRACTOR = Path(__file__).with_name("lean_ast_extractor.lean")
_CASE_SEP = "<<<CASE>>>"
_LEMMA_RE = re.compile(r"\blemma\b")
_DECL_START_RE = re.compile(
    r"(?m)^[ \t]*(?:(?:private|protected|noncomputable|partial|unsafe)\s+)*"
    r"(?:theorem|lemma)\b"
)


class LeanAstError(RuntimeError):
    """The Lean extractor could not produce a canonical AST."""


def _strip_comments(text: str) -> str:
    """Remove ``--`` line comments and nested ``/- ... -/`` blocks."""

    out: list[str] = []
    i = 0
    length = len(text)
    while i < length:
        if text.startswith("/-", i):
            depth = 1
            i += 2
            while i < length and depth:
                if text.startswith("/-", i):
                    depth += 1
                    i += 2
                elif text.startswith("-/", i):
                    depth -= 1
                    i += 2
                else:
                    i += 1
            continue
        if text.startswith("--", i):
            newline = text.find("\n", i)
            i = length if newline < 0 else newline
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _prepare(text: str) -> str:
    """Normalize spellings that the Lean command parser does not accept."""

    if not isinstance(text, str):
        raise TypeError("statement text must be a string")
    # Strip comments first so ``import`` / ``open`` / comment preambles before
    # the declaration do not make ``Parser.parseCommand`` stop at the header
    # with NO_DECLSIG.
    stripped = _strip_comments(text)
    decl_match = _DECL_START_RE.search(stripped)
    if decl_match is not None:
        stripped = stripped[decl_match.start() :]
    # `lemma` is an alias in this toolchain, not a core command keyword.
    prepared = _LEMMA_RE.sub("theorem", stripped)
    # A bare statement (no proof) still needs to be a well-formed command for
    # the parser; the proof body never enters the digest.
    if ":=" not in prepared:
        prepared = prepared.rstrip() + " := by trivial"
    return prepared


def extract_many(
    texts: Sequence[str],
    *,
    lean_bin: str | None = None,
    extractor: str | os.PathLike[str] | None = None,
    timeout: float = 300.0,
) -> list[tuple[bool, str | None, str | None]]:
    """Return ``(ok, canonical, error)`` for each declaration in one Lean run."""

    texts = list(texts)
    if not texts:
        return []
    binary = lean_bin or os.environ.get("LEAN_BIN") or _DEFAULT_LEAN
    if not Path(binary).is_file():
        return [(False, None, f"Lean binary not found: {binary}") for _ in texts]
    extractor_path = Path(extractor) if extractor is not None else _EXTRACTOR
    if not extractor_path.is_file():
        return [(False, None, f"Lean extractor program not found: {extractor_path}") for _ in texts]

    prepared = [_prepare(t) for t in texts]
    tmp_root = os.environ.get("LEAN_AST_TMP", "F:/wb_tmp")
    if Path(tmp_root).is_dir():
        with tempfile.TemporaryDirectory(prefix="lean_ast_", dir=tmp_root) as tmp:
            return _run_lean_dir(
                binary, prepared, texts, tmp,
                extractor=extractor_path, timeout=timeout,
            )
    with tempfile.TemporaryDirectory(prefix="lean_ast_") as tmp:
        return _run_lean_dir(
            binary, prepared, texts, tmp,
            extractor=extractor_path, timeout=timeout,
        )


def _run_lean_dir(
    binary: str,
    prepared: list[str],
    texts: list[str],
    tmp: str,
    *,
    extractor: Path = _EXTRACTOR,
    timeout: float = 300.0,
) -> list[tuple[bool, str | None, str | None]]:
    src = Path(tmp) / "input.lean"
    src.write_text(_CASE_SEP.join(prepared), encoding="utf-8")
    env = dict(os.environ)
    env["LEAN_AST_FILE"] = str(src)
    try:
        proc = subprocess.run(
            [binary, str(extractor)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [(False, None, f"Lean extractor invocation failed: {exc}") for _ in texts]
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if proc.returncode != 0 or len(lines) != len(texts):
        detail = proc.stderr.strip() or proc.stdout.strip() or "no Lean output"
        return [(False, None, f"Lean extractor failed: {detail}") for _ in texts]
    results: list[tuple[bool, str | None, str | None]] = []
    for line in lines:
        line = line.strip()
        if line in ("PARSE_ERROR", "NO_DECLSIG") or line.startswith(
            ("PARSE_ERROR:", "NO_DECLSIG:")
        ):
            results.append((False, None, line))
        else:
            results.append((True, line, None))
    return results


def canonical_statement(text: str) -> str | None:
    """Return the canonical s-expression, or ``None`` on extraction failure."""

    ok, canonical, _error = extract_many([text])[0]
    return canonical if ok else None


def canonical_statement_digest(text: str) -> str | None:
    """Return the SHA256 of the canonical statement AST, or ``None``."""

    canonical = canonical_statement(text)
    return None if canonical is None else hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_lean_ast_extractor(
    lean_bin: str | None = None,
    extractor: str | os.PathLike[str] | None = None,
    timeout: float = 300.0,
) -> Callable[[str], str]:
    """Return a callable mapping declaration text to a canonical s-expression."""

    if extractor is not None and not Path(extractor).is_file():
        raise LeanAstError(f"Lean extractor program not found: {extractor}")

    @lru_cache(maxsize=512)
    def extract(text: str) -> str:
        ok, canonical, error = extract_many(
            [text], lean_bin=lean_bin, extractor=extractor, timeout=timeout
        )[0]
        if not ok or canonical is None:
            raise LeanAstError(error or "Lean extraction failed")
        return canonical

    return extract


def statement_ast_extractor(text: str) -> str:
    return make_lean_ast_extractor()(text)
