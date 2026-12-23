"""Deterministic candidate-statement equivalence for MECH-V1.5-R5 (M2-2).

The fixed verification order in the frozen spec is:

1. deterministic normalization / AST equality of the candidate theorem
   declaration against the frozen ``formal_statement``;
2. Lean kernel acceptance of the full proof;
3. blinded informal-to-formal semantic audit.

This module implements step 1 only.  It is deliberately conservative:

* A positive result (``statement_equivalent is True``) requires either exact
  equality of the normalized declarations or equality of supplied canonical
  AST digests.
* A text mismatch without AST evidence is *not* reported as false.  It yields
  ``None`` ("undetermined") and must be resolved by the blind audit.
* Only a preserved-name violation or an AST-digest mismatch is reported as
  deterministic ``False``.

The normalization is lexical: comments are removed, a fixed Unicode-to-ASCII
math table is applied, and whitespace is collapsed.  It is deterministic and
auditable, but it is not a Lean parser.  ``candidate_statement_ast_sha256``
therefore stays ``None`` unless a canonical AST is supplied by an external
Lean-side extractor.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

__all__ = [
    "Declaration",
    "DeclarationNotFound",
    "StatementCheck",
    "ast_digest",
    "check_statement",
    "extract_declaration",
    "normalize_statement",
]


class DeclarationNotFound(ValueError):
    """No ``theorem`` / ``lemma`` declaration could be extracted."""


_UNICODE_MAP = {
    "∀": "forall",
    "∃": "exists",
    "→": "->",
    "←": "<-",
    "↔": "<->",
    "∧": "/\\",
    "∨": "\\/",
    "¬": "not",
    "≠": "!=",
    "≤": "<=",
    "≥": ">=",
    "∈": "in",
    "∉": "notin",
    "ℕ": "Nat",
    "ℤ": "Int",
    "ℚ": "Rat",
    "ℝ": "Real",
    "ℂ": "Complex",
    "⊢": "|-",
}

_DECL_RE = re.compile(
    r"(?ms)^[ \t]*(?:private\s+|protected\s+|noncomputable\s+|partial\s+|unsafe\s+)*"
    r"(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_'!?.]*)\b"
    r"(?P<body>.*?)(?::=)"
)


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


def normalize_statement(text: str) -> str:
    """Apply the frozen lexical canonicalization to Lean declaration text."""

    if not isinstance(text, str):
        raise TypeError("statement text must be a string")
    stripped = _strip_comments(text)
    for source, target in _UNICODE_MAP.items():
        stripped = stripped.replace(source, target)
    return re.sub(r"\s+", " ", stripped).strip()


@dataclass(frozen=True)
class Declaration:
    name: str | None
    text: str


def extract_declaration(text: str) -> Declaration:
    """Extract the first theorem/lemma declaration, stopping before ``:=``."""

    match = _DECL_RE.search(text)
    if match is None:
        raise DeclarationNotFound("no theorem/lemma declaration found")
    name = match.group(1)
    body = normalize_statement(match.group("body"))
    return Declaration(name=name, text=f"theorem {name} {body}".strip())


def ast_digest(ast: Mapping[str, Any] | Sequence[Any] | str) -> str:
    """Return a stable SHA256 for a canonical AST payload.

    Mappings/sequences are serialized with sorted keys and no optional
    whitespace.  A string is treated as an already-canonical s-expression and
    only whitespace-normalized, so callers must pass canonical text.
    """

    if isinstance(ast, str):
        payload = re.sub(r"\s+", " ", ast).strip()
    elif isinstance(ast, (Mapping, Sequence)):
        payload = json.dumps(ast, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    else:
        raise TypeError("AST payload must be a mapping, a sequence or a string")
    if not payload:
        raise ValueError("AST payload must be non-empty")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StatementCheck:
    """Outcome of the deterministic statement check for one candidate."""

    statement_equivalent: bool | None
    check_method: str
    check_status: str
    formal_statement_sha256: str | None
    candidate_statement_sha256: str | None
    candidate_statement_ast_sha256: str | None
    candidate_theorem_name: str | None
    theorem_name_preserved: bool | None
    detail: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = {
            "statement_equivalent": self.statement_equivalent,
            "check_method": self.check_method,
            "check_status": self.check_status,
            "formal_statement_sha256": self.formal_statement_sha256,
            "candidate_statement_sha256": self.candidate_statement_sha256,
            "candidate_statement_ast_sha256": self.candidate_statement_ast_sha256,
            "candidate_theorem_name": self.candidate_theorem_name,
            "theorem_name_preserved": self.theorem_name_preserved,
            "detail": self.detail,
        }
        data.update(self.extra)
        return data


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_statement(
    frozen_statement: str | None,
    candidate_source: str,
    *,
    theorem_name: str | None = None,
    candidate_ast: Mapping[str, Any] | Sequence[Any] | str | None = None,
    frozen_ast: Mapping[str, Any] | Sequence[Any] | str | None = None,
) -> StatementCheck:
    """Run the deterministic equivalence check for one candidate.

    ``frozen_statement`` is the dataset anchor; when it is missing (legacy or
    prototype problems) the result is ``None`` with status
    ``no_frozen_statement`` and the caller keeps its legacy verification path.
    """

    candidate_sha = _sha256(candidate_source)
    if frozen_statement is None or not str(frozen_statement).strip():
        return StatementCheck(
            statement_equivalent=None,
            check_method="unavailable",
            check_status="no_frozen_statement",
            formal_statement_sha256=None,
            candidate_statement_sha256=candidate_sha,
            candidate_statement_ast_sha256=None,
            candidate_theorem_name=None,
            theorem_name_preserved=None,
            detail="frozen formal_statement is absent; legacy verification path",
        )

    try:
        frozen_decl = extract_declaration(str(frozen_statement))
        frozen_text = frozen_decl.text
    except DeclarationNotFound:
        frozen_decl = Declaration(name=None, text=normalize_statement(str(frozen_statement)))
        frozen_text = frozen_decl.text
    formal_sha = _sha256(frozen_text)

    try:
        candidate_decl = extract_declaration(candidate_source)
    except DeclarationNotFound as exc:
        return StatementCheck(
            statement_equivalent=False,
            check_method="declaration_extraction",
            check_status="candidate_declaration_not_found",
            formal_statement_sha256=formal_sha,
            candidate_statement_sha256=candidate_sha,
            candidate_statement_ast_sha256=None,
            candidate_theorem_name=None,
            theorem_name_preserved=False if theorem_name or frozen_decl.name else None,
            detail=str(exc),
        )

    expected_name = theorem_name or frozen_decl.name
    name_ok: bool | None = None
    if expected_name is not None:
        name_ok = candidate_decl.name == expected_name
    if name_ok is False:
        return StatementCheck(
            statement_equivalent=False,
            check_method="theorem_name",
            check_status="theorem_name_mismatch",
            formal_statement_sha256=formal_sha,
            candidate_statement_sha256=candidate_sha,
            candidate_statement_ast_sha256=None,
            candidate_theorem_name=candidate_decl.name,
            theorem_name_preserved=False,
            detail=f"expected theorem '{expected_name}', found '{candidate_decl.name}'",
        )

    candidate_ast_sha = ast_digest(candidate_ast) if candidate_ast is not None else None
    frozen_ast_sha = ast_digest(frozen_ast) if frozen_ast is not None else None

    if candidate_decl.text == frozen_text:
        return StatementCheck(
            statement_equivalent=True,
            check_method="normalized_text",
            check_status="deterministic_equivalent",
            formal_statement_sha256=formal_sha,
            candidate_statement_sha256=candidate_sha,
            candidate_statement_ast_sha256=candidate_ast_sha,
            candidate_theorem_name=candidate_decl.name,
            theorem_name_preserved=name_ok,
            detail="normalized declarations are identical",
        )

    if candidate_ast_sha is not None and frozen_ast_sha is not None:
        equivalent = candidate_ast_sha == frozen_ast_sha
        return StatementCheck(
            statement_equivalent=equivalent,
            check_method="ast",
            check_status="ast_equivalent" if equivalent else "ast_mismatch",
            formal_statement_sha256=formal_sha,
            candidate_statement_sha256=candidate_sha,
            candidate_statement_ast_sha256=candidate_ast_sha,
            candidate_theorem_name=candidate_decl.name,
            theorem_name_preserved=name_ok,
            detail="canonical AST digests match" if equivalent else "canonical AST digests differ",
        )

    return StatementCheck(
        statement_equivalent=None,
        check_method="normalized_text",
        check_status="undetermined",
        formal_statement_sha256=formal_sha,
        candidate_statement_sha256=candidate_sha,
        candidate_statement_ast_sha256=candidate_ast_sha,
        candidate_theorem_name=candidate_decl.name,
        theorem_name_preserved=name_ok,
        detail="normalized declarations differ and no canonical AST pair is available",
    )
