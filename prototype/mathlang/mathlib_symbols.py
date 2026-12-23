"""Local Mathlib declaration index for pre-compilation symbol checks.

The index is deliberately source-based and standard-library only.  It does not
replace Lean elaboration: it retrieves auditable source locations and close
declaration names, while Lean ``#check`` authoritatively confirms index misses.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .lean_verify import LeanEnvironmentError, LeanSymbolConfirmation


_IDENTIFIER = r"(?:[^\W\d][\w']*|«[^»\r\n]+»)"
_NAMESPACE_RE = re.compile(
    rf"^\s*namespace\s+({_IDENTIFIER}(?:\.{_IDENTIFIER})*)(?=\s|$)"
)
_SECTION_RE = re.compile(rf"^\s*section\s+({_IDENTIFIER})?(?=\s|$)")
_END_RE = re.compile(
    rf"^\s*end(?:\s+({_IDENTIFIER}(?:\.{_IDENTIFIER})*))?(?=\s|$)"
)
_DECLARATION_RE = re.compile(
    rf"^(?:@\[[^\]]*\]\s*)?"
    rf"(?:(?:protected|noncomputable|nonrec|unsafe|partial|inline|reducible)\s+)*"
    rf"(?P<kind>theorem|lemma|def|abbrev|axiom|opaque|structure|class|inductive)"
    rf"\s+(?P<name>{_IDENTIFIER})(?=\s|:|\(|=)"
)
_QUALIFIED_IDENTIFIER_RE = re.compile(
    rf"(?<![\w'.«])({_IDENTIFIER}(?:\.{_IDENTIFIER})+)(?![\w'.»])"
)
_IMPORT_RE = re.compile(r"(?m)^\s*import\s+[^\n]*")


def find_mathlib_directory(project_dir: str | Path) -> Path | None:
    """Locate Mathlib in a mathlib checkout or a Lake project's package directory."""

    root = Path(project_dir).resolve()
    for candidate in (
        root / "Mathlib",
        root / ".lake" / "packages" / "mathlib" / "Mathlib",
    ):
        if candidate.is_dir():
            return candidate
    return None


@dataclass(frozen=True)
class MathlibSymbol:
    name: str
    kind: str
    path: str
    line: int

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "path": self.path,
            "line": self.line,
        }


@dataclass(frozen=True)
class UnknownMathlibSymbol:
    name: str
    suggestions: list[MathlibSymbol]

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "suggestions": [item.to_dict() for item in self.suggestions],
        }


@dataclass(frozen=True)
class MathlibSymbolPrevalidation:
    ok: bool
    checked: list[str]
    unknown: list[UnknownMathlibSymbol]
    diagnostics: list[str]
    index_root: str
    files_scanned: int
    confirmation: dict[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "checked": self.checked,
            "unknown": [item.to_dict() for item in self.unknown],
            "diagnostics": self.diagnostics,
            "index_root": self.index_root,
            "files_scanned": self.files_scanned,
            "confirmation": self.confirmation,
        }


class MathlibSymbolIndex:
    """Lazily scan a Mathlib checkout and resolve fully qualified declarations."""

    def __init__(self, mathlib_dir: str | Path) -> None:
        self.mathlib_dir = Path(mathlib_dir).resolve()
        if not self.mathlib_dir.is_dir():
            raise ValueError(f"Mathlib directory not found: {self.mathlib_dir}")
        self._symbols: dict[str, MathlibSymbol] | None = None
        self._namespaces: set[str] | None = None
        self._files_scanned = 0

    @property
    def files_scanned(self) -> int:
        self._ensure_loaded()
        return self._files_scanned

    def lookup(self, name: str) -> MathlibSymbol | None:
        self._ensure_loaded()
        return self._symbols.get(name)  # type: ignore[union-attr]

    def search(self, query: str, *, limit: int = 5) -> list[MathlibSymbol]:
        """Return declarations ordered by identifier similarity, preferring one namespace."""

        if limit < 1:
            raise ValueError("limit must be >= 1")
        self._ensure_loaded()
        exact = self.lookup(query)
        if exact is not None:
            return [exact]

        query_root = query.split(".", 1)[0] if "." in query else None
        query_local = query.rsplit(".", 1)[-1]
        candidates = [
            symbol
            for symbol in self._symbols.values()  # type: ignore[union-attr]
            if query_root is None or symbol.name.split(".", 1)[0] == query_root
        ]

        def score(symbol: MathlibSymbol) -> float:
            local = symbol.name.rsplit(".", 1)[-1]
            similarity = max(
                difflib.SequenceMatcher(None, query, symbol.name).ratio(),
                difflib.SequenceMatcher(None, query_local, local).ratio(),
            )
            prefix_length = 0
            for left, right in zip(query_local, local):
                if left != right:
                    break
                prefix_length += 1
            prefix_ratio = prefix_length / max(len(query_local), len(local), 1)
            return similarity + 0.5 * prefix_ratio

        return sorted(candidates, key=lambda item: (-score(item), item.name))[:limit]

    def validate(
        self,
        source: str,
        *,
        suggestion_limit: int = 3,
        confirm_unknown: Callable[[list[str]], set[str] | LeanSymbolConfirmation] | None = None,
    ) -> MathlibSymbolPrevalidation:
        """Check qualified constants and confirm any source-index misses with Lean."""

        if suggestion_limit < 1:
            raise ValueError("suggestion_limit must be >= 1")
        self._ensure_loaded()
        checked: list[str] = []
        index_misses: list[str] = []
        code = _IMPORT_RE.sub(
            lambda match: " " * len(match.group(0)),
            _without_comments_and_strings(source),
        )
        for match in _QUALIFIED_IDENTIFIER_RE.finditer(code):
            name = match.group(1)
            root = name.split(".", 1)[0]
            root_label = root[1:-1] if root.startswith("«") and root.endswith("»") else root
            if root not in self._namespaces and not root_label[:1].isupper():  # type: ignore[operator]
                continue
            if name in checked:
                continue
            checked.append(name)
            if self.lookup(name) is None:
                index_misses.append(name)

        confirmation: dict[str, object] | None = None
        if index_misses:
            if confirm_unknown is None:
                raise LeanEnvironmentError(
                    "Mathlib source-index misses require Lean #check confirmation; "
                    "the verifier provides no symbol confirmation seam"
                )
            response = confirm_unknown(index_misses)
            if isinstance(response, LeanSymbolConfirmation):
                confirmation = response.to_dict()
                confirmed_missing = set(response.missing).intersection(index_misses)
            else:
                confirmed_missing = set(response).intersection(index_misses)
                confirmation = {
                    "method": "injected_confirmer",
                    "checked": list(index_misses),
                    "missing": sorted(confirmed_missing),
                    "confirmation_completed": True,
                }
        else:
            confirmed_missing = set()
        unknown: list[UnknownMathlibSymbol] = []
        diagnostics: list[str] = []
        for name in index_misses:
            if name not in confirmed_missing:
                continue
            suggestions = self.search(name, limit=suggestion_limit)
            unknown.append(UnknownMathlibSymbol(name=name, suggestions=suggestions))
            rendered = ", ".join(
                f"{item.name} ({item.path}:{item.line})" for item in suggestions
            )
            diagnostics.append(
                f"mathlib_symbol_unknown: Lean #check confirmed {name} is unknown; "
                f"closest local Mathlib declarations: {rendered or 'none'}"
            )
        return MathlibSymbolPrevalidation(
            ok=not unknown,
            checked=checked,
            unknown=unknown,
            diagnostics=diagnostics,
            index_root=str(self.mathlib_dir),
            files_scanned=self.files_scanned,
            confirmation=confirmation,
        )

    def _ensure_loaded(self) -> None:
        if self._symbols is not None:
            return

        symbols: dict[str, MathlibSymbol] = {}
        namespaces: set[str] = set()
        files_scanned = 0
        for path in sorted(self.mathlib_dir.rglob("*.lean")):
            relative_path = path.relative_to(self.mathlib_dir).as_posix()
            contents = path.read_text(encoding="utf-8", errors="replace")
            files_scanned += 1
            scopes: list[tuple[str, str]] = []
            for line_number, line in enumerate(contents.splitlines(), start=1):
                namespace_match = _NAMESPACE_RE.match(line)
                if namespace_match is not None:
                    name = namespace_match.group(1)
                    scopes.append(("namespace", name))
                    namespaces.add(name.split(".", 1)[0])
                    continue

                section_match = _SECTION_RE.match(line)
                if section_match is not None:
                    scopes.append(("section", section_match.group(1) or ""))
                    continue

                end_match = _END_RE.match(line)
                if end_match is not None:
                    end_name = end_match.group(1)
                    if end_name is None:
                        if scopes:
                            scopes.pop()
                    else:
                        while scopes and scopes[-1][1] != end_name:
                            scopes.pop()
                        if scopes:
                            scopes.pop()
                    continue

                declaration_match = _DECLARATION_RE.match(line)
                if declaration_match is None:
                    continue
                prefix = line[: declaration_match.start("kind")]
                if re.search(r"\bprivate\b", prefix):
                    continue
                namespace = ".".join(
                    name for kind, name in scopes if kind == "namespace" and name
                )
                local_name = declaration_match.group("name")
                qualified_name = f"{namespace}.{local_name}" if namespace else local_name
                symbols.setdefault(
                    qualified_name,
                    MathlibSymbol(
                        name=qualified_name,
                        kind=declaration_match.group("kind"),
                        path=relative_path,
                        line=line_number,
                    ),
                )

        self._symbols = symbols
        self._namespaces = namespaces
        self._files_scanned = files_scanned


def _without_comments_and_strings(source: str) -> str:
    """Blank comments and string literals while preserving line boundaries."""

    output: list[str] = []
    index = 0
    block_depth = 0
    in_string = False
    escaped = False
    while index < len(source):
        character = source[index]
        if block_depth:
            if source.startswith("/-", index):
                block_depth += 1
                output.extend("  ")
                index += 2
            elif source.startswith("-/", index):
                block_depth -= 1
                output.extend("  ")
                index += 2
            else:
                output.append("\n" if character == "\n" else " ")
                index += 1
            continue
        if in_string:
            output.append("\n" if character == "\n" else " ")
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            index += 1
            continue
        if source.startswith("--", index):
            output.extend("  ")
            index += 2
            while index < len(source) and source[index] != "\n":
                output.append(" ")
                index += 1
            continue
        if source.startswith("/-", index):
            block_depth = 1
            output.extend("  ")
            index += 2
            continue
        if character == '"':
            in_string = True
            output.append(" ")
            index += 1
            continue
        output.append(character)
        index += 1
    return "".join(output)
