"""Section 5.3/5.4 width gate for the fixed ``Rxx/nxxx/X`` diagnostic block.

All legal renders of the model-visible diagnostic block must tokenize to the
same number of tokens under the frozen canonical tokenizer.  The tokenizer is
content-addressed: every load re-verifies the file SHA256 recorded in the
freeze package, so a silently swapped artifact cannot pass the gate.

This module also wraps the runtime P1 pairing result
(:func:`mathlang.paired_analysis.evaluate_paired_blocks`) into the three
coverage tiers required by section 5.3:

* coverage < 30% or missing token measurements -> ``无法评估``
* 30% <= coverage < 80% -> ``探索性``
* coverage >= 80% -> ``通过`` (only if no pair exceeds the 10% tolerance)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from .diagnosis_policy import STRATEGY_TABLE
from .labels import PLACEBO_DIAG_BLOCK, WIRE_CODE_TO_REASON, render_diag
from .paired_analysis import evaluate_paired_blocks

PROTOTYPE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = (
    PROTOTYPE_ROOT
    / "results"
    / "freeze"
    / "MATHLANG-MECH-V1.5-R5-M2.1"
    / "tokenizer"
    / "DeepSeek-V3"
    / "MANIFEST.json"
)

STRATEGY_ORDER = ("A", "B", "C")
NODE_IDS = tuple(f"n{index:03d}" for index in range(1000))
TOKEN_COUNT_TOLERANCE = 0.10
DEFINITIVE_COVERAGE = 0.80
MINIMUM_COVERAGE = 0.30


class WidthGateError(RuntimeError):
    """Raised when the gate cannot be evaluated from trusted inputs."""


class TokenizerArtifactError(WidthGateError):
    """Raised when the frozen tokenizer artifact is missing or altered."""


class BlockTokenizer(Protocol):
    tokenizer_id: str
    tokenizer_sha256: str

    def count(self, text: str) -> int: ...


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class TokenizerManifest:
    tokenizer_id: str
    family: str
    model_family: str
    version: str
    kind: str
    file: str
    sha256: str
    size_bytes: int
    vocab_size: int
    add_special_tokens: bool
    upstream_url: str
    download_url: str
    downloaded_at: str
    license: str
    assumption: str
    path: str = field(default="", compare=False, repr=False)

    @property
    def directory(self) -> Path:
        return Path(self.path).resolve().parent

    @classmethod
    def from_file(cls, manifest_path: str | Path) -> "TokenizerManifest":
        path = Path(manifest_path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise TokenizerArtifactError(f"tokenizer manifest not found: {path}") from exc
        _require(isinstance(data, dict), "tokenizer manifest must be a JSON object")
        required = (
            "tokenizer_id",
            "family",
            "model_family",
            "version",
            "kind",
            "file",
            "sha256",
            "size_bytes",
            "vocab_size",
            "add_special_tokens",
            "upstream_url",
            "download_url",
            "downloaded_at",
            "license",
            "assumption",
        )
        missing = [key for key in required if key not in data]
        _require(not missing, f"tokenizer manifest missing fields: {missing}")
        manifest = cls(
            tokenizer_id=str(data["tokenizer_id"]),
            family=str(data["family"]),
            model_family=str(data["model_family"]),
            version=str(data["version"]),
            kind=str(data["kind"]),
            file=str(data["file"]),
            sha256=str(data["sha256"]).lower(),
            size_bytes=int(data["size_bytes"]),
            vocab_size=int(data["vocab_size"]),
            add_special_tokens=bool(data["add_special_tokens"]),
            upstream_url=str(data["upstream_url"]),
            download_url=str(data["download_url"]),
            downloaded_at=str(data["downloaded_at"]),
            license=str(data["license"]),
            assumption=str(data["assumption"]),
            path=str(path.resolve()),
        )
        manifest._validate()
        return manifest

    def _validate(self) -> None:
        _require(bool(self.tokenizer_id), "tokenizer_id must be non-empty")
        _require(self.kind == "tokenizers_json", f"unsupported tokenizer kind: {self.kind!r}")
        _require(
            not self.add_special_tokens,
            "add_special_tokens must be false for the width gate",
        )
        _require(
            len(self.sha256) == 64
            and all(ch in "0123456789abcdef" for ch in self.sha256),
            "sha256 must be 64 lowercase hex characters",
        )
        _require(
            Path(self.file).name == self.file,
            "tokenizer file must be a plain filename next to the manifest",
        )
        _require(self.size_bytes > 0, "size_bytes must be positive")
        _require(self.vocab_size > 0, "vocab_size must be positive")

    def verify_artifact(self) -> Path:
        """Return the verified tokenizer path or raise ``TokenizerArtifactError``."""

        artifact = self.directory / self.file
        if not artifact.is_file():
            raise TokenizerArtifactError(f"tokenizer artifact missing: {artifact}")
        size = artifact.stat().st_size
        if size != self.size_bytes:
            raise TokenizerArtifactError(
                f"tokenizer size mismatch: expected {self.size_bytes}, got {size}"
            )
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        if digest != self.sha256:
            raise TokenizerArtifactError(
                "tokenizer SHA256 mismatch: "
                f"expected {self.sha256}, got {digest}"
            )
        return artifact


class FrozenTokenizer:
    """Tokenizers-JSON backed counter with a verified artifact identity."""

    def __init__(self, manifest: TokenizerManifest, artifact: Path) -> None:
        try:
            from tokenizers import Tokenizer as _Tokenizer
        except ImportError as exc:  # pragma: no cover - environment guard
            raise WidthGateError(
                "the 'tokenizers' package is required to load the frozen artifact"
            ) from exc
        self.manifest = manifest
        self.tokenizer_id = manifest.tokenizer_id
        self.tokenizer_sha256 = manifest.sha256
        self._tokenizer = _Tokenizer.from_file(str(artifact))
        actual_vocab = self._tokenizer.get_vocab_size()
        if actual_vocab != manifest.vocab_size:
            raise TokenizerArtifactError(
                f"vocab size mismatch: expected {manifest.vocab_size}, got {actual_vocab}"
            )

    def count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)


def load_manifest(manifest_path: str | Path = DEFAULT_MANIFEST) -> TokenizerManifest:
    return TokenizerManifest.from_file(manifest_path)


def load_frozen_tokenizer(
    manifest_path: str | Path = DEFAULT_MANIFEST,
) -> FrozenTokenizer:
    manifest = load_manifest(manifest_path)
    return FrozenTokenizer(manifest, manifest.verify_artifact())


def legal_strategies(reason_code: str) -> tuple[str, ...]:
    """Strategies that can legally pair with a mechanism reason.

    Uses the union of the three S1 columns (default, budget-exhausted,
    structure-empty fallback); rows for truncation/infrastructure are excluded
    because they have no fixed wire code.
    """

    if reason_code not in WIRE_CODE_TO_REASON.values():
        raise ValueError(f"reason has no fixed diagnostic block: {reason_code!r}")
    row = STRATEGY_TABLE[reason_code]
    legal = {strategy for strategy in row if strategy in STRATEGY_ORDER}
    return tuple(strategy for strategy in STRATEGY_ORDER if strategy in legal)


def legal_block_texts() -> tuple[str, ...]:
    """All legal model-visible renders, including the C2V placebo block."""

    blocks: list[str] = []
    for reason_code in WIRE_CODE_TO_REASON.values():
        for strategy in legal_strategies(reason_code):
            for node_id in NODE_IDS:
                blocks.append(render_diag(reason_code, node_id, strategy))
    blocks.append(PLACEBO_DIAG_BLOCK)
    return tuple(blocks)


def check_block_width(
    tokenizer: BlockTokenizer,
    *,
    blocks: Sequence[str] | None = None,
    expected_tokens: int | None = None,
    violation_sample: int = 5,
) -> dict[str, Any]:
    """Verify that every legal block has exactly the same token count."""

    texts = tuple(blocks) if blocks is not None else legal_block_texts()
    if not texts:
        raise ValueError("no blocks to evaluate")
    buckets: dict[int, list[str]] = {}
    for text in texts:
        count = tokenizer.count(text)
        if count <= 0:
            raise WidthGateError(f"tokenizer returned a non-positive count for {text!r}")
        buckets.setdefault(count, []).append(text)

    histogram = {count: len(items) for count, items in sorted(buckets.items())}
    uniform = len(histogram) == 1
    expected_ok = True
    if expected_tokens is not None:
        expected_ok = uniform and expected_tokens in histogram
    violations: dict[str, list[str]] = {}
    if not uniform or not expected_ok:
        for count, items in sorted(buckets.items()):
            if uniform and count == expected_tokens:
                continue
            violations[str(count)] = items[:violation_sample]
    gate = "通过" if uniform and expected_ok else "未通过"
    return {
        "tokenizer_id": tokenizer.tokenizer_id,
        "tokenizer_sha256": tokenizer.tokenizer_sha256,
        "block_count": len(texts),
        "token_count_histogram": {str(k): v for k, v in histogram.items()},
        "uniform": uniform,
        "expected_tokens": expected_tokens,
        "gate": gate,
        "violations": violations,
    }


def assess_pair_report(paired_report: Mapping[str, Any]) -> str:
    """Map a runtime P1 report to the section 5.3 conclusion tiers."""

    gate = paired_report.get("gate")
    coverage = paired_report.get("pairing_coverage")
    complete = paired_report.get("token_measurement_complete", True)
    if gate == "未通过":
        return "未通过"
    if gate == "无法评估" or not complete:
        return "无法评估"
    if not isinstance(coverage, (int, float)) or isinstance(coverage, bool):
        return "无法评估"
    if coverage < MINIMUM_COVERAGE:
        return "无法评估"
    if coverage < DEFINITIVE_COVERAGE:
        return "探索性"
    return "通过"


def paired_width_report(
    left_records: Sequence[Mapping[str, Any]],
    right_records: Sequence[Mapping[str, Any]],
    *,
    left_arm: str,
    right_arm: str,
    tolerance: float = TOKEN_COUNT_TOLERANCE,
    minimum_coverage: float = MINIMUM_COVERAGE,
) -> dict[str, Any]:
    """Pair attempts by ``(task, repeat, attempt_no)`` and tier the conclusion.

    Attempt records must carry ``diagnostic_block`` and
    ``diagnostic_block_tokens`` (written by ``eval_pipeline`` when a frozen
    tokenizer is supplied).
    """

    paired = evaluate_paired_blocks(
        left_records,
        right_records,
        left_arm=left_arm,
        right_arm=right_arm,
        tolerance=tolerance,
        minimum_coverage=minimum_coverage,
    )
    return {"paired": paired, "conclusion": assess_pair_report(paired)}


def run_width_gate(
    *,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    expected_tokens: int | None = None,
    paired_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    tokenizer = load_frozen_tokenizer(manifest_path)
    width = check_block_width(tokenizer, expected_tokens=expected_tokens)
    pair_conclusion = assess_pair_report(paired_report) if paired_report else None
    if width["gate"] == "未通过" or pair_conclusion == "未通过":
        overall = "未通过"
    elif pair_conclusion in {None, "通过"}:
        overall = "通过"
    else:
        overall = pair_conclusion
    return {
        "block_width": width,
        "paired_conclusion": pair_conclusion,
        "gate": overall,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MECH-V1.5-R5 block width gate")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--expected-tokens", type=int, default=None)
    parser.add_argument(
        "--paired-json",
        type=Path,
        default=None,
        help="runtime evaluate_paired_blocks JSON report",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    paired_report = None
    if args.paired_json is not None:
        paired_report = json.loads(args.paired_json.read_text(encoding="utf-8"))
    report = run_width_gate(
        manifest_path=args.manifest,
        expected_tokens=args.expected_tokens,
        paired_report=paired_report,
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.json_out is not None:
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if report["gate"] in {"通过", "探索性"} else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
