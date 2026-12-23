"""Multi-sample self-consistency for candidate confidence.

The generator's self-reported confidence is an uncalibrated prior.  This
module replaces it with an auditable agreement rate across independently
sampled candidates.  It does not claim that agreement proves semantic
equivalence; the existing structural Critic and Lean verifier remain separate
gates.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from .autoformalize import Candidate


class SamplingProvider(Protocol):
    name: str

    def generate(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str] = (),
    ) -> "Candidate": ...


class SelfConsistencyError(RuntimeError):
    """A sampled group failed after retaining completed-sample evidence."""

    def __init__(
        self,
        message: str,
        *,
        evidence: dict[str, Any],
        cause: Exception,
    ) -> None:
        super().__init__(message)
        self.evidence = evidence
        self.cause = cause


_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def _strip_comments(source: str) -> str:
    """Remove Lean comments while preserving strings and nested block comments."""

    output: list[str] = []
    index = 0
    state = "code"
    block_depth = 0
    escaped = False
    while index < len(source):
        character = source[index]
        pair = source[index : index + 2]
        if state == "code":
            if character == '"':
                output.append(character)
                state = "string"
                escaped = False
                index += 1
            elif pair == "--":
                state = "line_comment"
                index += 2
            elif pair == "/-":
                state = "block_comment"
                block_depth = 1
                index += 2
            else:
                output.append(character)
                index += 1
        elif state == "string":
            output.append(character)
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                state = "code"
            index += 1
        elif state == "line_comment":
            if character == "\n":
                output.append(character)
                state = "code"
            index += 1
        else:
            if pair == "/-":
                block_depth += 1
                index += 2
            elif pair == "-/":
                block_depth -= 1
                index += 2
                if block_depth == 0:
                    output.append(" ")
                    state = "code"
            else:
                if character == "\n":
                    output.append(character)
                index += 1
    return "".join(output)


def _find_assignment(source: str, start: int) -> int | None:
    """Find the theorem proof delimiter outside string literals."""

    in_string = False
    escaped = False
    for index in range(start, len(source) - 1):
        character = source[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
        elif character == '"':
            in_string = True
        elif source.startswith(":=", index):
            return index
    return None


def _normalise(value: str) -> str:
    """Canonicalise whitespace without merging distinct identifiers.

    Lean treats whitespace around punctuation as insignificant in the cases
    handled here.  Tokenising first makes ``x : ℝ``, ``x:ℝ`` and
    ``( x : ℝ )`` comparable while keeping ``x y`` distinct from ``xy``.
    """

    return " ".join(_TOKEN_RE.findall(value))


def _fingerprints(source: str, theorem_name: str) -> tuple[str, str]:
    without_comments = _strip_comments(source)
    match = re.search(
        rf"(?ms)^\s*(?:(?:private|protected|noncomputable)\s+)*"
        rf"(?:@\[[^\]]*\]\s*)*theorem\s+{re.escape(theorem_name)}\b",
        without_comments,
    )
    assignment = _find_assignment(without_comments, match.end() if match else 0)
    if match is None or assignment is None:
        statement_source = (
            without_comments[:assignment]
            if assignment is not None
            else without_comments
        )
        return f"invalid:{_normalise(statement_source)}", _normalise(without_comments)

    statement = _normalise(
        f"theorem {theorem_name} {without_comments[match.end():assignment]}"
    )
    proof = _normalise(without_comments[assignment + 2 :])
    return statement, proof


def _sample_fingerprints(
    statement_keys: Sequence[str],
    proof_keys: Sequence[str],
) -> list[dict[str, Any]]:
    return [
        {
            "sample": index + 1,
            "statement": statement_keys[index],
            "proof": proof_keys[index],
        }
        for index in range(len(statement_keys))
    ]


def _clusters(
    keys: Sequence[str],
    counts: Counter[str],
    sample_indices: Sequence[int],
) -> list[dict[str, Any]]:
    items = [
        {
            "fingerprint": key,
            "sample_indices": [
                sample_indices[index] + 1
                for index, value in enumerate(keys)
                if value == key
            ],
            "size": count,
        }
        for key, count in counts.items()
    ]
    return sorted(items, key=lambda item: (-item["size"], item["sample_indices"][0]))


def _sampling_metadata(provider: SamplingProvider) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    temperature = getattr(provider, "self_consistency_temperature", None)
    if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
        metadata["sampling_temperature"] = temperature
    seed_strategy = getattr(provider, "self_consistency_seed_strategy", None)
    if isinstance(seed_strategy, str) and seed_strategy:
        metadata["sampling_seed_strategy"] = seed_strategy
    return metadata


def _partial_evidence(
    *,
    provider: SamplingProvider,
    samples: int,
    failed_sample: int,
    error: Exception,
    statement_keys: Sequence[str],
    proof_keys: Sequence[str],
) -> dict[str, Any]:
    return {
        "method": "theorem_statement_self_consistency",
        "samples": samples,
        "samples_completed": len(statement_keys),
        "failed_sample": failed_sample,
        "error_type": type(error).__name__,
        "statement_cluster_sizes": sorted(
            Counter(statement_keys).values(), reverse=True
        ),
        "proof_cluster_sizes": sorted(Counter(proof_keys).values(), reverse=True),
        "sample_fingerprints": _sample_fingerprints(statement_keys, proof_keys),
        **_sampling_metadata(provider),
    }


def calibrate_candidate(
    provider: SamplingProvider,
    problem: dict[str, Any],
    diagnostics: Sequence[str] = (),
    *,
    samples: int = 3,
) -> tuple["Candidate", dict[str, Any]]:
    """Sample candidates and return the modal theorem statement.

    Confidence is the share of samples agreeing with the selected theorem
    statement.  Proof agreement is reported separately and does not lower the
    confidence because different valid proofs may establish the same claim.
    Ties are resolved by first occurrence, keeping the result deterministic for
    a scripted provider.
    """

    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2:
        raise ValueError("samples must be an integer >= 2")

    from .autoformalize import Candidate

    theorem_name = str(problem.get("name", ""))
    generated: list[Candidate] = []
    statement_keys: list[str] = []
    proof_keys: list[str] = []
    generate_sample = getattr(provider, "generate_sample", None)
    for sample_index in range(samples):
        try:
            if callable(generate_sample):
                candidate = generate_sample(
                    problem,
                    diagnostics,
                    sample_index=sample_index,
                )
            else:
                candidate = provider.generate(problem, diagnostics)
        except Exception as exc:
            evidence = _partial_evidence(
                provider=provider,
                samples=samples,
                failed_sample=sample_index + 1,
                error=exc,
                statement_keys=statement_keys,
                proof_keys=proof_keys,
            )
            raise SelfConsistencyError(
                f"self-consistency sample {sample_index + 1}/{samples} failed",
                evidence=evidence,
                cause=exc,
            ) from exc
        statement_key, proof_key = _fingerprints(candidate.source, theorem_name)
        generated.append(candidate)
        statement_keys.append(statement_key)
        proof_keys.append(proof_key)

    statement_counts = Counter(statement_keys)
    selected_statement = statement_counts.most_common(1)[0][0]
    statement_indices = [
        index for index, key in enumerate(statement_keys) if key == selected_statement
    ]
    proof_counts = Counter(proof_keys[index] for index in statement_indices)
    selected_proof = proof_counts.most_common(1)[0][0]
    selected_index = next(
        index
        for index in statement_indices
        if proof_keys[index] == selected_proof
    )
    selected = generated[selected_index]
    statement_agreement = statement_counts[selected_statement] / samples
    proof_agreement = proof_counts[selected_proof] / len(statement_indices)

    evidence = {
        "method": "theorem_statement_self_consistency",
        "samples": samples,
        "statement_agreement": statement_agreement,
        "proof_agreement": proof_agreement,
        "statement_cluster_sizes": sorted(statement_counts.values(), reverse=True),
        "proof_cluster_sizes": sorted(proof_counts.values(), reverse=True),
        "statement_clusters": _clusters(
            statement_keys,
            statement_counts,
            list(range(samples)),
        ),
        "proof_clusters": _clusters(
            [proof_keys[index] for index in statement_indices],
            proof_counts,
            statement_indices,
        ),
        "sample_fingerprints": _sample_fingerprints(statement_keys, proof_keys),
        "selected_sample": selected_index + 1,
        "statement_fingerprint": selected_statement,
        "proof_fingerprint": selected_proof,
        **_sampling_metadata(provider),
    }
    calibrated = Candidate(
        source=selected.source,
        confidence=statement_agreement,
        provider=selected.provider,
        notes=[
            *selected.notes,
            (
                "Self-consistency calibration: "
                f"{statement_counts[selected_statement]}/{samples} samples agreed "
                "on the theorem statement"
            ),
        ],
        confidence_source="theorem_statement_self_consistency",
        confidence_evidence=evidence,
    )
    return calibrated, evidence


class _UsageTrackingProvider:
    """Track usage completeness across every call in one sampled group."""

    def __init__(self, delegate: SamplingProvider) -> None:
        self.delegate = delegate
        self.usage_complete = True

    def reset(self) -> None:
        self.usage_complete = True

    @property
    def name(self) -> str:
        return self.delegate.name

    @property
    def self_consistency_temperature(self) -> float | None:
        return getattr(self.delegate, "self_consistency_temperature", None)

    @property
    def self_consistency_seed_strategy(self) -> str | None:
        return getattr(self.delegate, "self_consistency_seed_strategy", None)

    def _usage_reported(self) -> bool:
        value = getattr(self.delegate, "last_usage_reported", None)
        if isinstance(value, bool):
            return value
        total_tokens = getattr(self.delegate, "total_tokens", 0)
        return (
            isinstance(total_tokens, int)
            and not isinstance(total_tokens, bool)
            and total_tokens > 0
        )

    def _record(self, call: Any) -> "Candidate":
        try:
            candidate = call()
        except Exception:
            self.usage_complete = False
            raise
        self.usage_complete = self.usage_complete and self._usage_reported()
        return candidate

    def generate(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str] = (),
    ) -> "Candidate":
        return self._record(lambda: self.delegate.generate(problem, diagnostics))

    def generate_sample(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str] = (),
        *,
        sample_index: int = 0,
    ) -> "Candidate":
        generate_sample = getattr(self.delegate, "generate_sample", None)
        if callable(generate_sample):
            return self._record(
                lambda: generate_sample(
                    problem,
                    diagnostics,
                    sample_index=sample_index,
                )
            )
        return self.generate(problem, diagnostics)


class SelfConsistencyProvider:
    """Provider adapter that makes one sampled group look like one generation."""

    def __init__(self, delegate: SamplingProvider, *, samples: int = 3) -> None:
        if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2:
            raise ValueError("samples must be an integer >= 2")
        self.delegate = delegate
        self.samples = samples
        self._tracker = _UsageTrackingProvider(delegate)

    @property
    def name(self) -> str:
        return self.delegate.name

    @property
    def total_tokens(self) -> int:
        return int(getattr(self.delegate, "total_tokens", 0))

    @property
    def last_usage_reported(self) -> bool:
        return self._tracker.usage_complete

    @property
    def network_retries(self) -> int:
        return int(getattr(self.delegate, "network_retries", 0))

    @property
    def max_tokens(self) -> int | None:
        return getattr(self.delegate, "max_tokens", None)

    def generate(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str] = (),
    ) -> "Candidate":
        self._tracker.reset()
        candidate, _ = calibrate_candidate(
            self._tracker,
            problem,
            diagnostics,
            samples=self.samples,
        )
        return candidate
