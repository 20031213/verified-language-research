"""Frozen MECH-V1.5-R5 run identity and configuration hashes (M2-3).

``R5Config`` carries the spec section 3.1 locked decoding/budget values and the
identity fields that must be present before a confirmatory run.  Missing
identity is an error, never a silent default, so open items OI-M2-002/004
cannot pass by accident.

Hashes are computed over canonical JSON (sorted keys, no optional whitespace).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

from .arm_contract import EXPERIMENT_ID
from .result_store import (
    BATCH_COMPLETION_STOP,
    BATCH_PROMPT_STOP,
    UNIT_TOKEN_CAP,
)

__all__ = [
    "DECODING_PARAMETERS",
    "REPEAT_SEEDS",
    "R5Config",
    "R5ConfigError",
    "canonical_json",
    "hash_analysis_plan",
    "hash_config",
]


class R5ConfigError(ValueError):
    """The R5 run configuration is incomplete or inconsistent."""


DECODING_PARAMETERS = {
    "temperature": 0.7,
    "top_p": 1.0,
    "max_tokens": 16_384,
    "max_attempts": 3,
    "prompt_token_reserve": 4_096,
    "unit_token_cap": UNIT_TOKEN_CAP,
    "batch_completion_stop": BATCH_COMPLETION_STOP,
    "batch_prompt_stop": BATCH_PROMPT_STOP,
    "critic_max_calls": 3,
    "critic_max_tokens": 2_048,
    "audit_max_candidates": 3,
    "audit_max_tokens": 2_048,
    "lean_timeout_seconds": 600,
}

REPEAT_SEEDS = (101, 202, 303)

_REQUIRED_IDENTITY = (
    "model",
    "endpoint",
    "dataset_sha256",
    "prompt_sha256",
    "analysis_plan_sha256",
    "input_visibility_manifest_sha256",
    "blinding_mapping_sha256",
    "tokenizer_id",
    "tokenizer_sha256",
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _require_sha256(name: str, value: str) -> None:
    if not isinstance(value, str) or len(value) != 64:
        raise R5ConfigError(f"{name} must be a 64-character SHA256")
    if any(character not in "0123456789abcdef" for character in value):
        raise R5ConfigError(f"{name} must be lowercase hex")


def hash_analysis_plan(plan: Mapping[str, Any] | str) -> str:
    """Hash a frozen analysis plan (mapping or already-canonical text)."""

    if isinstance(plan, str):
        return _sha256_text(plan)
    if not isinstance(plan, Mapping):
        raise R5ConfigError("analysis plan must be a mapping or a string")
    return _sha256_text(canonical_json(dict(plan)))


@dataclass(frozen=True)
class R5Config:
    model: str
    endpoint: str
    dataset_sha256: str
    prompt_sha256: str
    analysis_plan_sha256: str
    input_visibility_manifest_sha256: str
    blinding_mapping_sha256: str
    tokenizer_id: str
    tokenizer_sha256: str
    experiment_id: str = EXPERIMENT_ID
    repeat_seeds: tuple[int, int, int] = REPEAT_SEEDS
    temperature: float = DECODING_PARAMETERS["temperature"]
    top_p: float = DECODING_PARAMETERS["top_p"]
    max_tokens: int = DECODING_PARAMETERS["max_tokens"]
    max_attempts: int = DECODING_PARAMETERS["max_attempts"]
    prompt_token_reserve: int = DECODING_PARAMETERS["prompt_token_reserve"]
    unit_token_cap: int = DECODING_PARAMETERS["unit_token_cap"]
    batch_completion_stop: int = DECODING_PARAMETERS["batch_completion_stop"]
    batch_prompt_stop: int = DECODING_PARAMETERS["batch_prompt_stop"]
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.experiment_id != EXPERIMENT_ID:
            raise R5ConfigError(f"experiment_id must be {EXPERIMENT_ID}")
        missing = [
            name
            for name in _REQUIRED_IDENTITY
            if not isinstance(getattr(self, name), str)
            or not getattr(self, name).strip()
        ]
        if missing:
            raise R5ConfigError(f"missing required R5 identity fields: {missing}")
        for name in (
            "dataset_sha256",
            "prompt_sha256",
            "analysis_plan_sha256",
            "input_visibility_manifest_sha256",
            "blinding_mapping_sha256",
            "tokenizer_sha256",
        ):
            _require_sha256(name, getattr(self, name))
        if tuple(self.repeat_seeds) != REPEAT_SEEDS:
            raise R5ConfigError(f"repeat_seeds are frozen at {REPEAT_SEEDS}")
        locked = {
            "temperature": (self.temperature, 0.7),
            "top_p": (self.top_p, 1.0),
            "max_tokens": (self.max_tokens, 16_384),
            "max_attempts": (self.max_attempts, 3),
            "prompt_token_reserve": (self.prompt_token_reserve, 4_096),
            "unit_token_cap": (self.unit_token_cap, UNIT_TOKEN_CAP),
            "batch_completion_stop": (self.batch_completion_stop, BATCH_COMPLETION_STOP),
            "batch_prompt_stop": (self.batch_prompt_stop, BATCH_PROMPT_STOP),
        }
        for name, (actual, expected) in locked.items():
            if actual != expected:
                raise R5ConfigError(
                    f"{name} is frozen at {expected}, got {actual}"
                )
        if self.max_attempts * (
            self.max_tokens + self.prompt_token_reserve
        ) != UNIT_TOKEN_CAP:
            raise R5ConfigError("per-unit cap must equal max_attempts * (max_tokens + reserve)")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["repeat_seeds"] = list(self.repeat_seeds)
        data["experiment_id"] = self.experiment_id
        return data

    def config_sha256(self) -> str:
        return hash_config(self)


def hash_config(config: R5Config | Mapping[str, Any]) -> str:
    if isinstance(config, R5Config):
        payload = config.to_dict()
    elif isinstance(config, Mapping):
        payload = dict(config)
    else:
        raise R5ConfigError("config must be an R5Config or a mapping")
    return _sha256_text(canonical_json(payload))
