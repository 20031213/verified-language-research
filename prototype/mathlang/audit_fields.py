"""Section 8.3 audit-field registry.

Protocol §8.3 (and 执行提示词 §8.3 L496-510) list the mandatory audit fields.
OI-M2-011 records that the frozen schema does not carry them, and that a few
values could be dropped into free-form ``payload_json`` / ``final_record_json``
without any validation, which is exactly what is forbidden.

This module is the single source of truth for that gap:

* every section 8.3 field is registered once, with exactly one carrier;
* a carrier is either a real column (type, nullability, CHECK constraint) or a
  JSON document inside a named column that must pass an explicit structural
  validator before it is written;
* migration and ``ResultStore.audit_field_coverage`` both read this registry,
  so code and documentation cannot drift apart.

Free-form ``payload_json`` and ``final_record_json`` are *not* carriers here.
They stay free-form inputs; §8.3 closure may not be claimed through them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from .arm_contract import EXPERIMENT_ID, FIVE_ARM_NAMES, LEGACY_EXPERIMENT_ID

__all__ = [
    "AuditFieldError",
    "FieldSpec",
    "FIELDS",
    "SCOPE_TABLES",
    "GENERATION_STATES",
    "EXTRACTION_STATES",
    "VERIFICATION_CLASSES",
    "TRUNCATION_ATTRIBUTIONS",
    "JSON_VALIDATORS",
    "assert_schema_columns",
    "coverage_report",
    "column_check",
    "field_ids",
    "get_field",
    "iter_column_specs",
    "iter_json_containers",
    "resolve_json_path",
    "to_markdown",
    "validate_fields",
    "validate_value",
]


class AuditFieldError(ValueError):
    """Raised when a §8.3 field is missing, unknown or violates its type."""


SCOPE_TABLES = {"run": "runs", "unit": "units", "attempt": "unit_attempts"}

GENERATION_STATES = (
    "completed",
    "empty_response",
    "truncated",
    "provider_error",
    "not_attempted",
)
EXTRACTION_STATES = ("ast", "lexical", "not_attempted")
VERIFICATION_CLASSES = (
    "kernel_accepted",
    "kernel_rejected",
    "statement_blocked",
    "not_run",
)
TRUNCATION_ATTRIBUTIONS = ("generation_truncated", "none")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class FieldSpec:
    """One section 8.3 field and the single carrier that persists it."""

    name: str
    group: str
    scope: str
    carrier: str  # "column" | "json"
    kind: str  # text|sha256|int|bool_int|real01|enum|json
    validator: str
    write_point: str
    test: str
    column: str | None = None
    json_path: str | None = None
    json_validator: str | None = None
    sql_type: str | None = None
    nullable: bool = True
    allowed: tuple[str, ...] = ()

    @property
    def field_id(self) -> str:
        return f"{self.scope}.{self.name}"

    @property
    def table(self) -> str:
        return SCOPE_TABLES[self.scope]

    @property
    def carrier_ref(self) -> str:
        target = self.column if self.carrier == "column" else self.json_path
        return f"{self.table}.{target}"

    def to_row(self) -> dict[str, Any]:
        return {
            "field_id": self.field_id,
            "field": self.name,
            "group": self.group,
            "scope": self.scope,
            "carrier": self.carrier,
            "carrier_ref": self.carrier_ref,
            "type": self.kind,
            "nullable": self.nullable,
            "allowed": list(self.allowed),
            "validator": self.validator,
            "json_validator": self.json_validator,
            "write_point": self.write_point,
            "test": self.test,
        }


def _col(
    name: str,
    group: str,
    scope: str,
    column: str,
    kind: str,
    validator: str,
    write_point: str,
    test: str,
    *,
    sql_type: str = "TEXT",
    nullable: bool = True,
    allowed: tuple[str, ...] = (),
) -> FieldSpec:
    return FieldSpec(
        name=name,
        group=group,
        scope=scope,
        carrier="column",
        kind=kind,
        validator=validator,
        write_point=write_point,
        test=test,
        column=column,
        sql_type=sql_type,
        nullable=nullable,
        allowed=allowed,
    )


def _json(
    name: str,
    group: str,
    scope: str,
    json_path: str,
    kind: str,
    validator: str,
    write_point: str,
    test: str,
    *,
    json_validator: str | None = None,
    nullable: bool = True,
    allowed: tuple[str, ...] = (),
) -> FieldSpec:
    return FieldSpec(
        name=name,
        group=group,
        scope=scope,
        carrier="json",
        kind=kind,
        validator=validator,
        write_point=write_point,
        test=test,
        json_path=json_path,
        json_validator=json_validator,
        nullable=nullable,
        allowed=allowed,
    )


# ---------------------------------------------------------------------------
# structural validators for JSON carriers
# ---------------------------------------------------------------------------


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise AuditFieldError(f"{name} must be a JSON object")
    return value


def _require(data: Mapping[str, Any], key: str, name: str) -> Any:
    if key not in data:
        raise AuditFieldError(f"{name} is missing required key {key!r}")
    return data[key]


def _optional_str(value: Any, name: str) -> None:
    if value is not None and not isinstance(value, str):
        raise AuditFieldError(f"{name} must be a string or null")


def _optional_nonneg_int(value: Any, name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AuditFieldError(f"{name} must be a non-negative integer or null")


def _optional_bool(value: Any, name: str) -> None:
    if value is not None and not isinstance(value, bool):
        raise AuditFieldError(f"{name} must be a boolean or null")


def validate_decoding(value: Any) -> Mapping[str, Any]:
    data = _mapping(value, "decoding")
    for key in ("temperature", "top_p", "max_tokens", "prompt_reserve", "unit_token_cap"):
        _require(data, key, "decoding")
    temperature = data["temperature"]
    top_p = data["top_p"]
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise AuditFieldError("decoding.temperature must be numeric")
    if not 0.0 <= float(temperature) <= 2.0:
        raise AuditFieldError("decoding.temperature must be within [0, 2]")
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
        raise AuditFieldError("decoding.top_p must be numeric")
    if not 0.0 < float(top_p) <= 1.0:
        raise AuditFieldError("decoding.top_p must be within (0, 1]")
    for key in ("max_tokens", "prompt_reserve", "unit_token_cap"):
        raw = data[key]
        if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
            raise AuditFieldError(f"decoding.{key} must be a positive integer")
    return data


def validate_lean(value: Any) -> Mapping[str, Any]:
    data = _mapping(value, "lean")
    for key in ("ok", "timed_out", "duration_sec", "diagnostics", "stdout", "stderr"):
        _require(data, key, "lean")
    if not isinstance(data["ok"], bool):
        raise AuditFieldError("lean.ok must be a boolean")
    if not isinstance(data["timed_out"], bool):
        raise AuditFieldError("lean.timed_out must be a boolean")
    duration = data["duration_sec"]
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration < 0:
        raise AuditFieldError("lean.duration_sec must be a non-negative number")
    # full multi-line diagnostics must survive as text, not be summarised away
    if not isinstance(data["stdout"], str) or not isinstance(data["stderr"], str):
        raise AuditFieldError("lean.stdout / lean.stderr must be strings")
    diagnostics = data["diagnostics"]
    if not isinstance(diagnostics, list):
        raise AuditFieldError("lean.diagnostics must be a list")
    for item in diagnostics:
        entry = _mapping(item, "lean.diagnostics[]")
        for position in ("line", "column"):
            if position in entry:
                raw = entry[position]
                if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
                    raise AuditFieldError(
                        f"lean.diagnostics[].{position} must be an integer >= 1"
                    )
        if "file" in entry:
            _optional_str(entry["file"], "lean.diagnostics[].file")
        if "message" in entry:
            if not isinstance(entry["message"], str):
                raise AuditFieldError("lean.diagnostics[].message must be a string")
    _optional_nonneg_int(data.get("returncode"), "lean.returncode")
    _optional_str(data.get("rejected_reason"), "lean.rejected_reason")
    return data


def validate_diagnosis(value: Any) -> Mapping[str, Any]:
    data = _mapping(value, "diagnosis")
    if "status" not in data:
        raise AuditFieldError("diagnosis is missing required key 'status'")
    # ``ArmDiagnosis.status`` is null on the normal path and carries
    # ``strategy_not_executable`` only when no strategy could be executed.
    _optional_str(data.get("status"), "diagnosis.status")
    _optional_str(data.get("reason_code"), "diagnosis.reason_code")
    _optional_str(data.get("ir_node_id"), "diagnosis.ir_node_id")
    _optional_str(data.get("strategy"), "diagnosis.strategy")
    _optional_str(data.get("candidate_source"), "diagnosis.candidate_source")
    _optional_bool(data.get("random_collision"), "diagnosis.random_collision")
    _optional_bool(data.get("opportunity"), "diagnosis.opportunity")
    sample = data.get("c2r_sample")
    if sample is not None:
        sample_map = _mapping(sample, "diagnosis.c2r_sample")
        if "node_pool" in sample_map and not isinstance(sample_map["node_pool"], list):
            raise AuditFieldError("diagnosis.c2r_sample.node_pool must be a list")
        _optional_nonneg_int(
            sample_map.get("node_pool_size"), "diagnosis.c2r_sample.node_pool_size"
        )
        if "joint_pair_pool" in sample_map:
            pool = sample_map["joint_pair_pool"]
            if not isinstance(pool, list):
                raise AuditFieldError(
                    "diagnosis.c2r_sample.joint_pair_pool must be a list"
                )
            for pair in pool:
                pair_map = _mapping(pair, "diagnosis.c2r_sample.joint_pair_pool[]")
                if "reason_code" not in pair_map or "strategy" not in pair_map:
                    raise AuditFieldError(
                        "joint_pair_pool entries require reason_code and strategy"
                    )
        _optional_nonneg_int(
            sample_map.get("joint_pair_pool_size"),
            "diagnosis.c2r_sample.joint_pair_pool_size",
        )
    return data


def validate_critic(value: Any) -> Mapping[str, Any]:
    data = _mapping(value, "critic")
    _optional_bool(data.get("semantic_equivalent"), "critic.semantic_equivalent")
    confidence = data.get("confidence")
    if confidence is not None:
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise AuditFieldError("critic.confidence must be numeric or null")
        if not 0.0 <= float(confidence) <= 1.0:
            raise AuditFieldError("critic.confidence must be within [0, 1]")
    _optional_bool(data.get("audit_only"), "critic.audit_only")
    _optional_str(
        data.get("calibration_manifest_sha256"), "critic.calibration_manifest_sha256"
    )
    verdict = data.get("verdict")
    _optional_str(verdict, "critic.verdict")
    return data


def validate_rollback(value: Any) -> Sequence[Mapping[str, Any]]:
    if not isinstance(value, list):
        raise AuditFieldError("rollback must be a list of rollback events")
    for item in value:
        entry = _mapping(item, "rollback[]")
        for key in ("seq", "node_id", "strategy", "before_status", "after_status"):
            _require(entry, key, "rollback[]")
        if isinstance(entry["seq"], bool) or not isinstance(entry["seq"], int):
            raise AuditFieldError("rollback[].seq must be an integer")
        if entry["strategy"] not in {"A", "B", "C"}:
            raise AuditFieldError("rollback[].strategy must be A, B or C")
        for key in ("node_id", "before_status", "after_status"):
            if not isinstance(entry[key], str) or not entry[key]:
                raise AuditFieldError(f"rollback[].{key} must be a non-empty string")
        if "children_added" in entry and not isinstance(entry["children_added"], list):
            raise AuditFieldError("rollback[].children_added must be a list")
    return value


def validate_error(value: Any) -> Mapping[str, Any]:
    data = _mapping(value, "error")
    kind = _require(data, "kind", "error")
    if not isinstance(kind, str) or not kind:
        raise AuditFieldError("error.kind must be a non-empty string")
    message = _require(data, "message", "error")
    if not isinstance(message, str):
        raise AuditFieldError("error.message must be a string")
    _optional_str(data.get("finish_reason"), "error.finish_reason")
    _optional_bool(data.get("redacted"), "error.redacted")
    return data


def validate_source(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise AuditFieldError("source must be a non-empty string")
    return value


def validate_audit(value: Any) -> Mapping[str, Any]:
    data = _mapping(value, "audit")
    for key in ("dual_annotation", "cohen_kappa", "guessed_arm_code"):
        _require(data, key, "audit")
    annotations = data["dual_annotation"]
    if not isinstance(annotations, list) or len(annotations) < 2:
        raise AuditFieldError("audit.dual_annotation needs at least two annotators")
    for item in annotations:
        entry = _mapping(item, "audit.dual_annotation[]")
        for key in ("annotator", "verdict"):
            _require(entry, key, "audit.dual_annotation[]")
        if not isinstance(entry["annotator"], str) or not entry["annotator"]:
            raise AuditFieldError("audit.dual_annotation[].annotator must be a string")
    kappa = data["cohen_kappa"]
    if isinstance(kappa, bool) or not isinstance(kappa, (int, float)):
        raise AuditFieldError("audit.cohen_kappa must be numeric")
    if not -1.0 <= float(kappa) <= 1.0:
        raise AuditFieldError("audit.cohen_kappa must be within [-1, 1]")
    if not isinstance(data["guessed_arm_code"], Mapping):
        raise AuditFieldError("audit.guessed_arm_code must be a mapping")
    adjudication = data.get("adjudication")
    if adjudication is not None:
        entry = _mapping(adjudication, "audit.adjudication")
        for key in ("adjudicator", "verdict"):
            _require(entry, key, "audit.adjudication")
    final_decision = data.get("final_decision")
    if final_decision is not None and not isinstance(final_decision, Mapping):
        raise AuditFieldError("audit.final_decision must be a mapping or null")
    per_arm = data.get("per_arm_rates")
    if per_arm is not None and not isinstance(per_arm, Mapping):
        raise AuditFieldError("audit.per_arm_rates must be a mapping or null")
    return data


JSON_VALIDATORS = {
    "decoding": validate_decoding,
    "lean": validate_lean,
    "diagnosis": validate_diagnosis,
    "critic": validate_critic,
    "rollback": validate_rollback,
    "error": validate_error,
    "source": validate_source,
    "audit": validate_audit,
}


# ---------------------------------------------------------------------------
# the registry
# ---------------------------------------------------------------------------

_W = "ResultStore.{method}"
_T = "test_audit_schema_fields"

FIELDS: tuple[FieldSpec, ...] = (
    # -- identity / run ---------------------------------------------------
    _col("run_id", "identity", "run", "run_id", "text",
         "non-empty string, primary key of runs", _W.format(method="create_run"), _T,
         sql_type="TEXT", nullable=False),
    _col("experiment_id", "identity", "run", "experiment_id", "enum",
         "one of the frozen experiment ids", _W.format(method="create_run"), _T,
         sql_type="TEXT", nullable=False,
         allowed=(EXPERIMENT_ID, LEGACY_EXPERIMENT_ID)),
    _col("config_sha256", "identity", "run", "config_sha256", "sha256",
         "64 lowercase hex chars over canonical config JSON",
         _W.format(method="create_run"), _T, sql_type="TEXT", nullable=False),
    _col("dataset_sha256", "identity", "run", "dataset_sha256", "sha256",
         "64 lowercase hex chars", _W.format(method="create_run"), _T,
         sql_type="TEXT", nullable=False),
    _col("model", "model", "run", "model", "text",
         "reported model version string", _W.format(method="set_run_audit_fields"), _T),
    _col("prompt_sha256", "model", "run", "prompt_hash", "sha256",
         "64 lowercase hex chars over the rendered prompt template",
         _W.format(method="set_run_audit_fields"), _T),
    _col("seed", "repeat", "run", "seed", "int",
         "non-negative integer", _W.format(method="create_run"), _T, sql_type="INTEGER"),
    _col("analysis_plan_sha256", "identity", "run", "analysis_plan_sha256", "sha256",
         "64 lowercase hex chars over the frozen analysis plan",
         _W.format(method="set_run_audit_fields"), _T),
    _col("endpoint", "model", "run", "endpoint", "text",
         "endpoint base URL recorded verbatim", _W.format(method="set_run_audit_fields"), _T),
    _col("template_version", "model", "run", "template_version", "text",
         "frozen prompt-template version tag", _W.format(method="set_run_audit_fields"), _T),
    _col("input_visibility_manifest_sha256", "data", "run",
         "input_visibility_manifest_sha256", "sha256",
         "64 lowercase hex chars over the visibility manifest",
         _W.format(method="set_run_audit_fields"), _T),
    _json("decoding", "model", "run", "decoding_json", "json",
          "temperature/top_p/max_tokens/prompt_reserve/unit_token_cap required",
          _W.format(method="set_run_audit_fields"), _T,
          json_validator="decoding", nullable=False),
    # -- data / repeat / analysis (unit) ----------------------------------
    _col("task_id", "data", "unit", "task_id", "text",
         "non-empty dataset task id", _W.format(method="register_unit"), _T,
         nullable=False),
    _col("arm_spec_id", "identity", "unit", "arm_spec_id", "enum",
         "one of FIVE_ARM_NAMES", _W.format(method="register_unit"), _T,
         nullable=False, allowed=tuple(FIVE_ARM_NAMES)),
    _col("blinded_arm_code", "identity", "unit", "blinded_arm_code", "text",
         "X1..X5 sealed code; never the arm name", _W.format(method="register_unit"), _T,
         nullable=False),
    _col("repeat", "repeat", "unit", "repeat", "int",
         "integer >= 0", _W.format(method="register_unit"), _T,
         sql_type="INTEGER", nullable=False),
    _col("group_id", "data", "unit", "group_id", "text",
         "dataset group id", _W.format(method="register_unit"), _T),
    _col("stratum", "data", "unit", "stratum", "text",
         "repair_opportunity | ceiling", _W.format(method="register_unit"), _T),
    _json("source", "data", "unit", "payload_json.source", "text",
          "non-empty string naming the dataset source",
          _W.format(method="register_unit"), _T, json_validator="source"),
    _col("selection_probability", "data", "unit", "selection_probability", "real01",
         "float in [0, 1] or null when selection is exhaustive",
         _W.format(method="set_unit_audit_fields"), _T, sql_type="REAL"),
    _col("input_visibility_manifest_sha256", "data", "unit",
         "input_visibility_manifest_sha256", "sha256",
         "per-unit override; falls back to the run-level manifest",
         _W.format(method="set_unit_audit_fields"), _T),
    _col("pair_id", "repeat", "unit", "pair_id", "text",
         "paired-analysis group key shared by the two arms",
         _W.format(method="set_unit_audit_fields"), _T),
    _col("pair_missing", "repeat", "unit", "pair_missing", "bool_int",
         "1 when the counterpart unit of pair_id is absent",
         _W.format(method="set_unit_audit_fields"), _T, sql_type="INTEGER"),
    # -- status (unit) ----------------------------------------------------
    _col("strategy_not_executable", "status", "unit", "strategy_not_executable", "bool_int",
         "1 when the diagnosis reported no executable strategy (SOFT-P0I-1)",
         _W.format(method="set_unit_audit_fields"), _T, sql_type="INTEGER"),
    _col("calibration_manifest_sha256", "status", "unit",
         "calibration_manifest_sha256", "sha256",
         "64 lowercase hex chars over the critic calibration manifest",
         _W.format(method="set_unit_audit_fields"), _T),
    _col("terminal_candidate_sha256", "result", "unit", "terminal_candidate_sha256",
         "sha256",
         "sha256 of the terminal candidate source (even when invalid)",
         _W.format(method="set_unit_audit_fields"), _T),
    _col("first_pass_success", "result", "unit", "first_pass_success", "bool_int",
         "1 when attempt 1 was valid", _W.format(method="finalize_unit"), _T,
         sql_type="INTEGER"),
    _col("pass_at_3", "result", "unit", "pass_at_3", "bool_int",
         "1 when any of the first 3 attempts was valid", _W.format(method="finalize_unit"), _T,
         sql_type="INTEGER"),
    _col("ever_valid_across_repeats", "result", "unit", "ever_valid_across_repeats",
         "bool_int", "1 when any repeat of the task produced a valid unit",
         _W.format(method="finalize_unit"), _T, sql_type="INTEGER"),
    _col("terminal_success", "result", "unit", "terminal_success", "bool_int",
         "1 when the terminal candidate is valid", _W.format(method="finalize_unit"), _T,
         sql_type="INTEGER"),
    _col("terminal_missed_valid", "result", "unit", "terminal_missed_valid", "bool_int",
         "1 when pass_at_3=1 but the terminal candidate is invalid",
         _W.format(method="finalize_unit"), _T, sql_type="INTEGER"),
    # -- opportunity / activation counters (unit) -------------------------
    _col("opportunity_eligible", "opportunity", "unit", "opportunity_eligible", "int",
         "non-negative count of eligible repair attempts",
         _W.format(method="set_unit_audit_fields"), _T, sql_type="INTEGER"),
    _col("opportunity_node", "opportunity", "unit", "opportunity_node", "int",
         "non-negative node_opportunity_probe counter",
         _W.format(method="set_unit_audit_fields"), _T, sql_type="INTEGER"),
    _col("opportunity_strategy", "opportunity", "unit", "opportunity_strategy", "int",
         "non-negative strategy_opportunity counter",
         _W.format(method="set_unit_audit_fields"), _T, sql_type="INTEGER"),
    _col("activation_structured_diagnosis", "opportunity", "unit",
         "activation_structured_diagnosis", "int",
         "non-negative structured-diagnosis activation counter",
         _W.format(method="set_unit_audit_fields"), _T, sql_type="INTEGER"),
    _col("activation_a", "opportunity", "unit", "activation_a", "int",
         "non-negative strategy-A activation counter",
         _W.format(method="set_unit_audit_fields"), _T, sql_type="INTEGER"),
    _col("activation_b", "opportunity", "unit", "activation_b", "int",
         "non-negative strategy-B activation counter",
         _W.format(method="set_unit_audit_fields"), _T, sql_type="INTEGER"),
    _col("activation_c", "opportunity", "unit", "activation_c", "int",
         "non-negative strategy-C activation counter",
         _W.format(method="set_unit_audit_fields"), _T, sql_type="INTEGER"),
    _json("audit", "audit", "unit", "audit_json", "json",
          "dual_annotation + cohen_kappa + guessed_arm_code required when present; "
          "adjudication/final_decision/per_arm_rates optional",
          _W.format(method="record_unit_audit"), _T,
          json_validator="audit"),
    _json("failure", "failure", "unit", "error_json", "json",
          "kind + message required; finish_reason/redacted optional",
          _W.format(method="finalize_unit"), _T, json_validator="error"),
    # -- per attempt ------------------------------------------------------
    _col("attempt", "repeat", "attempt", "attempt", "int",
         "integer >= 1", _W.format(method="record_unit_attempt"), _T,
         sql_type="INTEGER", nullable=False),
    _col("candidate_sha256", "repeat", "attempt", "candidate_sha256", "sha256",
         "64 lowercase hex chars over the candidate source",
         _W.format(method="record_unit_attempt"), _T),
    _col("prompt_sha256", "model", "attempt", "prompt_sha256", "sha256",
         "64 lowercase hex chars over the exact prompt sent",
         _W.format(method="record_unit_attempt"), _T),
    _col("generation_state", "status", "attempt", "generation_state", "enum",
         "completed | empty_response | truncated | provider_error | not_attempted",
         _W.format(method="record_unit_attempt"), _T, sql_type="TEXT",
         allowed=GENERATION_STATES),
    _col("extraction_state", "status", "attempt", "extraction_state", "enum",
         "ast | lexical | not_attempted", _W.format(method="record_unit_attempt"), _T,
         sql_type="TEXT", allowed=EXTRACTION_STATES),
    _col("verification_class", "status", "attempt", "verification_class", "enum",
         "kernel_accepted | kernel_rejected | statement_blocked | not_run",
         _W.format(method="record_unit_attempt"), _T, sql_type="TEXT",
         allowed=VERIFICATION_CLASSES),
    _col("truncation_attribution", "status", "attempt", "truncation_attribution", "enum",
         "generation_truncated | none (null when the provider stays silent)",
         _W.format(method="record_unit_attempt"), _T, sql_type="TEXT",
         allowed=TRUNCATION_ATTRIBUTIONS),
    _col("finish_reason", "status", "attempt", "finish_reason", "text",
         "provider finish_reason verbatim", _W.format(method="record_unit_attempt"), _T),
    _col("prompt_tokens", "token", "attempt", "prompt_tokens", "int",
         "non-negative integer; null when the provider reports no usage",
         _W.format(method="record_unit_attempt"), _T, sql_type="INTEGER"),
    _col("completion_tokens", "token", "attempt", "completion_tokens", "int",
         "non-negative integer; null when the provider reports no usage",
         _W.format(method="record_unit_attempt"), _T, sql_type="INTEGER"),
    _col("cached_tokens", "token", "attempt", "cached_tokens", "int",
         "non-negative integer; null when not reported",
         _W.format(method="record_unit_attempt"), _T, sql_type="INTEGER"),
    _col("reasoning_tokens", "token", "attempt", "reasoning_tokens", "int",
         "non-negative integer; null when not reported",
         _W.format(method="record_unit_attempt"), _T, sql_type="INTEGER"),
    _col("diag_block_tokens", "token", "attempt", "diag_block_tokens", "int",
         "frozen-tokenizer count of the structured diagnostic block",
         _W.format(method="record_unit_attempt"), _T, sql_type="INTEGER"),
    _col("total_prompt_tokens", "token", "attempt", "total_prompt_tokens", "int",
         "prompt_tokens + diag_block_tokens when both are known",
         _W.format(method="record_unit_attempt"), _T, sql_type="INTEGER"),
    _col("batch_reserved_tokens", "token", "attempt", "batch_reserved_tokens", "int",
         "per-attempt reservation = prompt_reserve + max_tokens",
         _W.format(method="record_unit_attempt"), _T, sql_type="INTEGER"),
    _col("batch_settled_tokens", "token", "attempt", "batch_settled_tokens", "int",
         "actual prompt + completion charged to this attempt",
         _W.format(method="record_unit_attempt"), _T, sql_type="INTEGER"),
    _col("formal_statement_sha256", "formal", "attempt", "formal_statement_sha256",
         "sha256", "64 lowercase hex chars over the frozen formal statement",
         _W.format(method="record_unit_attempt"), _T),
    _col("candidate_statement_ast_sha256", "formal", "attempt",
         "candidate_statement_ast_sha256", "sha256",
         "canonical AST digest; null when no frozen AST extractor ran",
         _W.format(method="record_unit_attempt"), _T),
    _col("statement_equivalent", "formal", "attempt", "statement_equivalent", "bool_int",
         "1/0 deterministic verdict; null when undetermined",
         _W.format(method="record_unit_attempt"), _T, sql_type="INTEGER"),
    _col("proof_kernel_accepted", "formal", "attempt", "proof_kernel_accepted",
         "bool_int", "1 when the Lean kernel accepted the candidate",
         _W.format(method="record_unit_attempt"), _T, sql_type="INTEGER"),
    _json("lean", "lean", "attempt", "lean_json", "json",
          "ok/timed_out/duration_sec/diagnostics/stdout/stderr/returncode required",
          _W.format(method="record_unit_attempt"), _T, json_validator="lean"),
    _json("diagnosis", "diagnosis", "attempt", "diagnosis_json", "json",
          "status key required (null on the normal path, "
          "'strategy_not_executable' otherwise); other keys typed",
          _W.format(method="record_unit_attempt"), _T, json_validator="diagnosis"),
    _json("critic", "critic", "attempt", "critic_json", "json",
          "semantic_equivalent/confidence/audit_only/calibration_manifest_sha256 typed",
          _W.format(method="record_unit_attempt"), _T, json_validator="critic"),
    _json("rollback", "rollback", "attempt", "rollback_json", "json",
          "list of events; seq/node_id/strategy/before_status/after_status required",
          _W.format(method="record_unit_attempt"), _T, json_validator="rollback"),
    _json("failure", "failure", "attempt", "error_json", "json",
          "kind + message required; finish_reason/redacted optional",
          _W.format(method="record_unit_attempt"), _T, json_validator="error"),
    # -- diagnosis sub-paths (explicitly typed inside diagnosis_json) -----
    _json("diagnosis_reason", "diagnosis", "attempt",
          "diagnosis_json.reason_code", "text",
          "wire-level reason code string", _W.format(method="record_unit_attempt"), _T),
    _json("diagnosis_node", "diagnosis", "attempt",
          "diagnosis_json.ir_node_id", "text",
          "stable IR node id", _W.format(method="record_unit_attempt"), _T),
    _json("diagnosis_strategy", "diagnosis", "attempt",
          "diagnosis_json.strategy", "enum", "A | B | C",
          _W.format(method="record_unit_attempt"), _T, allowed=("A", "B", "C")),
    _json("diagnosis_candidate_pool", "diagnosis", "attempt",
          "diagnosis_json.c2r_sample.node_pool", "json",
          "list of node ids in the legal candidate pool",
          _W.format(method="record_unit_attempt"), _T),
    _json("diagnosis_pool_size", "diagnosis", "attempt",
          "diagnosis_json.c2r_sample.node_pool_size", "int",
          "non-negative integer", _W.format(method="record_unit_attempt"), _T),
    _json("diagnosis_legal_joint_pair_pool", "diagnosis", "attempt",
          "diagnosis_json.c2r_sample.joint_pair_pool", "json",
          "list of {reason_code, strategy} pairs",
          _W.format(method="record_unit_attempt"), _T),
    _json("diagnosis_opportunity", "diagnosis", "attempt",
          "diagnosis_json.opportunity", "bool_int",
          "1 when at least one repair strategy was executable",
          _W.format(method="record_unit_attempt"), _T),
    _json("diagnosis_random_collision", "diagnosis", "attempt",
          "diagnosis_json.random_collision", "bool_int",
          "1 when the C2R sample reported a random collision",
          _W.format(method="record_unit_attempt"), _T),
)


_INDEX = {spec.field_id: spec for spec in FIELDS}


def field_ids() -> tuple[str, ...]:
    return tuple(spec.field_id for spec in FIELDS)


def get_field(scope: str, name: str) -> FieldSpec:
    try:
        return _INDEX[f"{scope}.{name}"]
    except KeyError as exc:
        raise AuditFieldError(f"unknown §8.3 field: {scope}.{name}") from exc


def column_check(spec: FieldSpec) -> str | None:
    """SQL CHECK fragment for a newly added column."""

    if spec.carrier != "column" or spec.sql_type is None:
        return None
    column = spec.column
    if spec.kind == "bool_int":
        return f"CHECK ({column} IS NULL OR {column} IN (0,1))"
    if spec.kind == "real01":
        return f"CHECK ({column} IS NULL OR ({column} >= 0.0 AND {column} <= 1.0))"
    if spec.kind == "int":
        return f"CHECK ({column} IS NULL OR {column} >= 0)"
    if spec.kind == "sha256":
        return (
            f"CHECK ({column} IS NULL OR (length({column}) = 64 "
            f"AND {column} NOT GLOB '*[^0-9a-f]*'))"
        )
    if spec.kind == "enum" and spec.allowed:
        values = ", ".join(f"'{value}'" for value in spec.allowed)
        return f"CHECK ({column} IS NULL OR {column} IN ({values}))"
    return None


def validate_value(spec: FieldSpec, value: Any) -> Any:
    name = spec.field_id
    if value is None:
        if not spec.nullable:
            raise AuditFieldError(f"{name} is not nullable")
        return None
    if spec.kind == "json":
        validator = JSON_VALIDATORS.get(spec.json_validator or "")
        if validator is None:
            raise AuditFieldError(f"{name} has no JSON validator registered")
        return validator(value)
    if spec.kind == "text":
        if not isinstance(value, str) or not value:
            raise AuditFieldError(f"{name} must be a non-empty string")
        return value
    if spec.kind == "sha256":
        if not isinstance(value, str) or not _SHA256_RE.match(value):
            raise AuditFieldError(f"{name} must be 64 lowercase hex characters")
        return value
    if spec.kind == "int":
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise AuditFieldError(f"{name} must be a non-negative integer")
        return value
    if spec.kind == "bool_int":
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int) and value in (0, 1):
            return value
        raise AuditFieldError(f"{name} must be 0, 1 or a boolean")
    if spec.kind == "real01":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AuditFieldError(f"{name} must be numeric")
        if not 0.0 <= float(value) <= 1.0:
            raise AuditFieldError(f"{name} must be within [0, 1]")
        return float(value)
    if spec.kind == "enum":
        if value not in spec.allowed:
            raise AuditFieldError(
                f"{name} must be one of {spec.allowed}, got {value!r}"
            )
        return value
    raise AuditFieldError(f"{name} has unsupported kind {spec.kind!r}")


def validate_fields(scope: str, values: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a write payload for one scope and drop ``None`` placeholders.

    Unknown keys are rejected: a typo must not silently persist into a
    free-form column while the coverage report still claims closure.
    """

    validated: dict[str, Any] = {}
    for name, value in values.items():
        spec = get_field(scope, name)
        if spec.carrier != "column" and spec.json_path is None:
            raise AuditFieldError(f"{spec.field_id} has no writable carrier")
        validated[name] = validate_value(spec, value)
    return validated


def resolve_json_path(document: Any, path: str) -> tuple[bool, Any]:
    """Walk a dotted path inside an already-decoded JSON document."""

    current = document
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return False, None
        current = current[part]
    return True, current


def coverage_report() -> dict[str, Any]:
    """Static report: which §8.3 field is carried how, and by which test."""

    by_carrier: dict[str, int] = {"column": 0, "json": 0}
    by_scope: dict[str, int] = {"run": 0, "unit": 0, "attempt": 0}
    by_group: dict[str, int] = {}
    for spec in FIELDS:
        by_carrier[spec.carrier] += 1
        by_scope[spec.scope] += 1
        by_group[spec.group] = by_group.get(spec.group, 0) + 1
    return {
        "section": "8.3",
        "field_count": len(FIELDS),
        "by_carrier": by_carrier,
        "by_scope": by_scope,
        "by_group": dict(sorted(by_group.items())),
        "nullable_count": sum(1 for spec in FIELDS if spec.nullable),
        "required_count": sum(1 for spec in FIELDS if not spec.nullable),
        "fields": [spec.to_row() for spec in FIELDS],
    }


def assert_schema_columns(connection: Any) -> None:
    """Fail loudly when the registry and the live schema drifted apart."""

    existing: dict[str, set[str]] = {}
    for table in SCOPE_TABLES.values():
        rows = connection.execute(f"PRAGMA table_info({table})").fetchall()
        existing[table] = {row[1] if not isinstance(row, Mapping) else row["name"]
                           for row in rows}
    missing = [
        spec.carrier_ref
        for spec in FIELDS
        if spec.carrier == "column" and spec.column not in existing[spec.table]
    ]
    missing.extend(
        f"{table}.{column}"
        for table, column, _spec in iter_json_containers()
        if column not in existing[table]
    )
    if missing:
        raise AuditFieldError(f"schema is missing §8.3 columns: {sorted(missing)}")


def to_markdown(report: Mapping[str, Any]) -> str:
    """Render the coverage report as the evidence-document table."""

    lines = [
        "# §8.3 字段覆盖报告",
        "",
        f"- 字段总数：**{report['field_count']}**（列载体 {report['by_carrier']['column']} / "
        f"校验 JSON 载体 {report['by_carrier']['json']}）",
        f"- 必填 {report['required_count']} / 可空 {report['nullable_count']}",
        f"- 按作用域：run {report['by_scope']['run']} / unit {report['by_scope']['unit']} / "
        f"attempt {report['by_scope']['attempt']}",
        "",
        "| 字段 | 组 | 作用域 | 载体 | 载体地址 | 类型 | 可空 | 校验规则 | 写入点 | 测试 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["fields"]:
        lines.append(
            "| `{field}` | {group} | {scope} | {carrier} | `{carrier_ref}` | {type} | {nullable} | "
            "{validator} | `{write_point}` | `{test}` |".format(
                field=row["field"],
                group=row["group"],
                scope=row["scope"],
                carrier=row["carrier"],
                carrier_ref=row["carrier_ref"],
                type=row["type"],
                nullable="是" if row["nullable"] else "否",
                validator=row["validator"].replace("|", "\\|"),
                write_point=row["write_point"],
                test=row["test"],
            )
        )
    lines.append("")
    return "\n".join(lines)


def iter_column_specs() -> Iterable[FieldSpec]:
    for spec in FIELDS:
        if spec.carrier == "column":
            yield spec


def iter_json_containers() -> tuple[tuple[str, str, FieldSpec], ...]:
    """Container columns that must exist for JSON carriers, de-duplicated.

    Sub-path fields (``diagnosis_json.reason_code``) share the container of
    their parent, so the container set is keyed by ``(table, column)``.
    """

    seen: dict[tuple[str, str], FieldSpec] = {}
    for spec in FIELDS:
        if spec.carrier != "json" or not spec.json_path:
            continue
        head = spec.json_path.split(".", 1)[0]
        seen.setdefault((spec.table, head), spec)
    return tuple((table, column, spec) for (table, column), spec in seen.items())
