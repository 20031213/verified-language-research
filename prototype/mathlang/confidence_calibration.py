"""Offline calibration for semantic-review confidence.

This module does not call a model. It consumes reviewer outputs paired with
independent gold labels and produces a frozen calibration manifest. The
manifest is deliberately separate from the frozen MATHLANG-MECH-V1.4.2
protocol: until ``ready_to_enable`` is true, semantic-review confidence stays
an audit-only field and must not gate acceptance or rollback.

Calibration contract
--------------------
* Target: the semantic reviewer's self-reported ``confidence`` for the binary
  event ``gold_equivalent == true``.
* Unit: one informal-statement / Lean-candidate pair. All candidates derived
  from the same informal statement share a ``group_id``.
* Splits: ``calibration`` fits temperature and threshold; ``validation`` is
  touched only once for the final gate. A group may not cross splits.
* Gold: constructed labels or independently adjudicated human labels. Every
  sample must be Lean-verified so the task isolates semantic fidelity rather
  than formal compile failure.
* Reproducibility: reviewer model, prompt hash, dataset hash, module hash,
  temperature, threshold, and split sizes are written to the manifest.
* Gate: the v1.4.2 accuracy/sensitivity/specificity thresholds are evaluated
  on validation. ``ready_to_enable`` additionally requires a bootstrap AUC
  lower bound above 0.5 and better Brier score than a constant predictor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

CONTRACT_VERSION = "mathlang-confidence-calibration-v1"
MODULE_VERSION = "1.0.0"
BOOTSTRAP_SEED = 20261129
BOOTSTRAP_RESAMPLES = 2000
MIN_RECOMMENDED_CALIBRATION = 100
MIN_RECOMMENDED_VALIDATION = 50

_PROTOCOL_ACCURACY_MIN = 0.85
_PROTOCOL_SENSITIVITY_MIN = 0.80
_PROTOCOL_SPECIFICITY_MIN = 0.80
_ECE_BINS = 10


class CalibrationError(ValueError):
    """Raised when calibration data or a frozen manifest is invalid."""


@dataclass(frozen=True)
class CalibrationRecord:
    sample_id: str
    group_id: str
    split: str
    gold_equivalent: bool
    raw_confidence: float
    raw_decision: bool
    reviewer_model: str
    prompt_sha256: str
    informal_sha256: str
    candidate_sha256: str
    gold_source: str
    error_type: str | None
    lean_verified: bool
    annotator_agreement: bool | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "CalibrationRecord":
        if not isinstance(value, dict):
            raise CalibrationError("each calibration record must be a JSON object")

        required = {
            "sample_id",
            "group_id",
            "split",
            "gold_equivalent",
            "raw_confidence",
            "raw_decision",
            "reviewer_model",
            "prompt_sha256",
            "informal_sha256",
            "candidate_sha256",
            "gold_source",
            "error_type",
            "lean_verified",
        }
        missing = sorted(required.difference(value))
        if missing:
            raise CalibrationError(f"record is missing fields: {', '.join(missing)}")

        sample_id = _nonempty_string(value["sample_id"], "sample_id")
        group_id = _nonempty_string(value["group_id"], "group_id")
        split = value["split"]
        if split not in {"calibration", "validation"}:
            raise CalibrationError("split must be 'calibration' or 'validation'")

        gold_equivalent = _strict_bool(value["gold_equivalent"], "gold_equivalent")
        raw_decision = _strict_bool(value["raw_decision"], "raw_decision")
        lean_verified = _strict_bool(value["lean_verified"], "lean_verified")
        if not lean_verified:
            raise CalibrationError(
                f"{sample_id}: calibration samples must be Lean-verified"
            )

        raw_confidence = _unit_float(value["raw_confidence"], "raw_confidence")
        reviewer_model = _nonempty_string(value["reviewer_model"], "reviewer_model")
        prompt_sha256 = _sha256(value["prompt_sha256"], "prompt_sha256")
        informal_sha256 = _sha256(value["informal_sha256"], "informal_sha256")
        candidate_sha256 = _sha256(value["candidate_sha256"], "candidate_sha256")
        gold_source = value["gold_source"]
        if gold_source not in {"constructed", "human_adjudicated"}:
            raise CalibrationError(
                "gold_source must be 'constructed' or 'human_adjudicated'"
            )

        error_type = value["error_type"]
        if error_type is not None:
            error_type = _nonempty_string(error_type, "error_type")
        if not gold_equivalent and not error_type:
            raise CalibrationError(
                f"{sample_id}: non-equivalent gold samples require error_type"
            )

        agreement = value.get("annotator_agreement")
        if agreement is not None:
            agreement = _strict_bool(agreement, "annotator_agreement")

        return cls(
            sample_id=sample_id,
            group_id=group_id,
            split=split,
            gold_equivalent=gold_equivalent,
            raw_confidence=raw_confidence,
            raw_decision=raw_decision,
            reviewer_model=reviewer_model,
            prompt_sha256=prompt_sha256,
            informal_sha256=informal_sha256,
            candidate_sha256=candidate_sha256,
            gold_source=gold_source,
            error_type=error_type,
            lean_verified=lean_verified,
            annotator_agreement=agreement,
        )


@dataclass(frozen=True)
class DatasetValidation:
    records: tuple[CalibrationRecord, ...]
    dataset_sha256: str
    reviewer_model: str
    prompt_sha256: str
    calibration_count: int
    validation_count: int
    calibration_groups: int
    validation_groups: int
    warnings: tuple[str, ...]


def _nonempty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CalibrationError(f"{field} must be a non-empty string")
    return value.strip()


def _strict_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise CalibrationError(f"{field} must be a boolean")
    return value


def _unit_float(value: Any, field: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise CalibrationError(f"{field} must be a finite number between 0 and 1")
    return float(value)


def _sha256(value: Any, field: str) -> str:
    text = _nonempty_string(value, field).lower()
    if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
        raise CalibrationError(f"{field} must be a 64-character SHA256 hex digest")
    return text


def _canonical_record(record: CalibrationRecord) -> dict[str, Any]:
    return asdict(record)


def load_calibration_jsonl(path: str | Path) -> tuple[CalibrationRecord, ...]:
    source = Path(path)
    records: list[CalibrationRecord] = []
    seen_ids: set[str] = set()
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CalibrationError(
                    f"{source}:{line_number}: invalid JSON: {exc.msg}"
                ) from exc
            try:
                record = CalibrationRecord.from_dict(payload)
            except CalibrationError as exc:
                raise CalibrationError(f"{source}:{line_number}: {exc}") from exc
            if record.sample_id in seen_ids:
                raise CalibrationError(f"duplicate sample_id: {record.sample_id}")
            seen_ids.add(record.sample_id)
            records.append(record)
    if not records:
        raise CalibrationError("calibration dataset is empty")
    return tuple(records)


def validate_dataset(records: Iterable[CalibrationRecord]) -> DatasetValidation:
    items = tuple(records)
    if not items:
        raise CalibrationError("calibration dataset is empty")

    sample_ids = [record.sample_id for record in items]
    if len(sample_ids) != len(set(sample_ids)):
        raise CalibrationError("duplicate sample_id in calibration dataset")

    models = {record.reviewer_model for record in items}
    prompts = {record.prompt_sha256 for record in items}
    if len(models) != 1:
        raise CalibrationError("all records must use the same reviewer_model")
    if len(prompts) != 1:
        raise CalibrationError("all records must use the same prompt_sha256")

    by_split: dict[str, list[CalibrationRecord]] = {
        "calibration": [],
        "validation": [],
    }
    for record in items:
        by_split[record.split].append(record)

    groups: dict[str, set[str]] = {}
    for split, split_records in by_split.items():
        if not split_records:
            raise CalibrationError(f"{split} split is empty")
        labels = {record.gold_equivalent for record in split_records}
        if labels != {False, True}:
            raise CalibrationError(f"{split} split must contain both gold classes")
        groups[split] = {record.group_id for record in split_records}

    overlap = groups["calibration"].intersection(groups["validation"])
    if overlap:
        sample = sorted(overlap)[0]
        raise CalibrationError(
            f"group_id leakage across splits: {sample!r} appears in both splits"
        )

    canonical = json.dumps(
        [_canonical_record(record) for record in items],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    dataset_sha256 = hashlib.sha256(canonical).hexdigest()

    warnings: list[str] = []
    if len(by_split["calibration"]) < MIN_RECOMMENDED_CALIBRATION:
        warnings.append(
            "calibration split has fewer than "
            f"{MIN_RECOMMENDED_CALIBRATION} samples; estimates may be unstable"
        )
    if len(by_split["validation"]) < MIN_RECOMMENDED_VALIDATION:
        warnings.append(
            "validation split has fewer than "
            f"{MIN_RECOMMENDED_VALIDATION} samples; gate uncertainty is high"
        )

    return DatasetValidation(
        records=items,
        dataset_sha256=dataset_sha256,
        reviewer_model=next(iter(models)),
        prompt_sha256=next(iter(prompts)),
        calibration_count=len(by_split["calibration"]),
        validation_count=len(by_split["validation"]),
        calibration_groups=len(groups["calibration"]),
        validation_groups=len(groups["validation"]),
        warnings=tuple(warnings),
    )


def _arrays(
    records: Sequence[CalibrationRecord],
) -> tuple[np.ndarray, np.ndarray]:
    confidence = np.asarray([record.raw_confidence for record in records], dtype=float)
    labels = np.asarray([record.gold_equivalent for record in records], dtype=float)
    return confidence, labels


def _clip_probability(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 1e-12, 1.0 - 1e-12)


def _logit(probability: np.ndarray) -> np.ndarray:
    probability = _clip_probability(probability)
    return np.log(probability) - np.log1p(-probability)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-values))


def apply_temperature(confidence: np.ndarray, temperature: float) -> np.ndarray:
    if not math.isfinite(temperature) or temperature <= 0:
        raise CalibrationError("temperature must be a positive finite number")
    confidence = np.asarray(confidence, dtype=float)
    if confidence.ndim != 1 or np.any(~np.isfinite(confidence)):
        raise CalibrationError("confidence must be a finite one-dimensional array")
    if np.any((confidence < 0) | (confidence > 1)):
        raise CalibrationError("confidence values must be between 0 and 1")
    return _sigmoid(_logit(confidence) / temperature)


def fit_temperature(confidence: np.ndarray, labels: np.ndarray) -> float:
    """Fit one temperature parameter by deterministic log-loss grid search."""

    confidence = np.asarray(confidence, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if confidence.shape != labels.shape or confidence.ndim != 1:
        raise CalibrationError("confidence and labels must be aligned 1-D arrays")
    if len(confidence) == 0 or set(labels.tolist()) != {0.0, 1.0}:
        raise CalibrationError("temperature fitting requires both gold classes")
    if np.any(~np.isfinite(confidence)) or np.any((confidence < 0) | (confidence > 1)):
        raise CalibrationError("confidence values must be finite and between 0 and 1")

    logits = _logit(confidence)
    best_temperature = 1.0
    best_loss = math.inf
    for temperature in np.geomspace(0.05, 10.0, 400):
        probability = _clip_probability(_sigmoid(logits / float(temperature)))
        loss = float(
            -np.mean(labels * np.log(probability) + (1.0 - labels) * np.log1p(-probability))
        )
        if loss < best_loss - 1e-15:
            best_loss = loss
            best_temperature = float(temperature)
    return best_temperature


def binary_auc(labels: np.ndarray, probability: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if labels.shape != probability.shape or labels.ndim != 1:
        raise CalibrationError("labels and probability must be aligned 1-D arrays")
    positive = probability[labels == 1]
    negative = probability[labels == 0]
    if len(positive) == 0 or len(negative) == 0:
        raise CalibrationError("AUC requires both gold classes")
    comparisons = positive[:, None] - negative[None, :]
    return float(np.mean((comparisons > 0) + 0.5 * (comparisons == 0)))


def bootstrap_auc_interval(
    labels: np.ndarray,
    probability: np.ndarray,
    *,
    seed: int = BOOTSTRAP_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[float, float]:
    labels = np.asarray(labels, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if resamples < 1:
        raise CalibrationError("bootstrap resamples must be positive")
    positive = probability[labels == 1]
    negative = probability[labels == 0]
    if len(positive) == 0 or len(negative) == 0:
        raise CalibrationError("bootstrap AUC requires both gold classes")

    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(resamples):
        sampled_positive = rng.choice(positive, size=len(positive), replace=True)
        sampled_negative = rng.choice(negative, size=len(negative), replace=True)
        comparisons = sampled_positive[:, None] - sampled_negative[None, :]
        values.append(
            float(np.mean((comparisons > 0) + 0.5 * (comparisons == 0)))
        )
    lower, upper = np.quantile(values, [0.025, 0.975])
    return float(lower), float(upper)


def threshold_metrics(
    labels: np.ndarray,
    probability: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    labels = np.asarray(labels, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if labels.shape != probability.shape or labels.ndim != 1:
        raise CalibrationError("labels and probability must be aligned 1-D arrays")
    if len(labels) == 0 or set(labels.tolist()) != {0, 1}:
        raise CalibrationError("threshold metrics require both gold classes")
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise CalibrationError("threshold must be between 0 and 1")

    predicted = probability >= threshold
    true_positive = int(np.sum(predicted & (labels == 1)))
    false_positive = int(np.sum(predicted & (labels == 0)))
    true_negative = int(np.sum(~predicted & (labels == 0)))
    false_negative = int(np.sum(~predicted & (labels == 1)))
    accuracy = (true_positive + true_negative) / len(labels)
    sensitivity = true_positive / (true_positive + false_negative)
    specificity = true_negative / (true_negative + false_positive)
    balanced_accuracy = 0.5 * (sensitivity + specificity)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced_accuracy),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
    }


def select_threshold(
    labels: np.ndarray,
    probability: np.ndarray,
    *,
    sensitivity_min: float = _PROTOCOL_SENSITIVITY_MIN,
    specificity_min: float = _PROTOCOL_SPECIFICITY_MIN,
) -> tuple[float, dict[str, Any]]:
    """Select a threshold on calibration data only.

    Feasible thresholds must meet both class-specific minima. Among them,
    maximize the worse class recall, then balanced accuracy, then accuracy,
    then prefer the threshold closest to 0.5. If none is feasible, maximize
    the worse class recall so the manifest still exposes the best attainable
    operating point and the validation gate can fail honestly.
    """

    labels = np.asarray(labels, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if labels.shape != probability.shape or labels.ndim != 1:
        raise CalibrationError("labels and probability must be aligned 1-D arrays")
    if len(labels) == 0 or set(labels.tolist()) != {0, 1}:
        raise CalibrationError("threshold selection requires both gold classes")

    unique = np.unique(probability)
    candidates = {0.0, 0.5, 1.0}
    for left, right in zip(unique[:-1], unique[1:]):
        candidates.add(float((left + right) / 2.0))
    candidates.update(float(value) for value in unique)

    evaluated: list[dict[str, float | int]] = []
    for threshold in sorted(candidates):
        metrics = threshold_metrics(labels, probability, threshold)
        if (
            float(metrics["sensitivity"]) >= sensitivity_min
            and float(metrics["specificity"]) >= specificity_min
        ):
            evaluated.append(metrics)
    feasible = bool(evaluated)

    pool = evaluated
    if not pool:
        pool = [threshold_metrics(labels, probability, value) for value in sorted(candidates)]

    def rank(metrics: dict[str, float | int]) -> tuple[float, float, float, float]:
        sensitivity = float(metrics["sensitivity"])
        specificity = float(metrics["specificity"])
        return (
            min(sensitivity, specificity),
            float(metrics["balanced_accuracy"]),
            float(metrics["accuracy"]),
            -abs(float(metrics["threshold"]) - 0.5),
        )

    selected = max(pool, key=rank)
    return float(selected["threshold"]), {
        "selected": selected,
        "feasible_under_protocol_class_minima": feasible,
        "sensitivity_min": float(sensitivity_min),
        "specificity_min": float(specificity_min),
        "selection_rule": (
            "maximize min(sensitivity,specificity), then balanced accuracy, "
            "then accuracy, then closeness to 0.5"
        ),
    }


def calibration_metrics(
    labels: np.ndarray,
    probability: np.ndarray,
    *,
    threshold: float,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if labels.shape != probability.shape or labels.ndim != 1:
        raise CalibrationError("labels and probability must be aligned 1-D arrays")
    if len(labels) == 0 or set(labels.tolist()) != {0, 1}:
        raise CalibrationError("metrics require both gold classes")
    if np.any(~np.isfinite(probability)) or np.any((probability < 0) | (probability > 1)):
        raise CalibrationError("probability values must be finite and between 0 and 1")

    clipped = _clip_probability(probability)
    brier = float(np.mean((probability - labels) ** 2))
    log_loss = float(
        -np.mean(labels * np.log(clipped) + (1.0 - labels) * np.log1p(-clipped))
    )
    prevalence = float(np.mean(labels))
    constant_brier = float(prevalence * (1.0 - prevalence))
    auc = binary_auc(labels, probability)
    auc_lower, auc_upper = bootstrap_auc_interval(
        labels,
        probability,
        seed=bootstrap_seed,
        resamples=bootstrap_resamples,
    )

    edges = np.linspace(0.0, 1.0, _ECE_BINS + 1)
    reliability: list[dict[str, float | int]] = []
    ece = 0.0
    mce = 0.0
    for index in range(_ECE_BINS):
        lower = float(edges[index])
        upper = float(edges[index + 1])
        mask = (probability >= lower) & (
            probability < upper if index < _ECE_BINS - 1 else probability <= upper
        )
        count = int(np.sum(mask))
        if count == 0:
            continue
        mean_confidence = float(np.mean(probability[mask]))
        accuracy = float(np.mean(labels[mask]))
        gap = abs(accuracy - mean_confidence)
        ece += gap * count / len(labels)
        mce = max(mce, gap)
        reliability.append(
            {
                "bin_lower": lower,
                "bin_upper": upper,
                "count": count,
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
                "gap": gap,
            }
        )

    operating = threshold_metrics(labels, probability, threshold)
    return {
        "count": int(len(labels)),
        "prevalence": prevalence,
        "brier": brier,
        "constant_brier": constant_brier,
        "brier_skill_vs_constant": float(1.0 - brier / constant_brier)
        if constant_brier > 0
        else None,
        "log_loss": log_loss,
        "ece": float(ece),
        "mce": float(mce),
        "reliability_bins": reliability,
        "auc": auc,
        "auc_bootstrap_ci_95": [auc_lower, auc_upper],
        "operating_point": operating,
    }


def _module_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def build_calibration_manifest(
    records: Iterable[CalibrationRecord],
    *,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    dataset = validate_dataset(records)
    calibration = [record for record in dataset.records if record.split == "calibration"]
    validation = [record for record in dataset.records if record.split == "validation"]

    calibration_confidence, calibration_labels = _arrays(calibration)
    validation_confidence, validation_labels = _arrays(validation)

    temperature = fit_temperature(calibration_confidence, calibration_labels)
    calibration_probability = apply_temperature(calibration_confidence, temperature)
    threshold, threshold_selection = select_threshold(
        calibration_labels, calibration_probability
    )

    validation_probability = apply_temperature(validation_confidence, temperature)
    validation_metrics = calibration_metrics(
        validation_labels,
        validation_probability,
        threshold=threshold,
        bootstrap_resamples=bootstrap_resamples,
    )
    raw_validation_metrics = calibration_metrics(
        validation_labels,
        validation_confidence,
        threshold=threshold,
        bootstrap_resamples=bootstrap_resamples,
    )
    calibration_fit_metrics = calibration_metrics(
        calibration_labels,
        calibration_probability,
        threshold=threshold,
        bootstrap_resamples=bootstrap_resamples,
    )

    operating = validation_metrics["operating_point"]
    protocol_gate_pass = bool(
        float(operating["accuracy"]) >= _PROTOCOL_ACCURACY_MIN
        and float(operating["sensitivity"]) >= _PROTOCOL_SENSITIVITY_MIN
        and float(operating["specificity"]) >= _PROTOCOL_SPECIFICITY_MIN
    )
    independent_signal_pass = bool(
        float(validation_metrics["auc_bootstrap_ci_95"][0]) > 0.5
        and float(validation_metrics["brier"])
        < float(validation_metrics["constant_brier"])
    )
    ready_to_enable = protocol_gate_pass and independent_signal_pass

    return {
        "contract_version": CONTRACT_VERSION,
        "module_version": MODULE_VERSION,
        "module_sha256": _module_sha256(),
        "dataset_sha256": dataset.dataset_sha256,
        "reviewer_model": dataset.reviewer_model,
        "prompt_sha256": dataset.prompt_sha256,
        "target": "P(gold_equivalent=true | reviewer confidence)",
        "split_policy": "group-disjoint calibration/validation; no group crosses splits",
        "record_count": len(dataset.records),
        "calibration_count": dataset.calibration_count,
        "validation_count": dataset.validation_count,
        "calibration_group_count": dataset.calibration_groups,
        "validation_group_count": dataset.validation_groups,
        "method": "temperature_scaling",
        "temperature": temperature,
        "threshold": threshold,
        "threshold_selection": threshold_selection,
        "calibration_fit_metrics": calibration_fit_metrics,
        "validation_metrics": validation_metrics,
        "raw_validation_metrics": raw_validation_metrics,
        "gate": {
            "protocol_accuracy_sensitivity_specificity_pass": protocol_gate_pass,
            "independent_signal_pass": independent_signal_pass,
            "ready_to_enable": ready_to_enable,
            "protocol_thresholds": {
                "accuracy_min": _PROTOCOL_ACCURACY_MIN,
                "sensitivity_min": _PROTOCOL_SENSITIVITY_MIN,
                "specificity_min": _PROTOCOL_SPECIFICITY_MIN,
            },
            "independent_signal_rule": (
                "bootstrap AUC 95% lower bound > 0.5 and validation Brier "
                "is better than a constant prevalence predictor"
            ),
        },
        "warnings": list(dataset.warnings),
        "runtime_policy": (
            "If ready_to_enable is false, confidence remains audit-only and "
            "must not gate acceptance, diagnosis, or rollback."
        ),
    }


def write_manifest(
    manifest: dict[str, Any],
    path: str | Path,
    *,
    allow_overwrite: bool = False,
) -> Path:
    destination = Path(path)
    if destination.exists() and not allow_overwrite:
        raise CalibrationError(
            f"refusing to overwrite existing manifest: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    destination.write_text(payload, encoding="utf-8")
    return destination


def load_frozen_manifest(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        manifest = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CalibrationError(f"invalid manifest JSON: {source}") from exc
    if not isinstance(manifest, dict):
        raise CalibrationError("manifest must be a JSON object")
    required = {
        "contract_version",
        "dataset_sha256",
        "reviewer_model",
        "prompt_sha256",
        "temperature",
        "threshold",
        "gate",
    }
    missing = sorted(required.difference(manifest))
    if missing:
        raise CalibrationError(f"manifest is missing fields: {', '.join(missing)}")
    if manifest["contract_version"] != CONTRACT_VERSION:
        raise CalibrationError("unsupported calibration contract version")
    if manifest.get("module_sha256") != _module_sha256():
        raise CalibrationError("calibration module hash does not match frozen manifest")
    _sha256(manifest["dataset_sha256"], "dataset_sha256")
    _sha256(manifest["prompt_sha256"], "prompt_sha256")
    _nonempty_string(manifest["reviewer_model"], "reviewer_model")
    temperature = _unit_float(manifest["temperature"], "temperature")
    threshold = _unit_float(manifest["threshold"], "threshold")
    if temperature <= 0:
        raise CalibrationError("temperature must be positive")
    if not isinstance(manifest["gate"], dict):
        raise CalibrationError("manifest gate must be an object")
    if not manifest["gate"].get("ready_to_enable"):
        raise CalibrationError("calibration manifest is not ready to enable")
    return manifest


def assert_manifest_matches(
    manifest: dict[str, Any],
    *,
    dataset_sha256: str,
    reviewer_model: str,
    prompt_sha256: str,
) -> None:
    """Fail closed when a frozen calibration is used with different inputs."""

    expected = {
        "dataset_sha256": _sha256(dataset_sha256, "dataset_sha256"),
        "reviewer_model": _nonempty_string(reviewer_model, "reviewer_model"),
        "prompt_sha256": _sha256(prompt_sha256, "prompt_sha256"),
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise CalibrationError(
                f"calibration manifest {field} mismatch: "
                f"expected {value!r}, got {manifest.get(field)!r}"
            )


def calibrated_probability(manifest: dict[str, Any], raw_confidence: float) -> float:
    """Apply a frozen temperature to one raw reviewer confidence."""

    if not manifest.get("gate", {}).get("ready_to_enable"):
        raise CalibrationError("calibration manifest is not ready to enable")
    temperature = _unit_float(manifest.get("temperature"), "temperature")
    if temperature <= 0:
        raise CalibrationError("temperature must be positive")
    confidence = _unit_float(raw_confidence, "raw_confidence")
    probability = apply_temperature(np.asarray([confidence]), temperature)
    return float(probability[0])


def calibrated_decision(manifest: dict[str, Any], raw_confidence: float) -> dict[str, Any]:
    """Return the frozen calibrated probability and thresholded decision."""

    probability = calibrated_probability(manifest, raw_confidence)
    threshold = _unit_float(manifest.get("threshold"), "threshold")
    return {
        "raw_confidence": float(raw_confidence),
        "calibrated_probability": probability,
        "threshold": threshold,
        "semantic_equivalent": probability >= threshold,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calibrate semantic-review confidence from local gold labels."
    )
    parser.add_argument("--input", required=True, help="calibration JSONL path")
    parser.add_argument("--output", required=True, help="frozen manifest JSON path")
    parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="explicitly allow replacing an existing manifest",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=BOOTSTRAP_RESAMPLES,
        help="AUC bootstrap resamples (default: 2000)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        records = load_calibration_jsonl(args.input)
        manifest = build_calibration_manifest(
            records, bootstrap_resamples=args.bootstrap_resamples
        )
        destination = write_manifest(
            manifest, args.output, allow_overwrite=args.allow_overwrite
        )
    except (CalibrationError, OSError) as exc:
        print(f"calibration failed: {exc}")
        return 2

    print(f"manifest={destination}")
    print(f"dataset_sha256={manifest['dataset_sha256']}")
    print(f"temperature={manifest['temperature']:.6f}")
    print(f"threshold={manifest['threshold']:.6f}")
    print(f"ready_to_enable={manifest['gate']['ready_to_enable']}")
    print(
        "validation="
        f"accuracy={manifest['validation_metrics']['operating_point']['accuracy']:.3f} "
        f"sensitivity={manifest['validation_metrics']['operating_point']['sensitivity']:.3f} "
        f"specificity={manifest['validation_metrics']['operating_point']['specificity']:.3f} "
        f"auc={manifest['validation_metrics']['auc']:.3f} "
        f"auc_ci95={manifest['validation_metrics']['auc_bootstrap_ci_95']}"
    )
    for warning in manifest["warnings"]:
        print(f"warning={warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
