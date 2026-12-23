"""Tests for the section 5.3/5.4 fixed-width tokenizer gate."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from mathlang import tokenizer_gate as tg


def _manifest_payload(sha256: str, *, size: int = 3, vocab: int = 1) -> dict[str, object]:
    return {
        "tokenizer_id": "unit-test-tokenizer",
        "family": "unit-test",
        "model_family": "unit-test",
        "version": "v0",
        "kind": "tokenizers_json",
        "file": "tokenizer.json",
        "sha256": sha256,
        "size_bytes": size,
        "vocab_size": vocab,
        "add_special_tokens": False,
        "upstream_url": "https://example.invalid/tokenizer.json",
        "download_url": "https://example.invalid/tokenizer.json",
        "downloaded_at": "2026-12-02",
        "license": "test",
        "assumption": "test",
    }


def _write_manifest(directory: Path, payload: dict[str, object]) -> Path:
    path = directory / "MANIFEST.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class StubTokenizer:
    tokenizer_id = "stub"
    tokenizer_sha256 = "0" * 64

    def __init__(self, overrides: dict[str, int] | None = None) -> None:
        self.overrides = overrides or {}

    def count(self, text: str) -> int:
        return self.overrides.get(text, len(text))


class TestLegalBlockSet(unittest.TestCase):
    def test_block_set_shape(self) -> None:
        blocks = tg.legal_block_texts()
        self.assertEqual(len(blocks), 21001)
        self.assertEqual(len(set(blocks)), len(blocks))
        self.assertTrue(all(len(block) == 10 for block in blocks))
        prefixes = {block[:3] for block in blocks}
        self.assertEqual(prefixes, {f"R{index:02d}" for index in range(10)})
        self.assertIn(tg.PLACEBO_DIAG_BLOCK, blocks)

    def test_legal_strategies_follow_s1_union(self) -> None:
        self.assertEqual(tg.legal_strategies("syntax_error"), ("A", "C"))
        self.assertEqual(tg.legal_strategies("domain_missing"), ("A", "B", "C"))
        self.assertEqual(tg.legal_strategies("parent_intent_conflict"), ("A", "C"))
        self.assertEqual(tg.legal_strategies("theorem_structure"), ("A", "C"))
        with self.assertRaises(ValueError):
            tg.legal_strategies("generation_truncated")


class TestManifest(unittest.TestCase):
    def test_default_manifest_loads_and_verifies(self) -> None:
        manifest = tg.load_manifest()
        self.assertEqual(manifest.tokenizer_id, "deepseek-v3-wire-tokenizer")
        self.assertFalse(manifest.add_special_tokens)
        artifact = manifest.verify_artifact()
        self.assertTrue(artifact.is_file())
        self.assertEqual(
            hashlib.sha256(artifact.read_bytes()).hexdigest(), manifest.sha256
        )

    def test_tampered_artifact_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            payload = _manifest_payload(hashlib.sha256(b"abc").hexdigest())
            manifest_path = _write_manifest(directory, payload)
            (directory / "tokenizer.json").write_bytes(b"abc")
            manifest = tg.load_manifest(manifest_path)
            self.assertEqual(manifest.verify_artifact(), directory / "tokenizer.json")
            (directory / "tokenizer.json").write_bytes(b"abd")
            with self.assertRaises(tg.TokenizerArtifactError):
                manifest.verify_artifact()

    def test_size_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            payload = _manifest_payload(
                hashlib.sha256(b"abc").hexdigest(), size=4
            )
            _write_manifest(directory, payload)
            (directory / "tokenizer.json").write_bytes(b"abc")
            manifest = tg.load_manifest(directory / "MANIFEST.json")
            with self.assertRaises(tg.TokenizerArtifactError):
                manifest.verify_artifact()

    def test_missing_artifact_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            payload = _manifest_payload(hashlib.sha256(b"abc").hexdigest())
            manifest = tg.load_manifest(_write_manifest(directory, payload))
            with self.assertRaises(tg.TokenizerArtifactError):
                manifest.verify_artifact()

    def test_special_tokens_must_be_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            payload = _manifest_payload(hashlib.sha256(b"abc").hexdigest())
            payload["add_special_tokens"] = True
            with self.assertRaises(ValueError):
                tg.load_manifest(_write_manifest(directory, payload))

    def test_bad_sha_length_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            payload = _manifest_payload("abc")
            with self.assertRaises(ValueError):
                tg.load_manifest(_write_manifest(directory, payload))

    def test_manifest_file_must_be_plain_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            payload = _manifest_payload(hashlib.sha256(b"abc").hexdigest())
            payload["file"] = "../tokenizer.json"
            with self.assertRaises(ValueError):
                tg.load_manifest(_write_manifest(directory, payload))


class TestWidthChecks(unittest.TestCase):
    def test_uniform_width_under_frozen_tokenizer(self) -> None:
        tokenizer = tg.load_frozen_tokenizer()
        report = tg.check_block_width(tokenizer, expected_tokens=5)
        self.assertEqual(report["gate"], "通过")
        self.assertEqual(report["block_count"], 21001)
        self.assertEqual(report["token_count_histogram"], {"5": 21001})
        self.assertEqual(report["violations"], {})

    def test_nonuniform_tokenizer_is_detected(self) -> None:
        stub = StubTokenizer({tg.PLACEBO_DIAG_BLOCK: len(tg.PLACEBO_DIAG_BLOCK) + 1})
        report = tg.check_block_width(stub)
        self.assertEqual(report["uniform"], False)
        self.assertEqual(report["gate"], "未通过")
        self.assertIn("11", report["violations"])
        self.assertIn(tg.PLACEBO_DIAG_BLOCK, report["violations"]["11"])

    def test_expected_token_mismatch_is_detected(self) -> None:
        stub = StubTokenizer()
        report = tg.check_block_width(stub, expected_tokens=5)
        self.assertEqual(report["gate"], "未通过")
        self.assertEqual(report["violations"]["10"][:1], [tg.legal_block_texts()[0]])


class TestPairConsequences(unittest.TestCase):
    def test_coverage_tiers(self) -> None:
        self.assertEqual(
            tg.assess_pair_report({"gate": "通过", "pairing_coverage": 0.9}), "通过"
        )
        self.assertEqual(
            tg.assess_pair_report({"gate": "通过", "pairing_coverage": 0.5}), "探索性"
        )
        self.assertEqual(
            tg.assess_pair_report({"gate": "通过", "pairing_coverage": 0.2}), "无法评估"
        )

    def test_failures_and_missing_measurements(self) -> None:
        self.assertEqual(
            tg.assess_pair_report({"gate": "未通过", "pairing_coverage": 0.95}),
            "未通过",
        )
        self.assertEqual(
            tg.assess_pair_report(
                {"gate": "通过", "pairing_coverage": 0.9, "token_measurement_complete": False}
            ),
            "无法评估",
        )
        self.assertEqual(tg.assess_pair_report({"gate": "无法评估"}), "无法评估")

    def test_run_width_gate_overall(self) -> None:
        report = tg.run_width_gate(expected_tokens=5)
        self.assertEqual(report["gate"], "通过")
        self.assertEqual(report["block_width"]["gate"], "通过")
        self.assertIsNone(report["paired_conclusion"])


class TestPairedWidthReport(unittest.TestCase):
    def _records(self, *, left_tokens: int, right_tokens: int | None) -> tuple[list, list]:
        block = {"reason": "type_mismatch", "node": "n000", "strategy": "C"}
        left = [
            {
                "name": "t1",
                "repeat": 0,
                "attempt_log": [
                    {"attempt_no": 1},
                    {
                        "attempt_no": 2,
                        "diagnostic_block": block,
                        "diagnostic_block_tokens": left_tokens,
                        "prompt_tokens": 100,
                    },
                ],
            }
        ]
        right_attempt = {
            "attempt_no": 2,
            "diagnostic_block": block,
            "prompt_tokens": 100,
        }
        if right_tokens is not None:
            right_attempt["diagnostic_block_tokens"] = right_tokens
        right = [
            {"name": "t1", "repeat": 0, "attempt_log": [{"attempt_no": 1}, right_attempt]}
        ]
        return left, right

    def test_equal_counts_pass(self) -> None:
        left, right = self._records(left_tokens=5, right_tokens=5)
        report = tg.paired_width_report(left, right, left_arm="A", right_arm="B")
        self.assertEqual(report["paired"]["pairing_coverage"], 1.0)
        self.assertEqual(report["conclusion"], "通过")

    def test_deviation_fails(self) -> None:
        left, right = self._records(left_tokens=5, right_tokens=6)
        report = tg.paired_width_report(left, right, left_arm="A", right_arm="B")
        self.assertEqual(report["paired"]["gate"], "未通过")
        self.assertEqual(report["conclusion"], "未通过")

    def test_missing_token_measurement_is_not_evaluable(self) -> None:
        left, right = self._records(left_tokens=5, right_tokens=None)
        report = tg.paired_width_report(left, right, left_arm="A", right_arm="B")
        self.assertEqual(report["conclusion"], "无法评估")


if __name__ == "__main__":
    unittest.main()
