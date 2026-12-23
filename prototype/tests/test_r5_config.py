from __future__ import annotations

import unittest
from dataclasses import replace

from mathlang.r5_config import (
    REPEAT_SEEDS,
    R5Config,
    R5ConfigError,
    hash_analysis_plan,
    hash_config,
)


SHA = "a" * 64


def _config(**overrides) -> R5Config:
    values = {
        "model": "deepseek-flash",
        "endpoint": "https://example.invalid/v1",
        "dataset_sha256": SHA,
        "prompt_sha256": "b" * 64,
        "analysis_plan_sha256": "c" * 64,
        "input_visibility_manifest_sha256": "d" * 64,
        "blinding_mapping_sha256": "e" * 64,
        "tokenizer_id": "deepseek-v3-wire-tokenizer",
        "tokenizer_sha256": "f" * 64,
    }
    values.update(overrides)
    return R5Config(**values)


class R5ConfigTests(unittest.TestCase):
    def test_locked_parameters_and_hashes_are_stable(self) -> None:
        config = _config()
        self.assertEqual(config.experiment_id, "MECH-V1.5-R5")
        self.assertEqual(config.repeat_seeds, REPEAT_SEEDS)
        self.assertEqual(config.temperature, 0.7)
        self.assertEqual(config.top_p, 1.0)
        self.assertEqual(config.max_tokens, 16_384)
        self.assertEqual(config.max_attempts, 3)
        self.assertEqual(config.prompt_token_reserve, 4_096)
        self.assertEqual(config.unit_token_cap, 61_440)
        self.assertEqual(config.batch_completion_stop, 120_000_000)
        self.assertEqual(config.batch_prompt_stop, 25_000_000)
        payload = config.to_dict()
        self.assertEqual(payload["repeat_seeds"], [101, 202, 303])
        self.assertEqual(config.config_sha256(), hash_config(config))
        self.assertEqual(config.config_sha256(), _config().config_sha256())
        self.assertNotEqual(config.config_sha256(), _config(endpoint="https://other/v1").config_sha256())

    def test_missing_identity_is_rejected(self) -> None:
        with self.assertRaises(R5ConfigError):
            _config(model="   ")
        with self.assertRaises(R5ConfigError):
            _config(tokenizer_id="")

    def test_bad_hashes_are_rejected(self) -> None:
        with self.assertRaises(R5ConfigError):
            _config(dataset_sha256="A" * 64)
        with self.assertRaises(R5ConfigError):
            _config(prompt_sha256="short")

    def test_locked_values_cannot_be_overridden(self) -> None:
        for field, value in (
            ("temperature", 0.8),
            ("top_p", 0.9),
            ("max_tokens", 8_192),
            ("max_attempts", 2),
            ("prompt_token_reserve", 2_048),
            ("unit_token_cap", 60_000),
            ("batch_completion_stop", 100_000_000),
            ("batch_prompt_stop", 20_000_000),
            ("repeat_seeds", (1, 2, 3)),
        ):
            with self.subTest(field=field):
                with self.assertRaises(R5ConfigError):
                    replace(_config(), **{field: value})

    def test_analysis_plan_hash_is_canonical(self) -> None:
        plan = {"alpha": 1, "beta": [1, 2]}
        self.assertEqual(
            hash_analysis_plan(plan),
            hash_analysis_plan('{"alpha":1,"beta":[1,2]}'),
        )
        self.assertNotEqual(
            hash_analysis_plan(plan), hash_analysis_plan({"alpha": 2, "beta": [1, 2]})
        )


if __name__ == "__main__":
    unittest.main()
