from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mathlang.arm_contract import BLINDED_ARM_CODES, FIVE_ARM_NAMES
from mathlang.blinding import (
    BlindingMapError,
    create_sealed_blinding,
    load_sealed_blinding,
    seal_mapping,
    write_sealed_blinding,
)


TMP_ROOT = Path("F:/wb_tmp")


class SealedBlindingTests(unittest.TestCase):
    def test_permutation_is_deterministic_and_complete(self) -> None:
        first = create_sealed_blinding(seed=7)
        second = create_sealed_blinding(seed=7)
        self.assertEqual(first.mapping, second.mapping)
        self.assertEqual(first.mapping_sha256, second.mapping_sha256)
        self.assertEqual(set(first.mapping), set(FIVE_ARM_NAMES))
        self.assertEqual(sorted(first.mapping.values()), sorted(BLINDED_ARM_CODES))
        for arm in FIVE_ARM_NAMES:
            self.assertEqual(first.code_for(arm), first.mapping[arm])

    def test_different_seeds_change_the_map(self) -> None:
        self.assertNotEqual(
            create_sealed_blinding(seed=7).mapping,
            create_sealed_blinding(seed=8).mapping,
        )

    def test_invalid_maps_are_rejected(self) -> None:
        duplicate = {arm: "X1" for arm in FIVE_ARM_NAMES}
        with self.assertRaises(BlindingMapError):
            seal_mapping(duplicate, seed=1)
        missing = dict(zip(FIVE_ARM_NAMES[:4], BLINDED_ARM_CODES[:4]))
        with self.assertRaises(BlindingMapError):
            seal_mapping(missing, seed=1)
        extra = {**dict(zip(FIVE_ARM_NAMES, BLINDED_ARM_CODES)), "C1_RAW": "X5"}
        with self.assertRaises(BlindingMapError):
            seal_mapping({k: v for k, v in extra.items() if k in FIVE_ARM_NAMES} | {"C1_RAW": "X1"}, seed=1)

    def test_tampered_sha_is_rejected(self) -> None:
        sealed = create_sealed_blinding(seed=7)
        payload = sealed.to_dict()
        payload["mapping_sha256"] = "0" * 64
        with self.assertRaises(BlindingMapError):
            load_sealed_blinding(payload)

    def test_write_and_load_roundtrip(self) -> None:
        sealed = create_sealed_blinding(seed=11)
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            path = Path(tmp) / "sealed" / "blinding.json"
            file_sha = write_sealed_blinding(path, sealed)
            payload = json.loads(path.read_text(encoding="utf-8"))
            loaded = load_sealed_blinding(payload)
            self.assertEqual(loaded.mapping, sealed.mapping)
            self.assertEqual(loaded.mapping_sha256, sealed.mapping_sha256)
            self.assertEqual(len(file_sha), 64)
            payload["mapping"]["C1_RAW_ERROR"] = "X5"
            with self.assertRaises(BlindingMapError):
                load_sealed_blinding(payload)


if __name__ == "__main__":
    unittest.main()
