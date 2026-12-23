from __future__ import annotations

import hashlib
import json
import re
import unittest
from collections import Counter
from pathlib import Path

from mathlang.minif2f import candidate_source, load_problems


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
DATASET = DATASETS / "gaokao_math_2015_2026.jsonl"
METADATA = DATASETS / "gaokao_math_2015_2026.metadata.json"
LICENSE = DATASETS / "GAOKAO-Bench-LICENSE.txt"
EXPECTED_YEAR_COUNTS = {
    "2015": 21,
    "2016": 38,
    "2017": 45,
    "2018": 44,
    "2019": 48,
    "2020": 50,
    "2021": 34,
    "2022": 29,
    "2023": 49,
    "2024": 43,
    "2025": 38,
    "2026": 38,
}
REQUIRED_FIELDS = {
    "name",
    "split",
    "dataset",
    "year",
    "paper",
    "paper_id",
    "subject",
    "track",
    "question_type",
    "question_number",
    "question",
    "question_raw",
    "options",
    "answer",
    "answer_raw",
    "analysis",
    "analysis_status",
    "score",
    "source",
    "source_url",
    "source_revision",
    "source_path",
    "source_index",
    "source_category_raw",
    "coverage",
    "verification_status",
    "normalization_notes",
    "images",
    "input_modality",
    "requires_image",
    "evaluation_target",
    "informal_statement",
    "formalization_status",
    "formalization_note",
}


class GaokaoDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = load_problems(DATASET)
        cls.by_name = {record["name"]: record for record in cls.records}
        cls.metadata = json.loads(METADATA.read_text(encoding="utf-8"))

    def test_record_count_year_coverage_and_types(self) -> None:
        self.assertEqual(len(self.records), 477)
        self.assertEqual(Counter(str(record["year"]) for record in self.records), EXPECTED_YEAR_COUNTS)
        self.assertEqual(
            Counter(record["question_type"] for record in self.records),
            {
                "single_choice": 280,
                "multiple_choice": 17,
                "fill_blank": 70,
                "open_ended": 110,
            },
        )
        self.assertEqual(
            Counter(record["coverage"] for record in self.records),
            {
                "partial_source": 309,
                "objective_only": 92,
                "full_paper_transcription": 76,
            },
        )

    def test_names_and_paper_question_identities_are_unique(self) -> None:
        names = [record["name"] for record in self.records]
        identities = [
            (record["year"], record["paper_id"], record["track"], record["question_number"])
            for record in self.records
        ]
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual(len(set(identities)), len(identities))

    def test_required_fields_and_track_vocabulary(self) -> None:
        for record in self.records:
            with self.subTest(name=record["name"]):
                self.assertTrue(REQUIRED_FIELDS <= record.keys())
                self.assertEqual(record["split"], "test")
                self.assertEqual(record["dataset"], "gaokao_math_2015_2026")
                self.assertEqual(record["subject"], "数学")
                self.assertIn(record["track"], {"理科", "文科", "未分科"})
                self.assertIsInstance(record["question_number"], int)
                self.assertGreater(record["question_number"], 0)
                self.assertIsInstance(record["score"], int)
                self.assertGreater(record["score"], 0)
                self.assertTrue(record["paper"])
                self.assertTrue(record["paper_id"])
                self.assertTrue(record["question"])
                self.assertTrue(record["question_raw"])
                self.assertTrue(record["answer"])
                self.assertTrue(record["source"])
                self.assertTrue(record["source_revision"])
                self.assertTrue(record["source_path"])
                self.assertRegex(record["source_url"], r"^https://")

    def test_objective_options_and_answer_shapes(self) -> None:
        for record in self.records:
            if record["question_type"] not in {"single_choice", "multiple_choice"}:
                with self.subTest(name=record["name"]):
                    self.assertEqual(record["options"], {})
                continue
            with self.subTest(name=record["name"]):
                self.assertEqual(list(record["options"]), ["A", "B", "C", "D"])
                self.assertTrue(all(record["options"].values()))
                self.assertEqual(len(set(record["options"].values())), 4)
                self.assertRegex(record["answer"], r"^[A-D]+$")
                if record["question_type"] == "single_choice":
                    self.assertEqual(len(record["answer"]), 1)
                else:
                    self.assertGreaterEqual(len(record["answer"]), 2)
                    self.assertEqual(record["answer"], "".join(sorted(set(record["answer"]))))

    def test_missing_analyses_are_explicitly_marked(self) -> None:
        missing = [record for record in self.records if not record["analysis"]]
        self.assertEqual(len(missing), 6)
        self.assertTrue(all(record["analysis_status"] == "missing_in_source" for record in missing))
        self.assertEqual({record["year"] for record in missing}, {2021})
        self.assertTrue(
            all(record["analysis_status"] == "present" for record in self.records if record["analysis"])
        )

    def test_no_duplicate_question_within_same_paper_and_track(self) -> None:
        identities = [
            (record["year"], record["paper_id"], record["track"], re.sub(r"\s+", " ", record["question"]).strip())
            for record in self.records
        ]
        self.assertEqual(len(set(identities)), len(identities))
        shared = Counter(
            (record["year"], record["paper_id"], re.sub(r"\s+", " ", record["question"]).strip())
            for record in self.records
        )
        self.assertEqual(sum(count == 2 for count in shared.values()), 4)
        self.assertTrue(
            all(
                record["track"] in {"理科", "文科"}
                for record in self.records
                if record["year"] == 2024
                and record["paper_id"] == "national-a"
                and shared[(record["year"], record["paper_id"], re.sub(r"\s+", " ", record["question"]).strip())] == 2
            )
        )

    def test_2023_polluted_categories_are_repaired_and_raw_values_retained(self) -> None:
        expected = {
            7: ("national-a", "science", "理科"),
            16: ("national-a", "humanities", "文科"),
            41: ("new-gaokao-2", "unified", "未分科"),
        }
        repaired = [
            record for record in self.records
            if record["year"] == 2023 and record["source_index"] in expected
        ]
        self.assertEqual(len(repaired), 3)
        for record in repaired:
            with self.subTest(name=record["name"]):
                paper_id, track_slug, track = expected[record["source_index"]]
                self.assertEqual(record["paper_id"], paper_id)
                self.assertEqual(record["track"], track)
                self.assertIn(track_slug, record["name"])
                self.assertNotEqual(record["source_category_raw"].strip(), record["paper"])
                self.assertTrue(record["normalization_notes"])

    def test_2015_q2_option_sign_is_cross_corrected_without_losing_raw_data(self) -> None:
        record = self.by_name["gaokao_2015_new-curriculum-1_science_single_choice_02"]
        self.assertEqual(record["options"]["A"], r"$-\frac{\sqrt{3}}{2}$")
        self.assertEqual(record["options"]["B"], r"$\frac{\sqrt{3}}{2}$")
        self.assertEqual(record["options"]["C"], r"$-\frac{1}{2}$")
        self.assertEqual(record["options"]["D"], r"$\frac{1}{2}$")
        self.assertEqual(record["answer"], "D")
        self.assertEqual(record["answer_raw"], ["D"])
        self.assertEqual(record["verification_status"], "corrected_by_cross_source")
        self.assertEqual(len(record["cross_check_sources"]), 2)
        self.assertIn("漏写负号", " ".join(record["normalization_notes"]))
        self.assertIn("A. $\\frac{\\sqrt{3}}{2}$", record["question_raw"])
        self.assertIn("B. $\\frac{\\sqrt{3}}{2}$", record["question_raw"])
        self.assertTrue(record["question"].startswith("$\\sin"))
        self.assertNotRegex(record["question"], r"^[（(]\s*\d+\s*分")

    def test_score_prefix_and_math_delimiter_repairs(self) -> None:
        record_2015 = self.by_name["gaokao_2015_new-curriculum-1_science_single_choice_02"]
        record_2018 = self.by_name["gaokao_2018_new-curriculum-2_science_single_choice_01"]
        record_2024 = self.by_name["gaokao_2024_national-a_science_single_choice_03"]
        self.assertEqual(record_2015["question"].count("$") % 2, 0)
        self.assertEqual(record_2018["question"].count("$") % 2, 0)
        self.assertNotRegex(record_2018["question"], r"^[（(]\s*\d+\s*分")
        self.assertEqual(record_2024["verification_status"], "markup_repaired")
        self.assertIn("4x-3y-3", record_2024["question"])
        self.assertIn("2x+6y-9", record_2024["question"])
        self.assertNotIn("\\$ ~\\right.", record_2024["question"])
        self.assertIn("定界符", " ".join(record_2024["normalization_notes"]))

    def test_full_transcription_papers_are_complete_and_total_150_points(self) -> None:
        for year in (2025, 2026):
            for paper_id in ("new-gaokao-1", "new-gaokao-2"):
                with self.subTest(year=year, paper_id=paper_id):
                    subset = sorted(
                        (record for record in self.records if record["year"] == year and record["paper_id"] == paper_id),
                        key=lambda record: record["question_number"],
                    )
                    self.assertEqual(len(subset), 19)
                    self.assertEqual([record["question_number"] for record in subset], list(range(1, 20)))
                    self.assertEqual(sum(record["score"] for record in subset), 150)
                    self.assertTrue(all(record["coverage"] == "full_paper_transcription" for record in subset))
                    self.assertTrue(all(record["track"] == "未分科" for record in subset))

    def test_2025_answer_sequences(self) -> None:
        expected = {
            ("new-gaokao-1", "single_choice"): ["C", "C", "D", "B", "A", "A", "B", "B"],
            ("new-gaokao-1", "multiple_choice"): ["BC", "ACD", "ABC"],
            ("new-gaokao-2", "single_choice"): ["C", "A", "D", "C", "A", "C", "B", "D"],
            ("new-gaokao-2", "multiple_choice"): ["AD", "ABD", "ACD"],
        }
        for (paper_id, question_type), answers in expected.items():
            with self.subTest(paper_id=paper_id, question_type=question_type):
                subset = sorted(
                    (
                        record for record in self.records
                        if record["year"] == 2025
                        and record["paper_id"] == paper_id
                        and record["question_type"] == question_type
                    ),
                    key=lambda record: record["question_number"],
                )
                self.assertEqual([record["answer"] for record in subset], answers)

    def test_2026_answer_sequences(self) -> None:
        expected = {
            ("new-gaokao-1", "single_choice"): ["B", "A", "C", "D", "D", "B", "B", "A"],
            ("new-gaokao-1", "multiple_choice"): ["ACD", "BC", "BCD"],
            ("new-gaokao-2", "single_choice"): ["B", "A", "D", "B", "D", "C", "C", "D"],
            ("new-gaokao-2", "multiple_choice"): ["BC", "ACD", "ABD"],
        }
        for (paper_id, question_type), answers in expected.items():
            with self.subTest(paper_id=paper_id, question_type=question_type):
                subset = sorted(
                    (
                        record for record in self.records
                        if record["year"] == 2026
                        and record["paper_id"] == paper_id
                        and record["question_type"] == question_type
                    ),
                    key=lambda record: record["question_number"],
                )
                self.assertEqual([record["answer"] for record in subset], answers)

    def test_2026_fill_blank_answers_remove_source_math_delimiters(self) -> None:
        expected = {
            "new-gaokao-1": [
                r"\dfrac{\sqrt{66}}{6}",
                r"\dfrac{3\pi }{2}；1",
                r"\sqrt[3]{\dfrac{3}{2}}",
            ],
            "new-gaokao-2": ["24", r"(4,+\infty )", r"\dfrac{5\sqrt{3}}{4}"],
        }
        for paper_id, answers in expected.items():
            with self.subTest(paper_id=paper_id):
                subset = sorted(
                    (
                        record for record in self.records
                        if record["year"] == 2026
                        and record["paper_id"] == paper_id
                        and record["question_type"] == "fill_blank"
                    ),
                    key=lambda record: record["question_number"],
                )
                self.assertEqual([record["answer"] for record in subset], answers)
                self.assertTrue(all("$" not in record["answer"] for record in subset))

    def test_2025_q4_cross_correction_is_auditable(self) -> None:
        record = self.by_name["gaokao_2025_new-gaokao-1_unified_single_choice_04"]
        self.assertEqual(list(record["options"].values()), [
            r"$\dfrac{\pi}{6}$",
            r"$\dfrac{\pi}{3}$",
            r"$\dfrac{\pi}{2}$",
            r"$\dfrac{4\pi}{3}$",
        ])
        self.assertEqual(record["answer"], "B")
        self.assertEqual(record["answer_raw"], "C")
        self.assertEqual(record["verification_status"], "corrected_by_cross_source")
        self.assertEqual(record["cross_check_sources"], ["https://static.doc88.com/p-28943785966130.html"])
        self.assertTrue(record["analysis"].endswith("属于中档题．"))
        self.assertIn("故选：B．", record["analysis"])
        self.assertIn("故选：C．", record["analysis_raw"])

    def test_six_image_dependent_questions_have_valid_local_assets(self) -> None:
        image_records = [record for record in self.records if record["requires_image"]]
        self.assertEqual(len(image_records), 6)
        self.assertEqual({record["name"] for record in image_records}, {
            "gaokao_2025_new-gaokao-1_unified_single_choice_06",
            "gaokao_2025_new-gaokao-1_unified_open_ended_17",
            "gaokao_2025_new-gaokao-2_unified_open_ended_17",
            "gaokao_2026_new-gaokao-1_unified_open_ended_15",
            "gaokao_2026_new-gaokao-2_unified_open_ended_15",
            "gaokao_2026_new-gaokao-2_unified_open_ended_16",
        })
        for record in image_records:
            with self.subTest(name=record["name"]):
                self.assertEqual(record["input_modality"], "text_image")
                self.assertEqual(len(record["images"]), 1)
                image = record["images"][0]
                path = DATASETS / image["path"]
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 100)
                self.assertTrue(path.read_bytes().startswith(b"\xff\xd8"))
                self.assertRegex(image["source_url"], r"^https://")
                self.assertIn(image["path"], record["informal_statement"])
                self.assertIn("不能直接形式化", record["formalization_note"])
        self.assertTrue(
            all(record["input_modality"] == "text" for record in self.records if not record["requires_image"])
        )

    def test_all_text_is_free_of_illegal_control_characters_and_stray_score_prefixes(self) -> None:
        for record in self.records:
            with self.subTest(name=record["name"]):
                serialized = json.dumps(record, ensure_ascii=False)
                self.assertFalse(any(ord(char) < 32 and char not in "\n\t" for char in serialized))
                self.assertNotRegex(record["question"], r"^[（(]\s*\d+\s*分")
                self.assertEqual(record["question"].count("$") % 2, 0)
                self.assertEqual(record["analysis"].count("$") % 2, 0)
                self.assertTrue(all(value.count("$") % 2 == 0 for value in record["options"].values()))

    def test_web_pages_preserve_mathematical_inequalities(self) -> None:
        record = self.by_name["gaokao_2026_new-gaokao-1_unified_open_ended_19"]
        self.assertIn("$x < 0$", record["question"])
        self.assertIn("f(x_{0}+d) > f(x_{0})", record["question"])
        self.assertIn("x < x+d < 0", record["analysis"])
        self.assertIn("0 < d < -x", record["analysis"])
        self.assertNotIn("当$x f(x)", record["analysis"])

    def test_provider_input_is_assembled_from_question_options_and_images(self) -> None:
        for record in self.records:
            with self.subTest(name=record["name"]):
                self.assertTrue(record["informal_statement"].startswith(record["question"]))
                if record["options"]:
                    self.assertIn("选项：", record["informal_statement"])
                    for label, value in record["options"].items():
                        self.assertIn(f"{label}. {value}", record["informal_statement"])

    def test_no_record_is_misrepresented_as_formalized_lean(self) -> None:
        for record in self.records:
            with self.subTest(name=record["name"]):
                self.assertEqual(record["formalization_status"], "not_formalized")
                self.assertEqual(record["evaluation_target"], "natural_language_math")
                self.assertNotIn("reference_lean", record)
                self.assertNotIn("formal_statement", record)
                self.assertNotIn("formal_proof", record)
                with self.assertRaisesRegex(ValueError, "missing formal_statement"):
                    candidate_source(record)

    def test_metadata_counts_and_sha256_match_actual_dataset(self) -> None:
        self.assertEqual(self.metadata["record_count"], len(self.records))
        self.assertEqual(self.metadata["year_range"], [2015, 2026])
        self.assertEqual(self.metadata["dataset_id"], "gaokao_math_2015_2026")
        self.assertEqual(self.metadata["assets_directory"], "gaokao_math_2015_2026_assets")
        self.assertEqual(self.metadata["image_asset_count"], 6)
        self.assertEqual(self.metadata["counts_by_year"], EXPECTED_YEAR_COUNTS)
        self.assertEqual(
            self.metadata["counts_by_question_type"],
            dict(Counter(record["question_type"] for record in self.records)),
        )
        self.assertEqual(
            self.metadata["counts_by_coverage"],
            dict(Counter(record["coverage"] for record in self.records)),
        )
        self.assertEqual(self.metadata["data_file"], DATASET.name)
        self.assertEqual(
            self.metadata["data_sha256"],
            hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        )

    def test_source_revisions_licenses_and_cross_checks_are_recorded(self) -> None:
        sources = {source["name"]: source for source in self.metadata["sources"]}
        old_source = sources["OpenLMLab/GAOKAO-Bench"]
        new_source = sources["OpenLMLab/GAOKAO-Bench-Updates"]
        self.assertEqual(old_source["license"], "Apache-2.0")
        self.assertEqual(old_source["license_file"], LICENSE.name)
        self.assertEqual(old_source["revision"], "6dbb24f8d8439041e5431c4c184a582182a6ce9c")
        self.assertEqual(new_source["revision"], "a606c88ab6039f9282d5135c767e13bc0ec99079")
        self.assertIn("未标注 LICENSE", new_source["license"])
        self.assertTrue(all(source["url"].startswith("https://") for source in sources.values()))
        self.assertEqual(sources["91学 2026 新高考 I 卷逐题页"]["url"], "https://www.91apu.com/shuxue/gkt/2026/2026xgk1/")
        self.assertEqual(sources["91学 2026 新高考 II 卷逐题页"]["url"], "https://www.91apu.com/shuxue/gkt/2026/2026xgk2/")
        self.assertEqual(len(self.metadata["sources"]), 6)
        self.assertEqual(len(self.metadata["cross_check_sources"]), 3)
        self.assertTrue(LICENSE.is_file())
        self.assertIn("Apache License", LICENSE.read_text(encoding="utf-8"))

    def test_provenance_revisions_match_year_ranges(self) -> None:
        for record in self.records:
            with self.subTest(name=record["name"]):
                if 2015 <= record["year"] <= 2022:
                    self.assertEqual(record["source"], "OpenLMLab/GAOKAO-Bench")
                    self.assertEqual(record["coverage"], "partial_source")
                    self.assertEqual(record["track"], "理科")
                elif record["year"] <= 2024:
                    self.assertEqual(record["source"], "OpenLMLab/GAOKAO-Bench-Updates")
                    self.assertEqual(record["coverage"], "objective_only")
                else:
                    self.assertEqual(record["source"], "91学高考题逐题页")
                    self.assertEqual(record["coverage"], "full_paper_transcription")


if __name__ == "__main__":
    unittest.main()
