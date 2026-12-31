import json
from pathlib import Path
import unittest

from score import paired, score


RESULTS = Path(__file__).parent / "results"


class ScoreTests(unittest.TestCase):
    def test_request_hashes_and_scores(self):
        for file in RESULTS.glob("*.json"):
            data = json.loads(file.read_text())
            if isinstance(data, dict) and "cases" in data and "model" in data:
                with self.subTest(file=file.name):
                    groups = score(data)
                    self.assertEqual(sum(group["turns"] for group in groups.values()), len(data["cases"]) - 1)

    def test_mixed_results(self):
        for mode in ("metal", "hybrid"):
            groups = score(json.loads((RESULTS / f"mixed-{mode}.json").read_text()))
            self.assertEqual(groups["user"], dict(turns=20, correct=0, code_present=0))
            self.assertEqual(groups["system"]["code_present"], 3)
            self.assertEqual(groups["panel"], dict(turns=6, correct=6))
            self.assertEqual(groups["triple"]["correct"], 0)
            self.assertEqual(groups["triple"]["last_color_repeated"], 6 if mode == "metal" else 4)

    def test_changed_request_is_rejected(self):
        data = json.loads((RESULTS / "metal.json").read_text())
        data["cases"][1]["request_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Request mismatch"):
            score(data)

    def test_paired_controls(self):
        metal, hybrid = [json.loads((RESULTS / f"{run}.json").read_text()) for run in ("metal-2", "hybrid-1")]
        diff = paired(metal, hybrid)
        self.assertEqual(set(diff["prefill_ms"]["per_case_ms"]), {"panel_rb", "single_rb", "panel_br", "single_br"})
        self.assertEqual(diff["prefill_ms"]["median_delta_ms"], 50.51)
        with self.assertRaisesRegex(ValueError, "Metal run"):
            paired(hybrid, metal)
        hybrid["cases"][-1]["reply"] += "."
        with self.assertRaisesRegex(ValueError, "responses differ"):
            paired(metal, hybrid)
