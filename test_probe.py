import json
import unittest
from pathlib import Path

from probe import normalized, request


class InputTests(unittest.TestCase):
    def test_user_role_and_order(self):
        turn = request([b"a", b"b"], "question")
        self.assertEqual(turn["messages"], [{"role": "user", "content": [
            {"type": "image", "data": "YQ=="}, {"type": "image", "data": "Yg=="},
            {"type": "text", "text": "question"}]}])

    def test_results_cover_both_orders(self):
        folder = Path(__file__).parent / "results"
        if not folder.exists():
            folder = folder.parent.parent / "registry/experiments"
        runs = [json.loads((folder / f"{mode}.json").read_text()) for mode in ("metal", "hybrid")]
        self.assertEqual([c["request_sha256"] for c in runs[0]["cases"]],
                         [c["request_sha256"] for c in runs[1]["cases"]])
        for run in runs:
            cases = {c["case"]: c for c in run["cases"]}
            self.assertEqual(len(cases), 10)
            self.assertEqual(run["correct"], sum(c["correct"] for c in run["cases"][1:]))
            self.assertEqual(cases["two_rb"]["expected"], "RED BLUE")
            self.assertEqual(cases["two_br"]["expected"], "BLUE RED")
            for case in cases.values():
                self.assertEqual(case["correct"], normalized(case["reply"]) == case["expected"])
