import json
import unittest
from pathlib import Path

from probe import mixed_cases, normalized, request


class InputTests(unittest.TestCase):
    def test_user_role_and_order(self):
        turn = request([b"a", b"b"], "question")
        self.assertEqual(turn["messages"], [{"role": "user", "content": [
            {"type": "image", "data": "YQ=="}, {"type": "image", "data": "Yg=="},
            {"type": "text", "text": "question"}]}])

    def test_results_cover_both_orders(self):
        folder = Path(__file__).parent / "results"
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

    def test_mixed_positions(self):
        rows = list(mixed_cases())
        turns = {name: body["messages"] for name, body, _ in rows}
        self.assertEqual(len(rows), 46)
        self.assertEqual(len(turns), len(rows))
        for code in ("MAPLE", "PIANO"):
            question = turns[f"text_{code}"][0]["content"][0]
            for order in ("r", "b", "rb", "br"):
                images = [turns[f"system_{color}_{code}"][1]["content"][0] for color in order]
                for index in range(len(images) + 1):
                    messages = turns[f"user_{order}_{index}_{code}"]
                    expected = images[:index] + [question] + images[index:]
                    self.assertEqual(messages, [{"role": "user", "content": expected}])

    def test_triple_controls(self):
        turns = {name: (body["messages"][-1]["content"], expected) for name, body, expected in mixed_cases()}
        triples = [name for name in turns if name.startswith("triple_")]
        self.assertEqual(len(triples), 6)
        for name in triples:
            items, label = turns[name]
            self.assertEqual(items, [turns["single_" + color][0][0] for color in label.split()])
            panel, expected = turns[name.replace("triple_", "panel_")]
            self.assertEqual((len(panel), expected), (1, label))
