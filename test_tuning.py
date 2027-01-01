import json
from pathlib import Path
import unittest

from report_tuning import check

from tuning import SEQUENCE, digest, matches, summarize, workload


class TuningTests(unittest.TestCase):
    def test_controls(self):
        turns = list(workload())
        self.assertEqual(len(turns), 11)
        self.assertEqual([digest(t[1]) for t in turns[1:5]], [digest(t[1]) for t in turns[5:9]])
        self.assertEqual(turns[-1][2], SEQUENCE)
        self.assertFalse(matches("1 2 3", SEQUENCE))

    def test_bad_output_withholds_throughput(self):
        rows = [dict(name=name, sha256=digest(body), expected=expected, reply=expected,
                     prefill_ms=100, client_ms=240, wall_clock_ms=200, generate_ms=100, kv_cache_length=1200)
                for name, body, expected in workload()]
        rows[0]["client_ms"] = 5000
        rows[-1]["generate_ms"] = 1000
        samples = [dict(chip_power=50, gpu_mem_in_use=500), dict(chip_power=40, gpu_mem_in_use=900)]
        result = summarize(rows, samples)
        self.assertEqual(result["visible_tokens_s"], 62)
        self.assertEqual(result["vision_ms"]["client_ms"], 240)
        self.assertEqual(result["machine"], dict(chip_power=45, gpu_mem_in_use=900))
        rows[-1]["reply"] = "1"
        self.assertIsNone(summarize(rows, samples)["visible_tokens_s"])
        with self.assertRaises(ValueError):
            summarize(rows[1:], samples)

    def test_accepted_measurements(self):
        folder = Path(__file__).parent / "results/tuning"
        self.assertTrue((folder / "vision.json").is_file())
        for path in folder.glob("*.json"):
            if path.name != "pilot.json":
                with self.subTest(path=path.name):
                    check(json.loads(path.read_text()))
