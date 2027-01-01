import json
from pathlib import Path
import unittest

from report_ordered import check


class OrderedResultTests(unittest.TestCase):
    def test_records_and_corruption(self):
        folder = Path(__file__).parent / "results"
        if not folder.exists():
            folder = folder.parent.parent / "registry/experiments"
        records = sorted((folder / "ordered").glob("*.json"))
        self.assertTrue(records)
        for path in records:
            with self.subTest(mode=path.stem):
                baseline = json.loads((folder / f"mixed-{path.stem}.json").read_text())
                data = json.loads(path.read_text())
                if data.get("accepted") is False:
                    with self.assertRaisesRegex(ValueError, "Excluded"):
                        check(data, baseline)
                    continue
                with self.assertRaisesRegex(ValueError, "Excluded"):
                    check(dict(data, accepted=False), baseline)
                groups = check(data, baseline)
                for counts in groups.values():
                    self.assertEqual(sum(row["turns"] for row in counts.values()), 45)
                row = next(x for x in data["ordered"] if x["case"] == "user_rb_1_MAPLE")
                self.assertEqual(row["order"], ["image", "text", "image"])
                for key, bad in (("order", ["image"]), ("request_sha256", ""), ("correct", not row["correct"])):
                    value = row[key]
                    row[key] = bad
                    with self.assertRaises(ValueError):
                        check(data, baseline)
                    row[key] = value
