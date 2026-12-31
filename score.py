import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

from probe import CONFIG, MODEL, cases, mixed_cases, normalized


def score(data):
    suite = {"basic": cases, "mixed": mixed_cases}[data.get("suite", "basic")]
    if data["config"] != CONFIG or data["model"] != MODEL or data["mode"] not in ("metal", "hybrid"):
        raise ValueError("Unexpected run configuration")
    groups = {}
    for (name, body, expected), row in zip(suite(), data["cases"], strict=True):
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if (name, expected, digest) != (row["case"], row["expected"], row["request_sha256"]):
            raise ValueError(f"Request mismatch at {name}. Check the inputs and cjpeg version.")
        answer = normalized(row["reply"])
        if row["correct"] != (answer == expected):
            raise ValueError(f"Scoring mismatch at {name}")
        if name == "warmup":
            continue
        group = name.split("_")[0]
        counts = groups.setdefault(group, Counter())
        counts.update(turns=1, correct=int(answer == expected))
        if expected in ("MAPLE", "PIANO"):
            counts.update(code_present=int(expected in answer.split()))
        if group in ("pair", "two", "triple"):
            colors = expected.split()
            counts.update(last_color_repeated=int(answer.split() == [colors[-1]] * len(colors)))
    if sum(values["correct"] for values in groups.values()) != data["correct"]:
        raise ValueError("Score total mismatch")
    for field in ("prefill_ms", "wall_clock_ms", "client_ms"):
        if round(median(row[field] for row in data["cases"][1:]), 2) != data["median_ms"][field]:
            raise ValueError(f"Median mismatch for {field}")
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, nargs="+")
    for path in parser.parse_args().results:
        print(path.name, json.dumps(score(json.loads(path.read_text()))))
