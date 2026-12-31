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


def paired(metal, hybrid):
    for data, mode in ((metal, "metal"), (hybrid, "hybrid")):
        if data["mode"] != mode or data.get("suite", "basic") != "basic":
            raise ValueError("Use a basic Metal run followed by a basic hybrid run")
        score(data)
    differences = {}
    fields = ("prefill_ms", "generate_ms", "wall_clock_ms", "client_ms")
    for a, b in zip(metal["cases"], hybrid["cases"], strict=True):
        if not a["case"].startswith(("single_", "panel_")):
            continue
        if not a["correct"] or a["reply"] != b["reply"]:
            raise ValueError(f"Control responses differ at {a['case']}")
        differences[a["case"]] = {key: b[key] - a[key] for key in fields}
    return {key: dict(median_delta_ms=round(median(row[key] for row in differences.values()), 2),
                      per_case_ms={case: round(row[key], 2) for case, row in differences.items()})
            for key in fields}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    if args.paired:
        if len(args.results) != 2:
            parser.error("--paired needs one Metal and one hybrid result")
        print(json.dumps(paired(*(json.loads(path.read_text()) for path in args.results)), indent=2))
    else:
        for path in args.results:
            print(path.name, json.dumps(score(json.loads(path.read_text()))))
