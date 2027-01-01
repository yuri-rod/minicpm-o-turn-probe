import argparse
from collections import Counter
import json
from pathlib import Path

from probe import CONFIG, MODEL, mixed_cases, normalized
from score import score
from tuning import digest

REVISION = "b615cabab0615dc8b2a3efdc798f4d094a2420ad"


def check(data, baseline):
    if data.get("accepted") is not True:
        raise ValueError("Excluded run")
    if (data["model"], data["revision"], data["mode"], data["config"]) != (
            MODEL, REVISION, baseline["mode"], CONFIG):
        raise ValueError("Unexpected configuration")
    groups = {"gateway": score(baseline), "control": {}, "ordered": {}}
    for (case, body, expected), old, control, ordered in zip(
            mixed_cases(), baseline["cases"], data["control"], data["ordered"], strict=True):
        content = [item["type"] for item in body["messages"][-1]["content"]]
        joint = ["joint"] if len(set(content)) > 1 else content[-1:]
        signature = (case, digest(body), expected)
        if (old["case"], old["request_sha256"], old["expected"]) != signature:
            raise ValueError(f"Baseline mismatch at {case}")
        for key, row, order in (("control", control, joint), ("ordered", ordered, content)):
            if (row["case"], row["request_sha256"], row["expected"]) != signature or row["order"] != order:
                raise ValueError(f"Input mismatch at {case}")
            reply = normalized(row["reply"])
            if row["correct"] != (expected == reply):
                raise ValueError(f"Score mismatch at {case}")
            if not 0 < row["submit_ms"] <= row["turn_ms"] <= row["context_and_turn_ms"] or row["kv_after"] <= 0:
                raise ValueError(f"Invalid measurement at {case}")
            if case == "warmup":
                continue
            counts = groups[key].setdefault(case.split("_")[0], Counter())
            counts.update(turns=1, correct=int(row["correct"]))
            if expected in ("MAPLE", "PIANO"):
                counts.update(code_present=int(expected in reply.split()))
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mode", choices=("metal", "hybrid"))
    args = parser.parse_args()
    folder = args.directory
    for mode in ([args.mode] if args.mode else ["metal", "hybrid"]):
        baseline = json.loads((folder / f"mixed-{mode}.json").read_text())
        data = json.loads((folder / "ordered" / f"{mode}.json").read_text())
        if mode != baseline["mode"]:
            raise ValueError("Mode mismatch")
        for key, groups in check(data, baseline).items():
            print(mode, key, sum(group["correct"] for group in groups.values()), "/45", json.dumps(groups))
