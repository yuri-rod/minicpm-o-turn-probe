import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import time

from probe import CONFIG, MODEL, cases, normalized, predict, request, telemetry

SEQUENCE = " ".join(map(str, range(1, 25)))
VISIBLE_TOKENS = 62


def workload():
    controls = [row for row in cases() if row[0].startswith(("single_", "panel_"))]
    yield "warmup", controls[0][1], controls[0][2]
    for cycle in (1, 2):
        for name, body, label in controls:
            yield f"{name}_{cycle}", body, label
    yield "long", request([], "Remember the label MAPLE. " + "x " * 1152 +
                          "What was the label? Reply with the label alone."), "MAPLE"
    body = request([], "Copy exactly this line with no additional text or punctuation.\n" + SEQUENCE)
    body["generation"]["max_new_tokens"] = 80
    yield "sequence", body, SEQUENCE


def digest(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def matches(reply, expected):
    return reply.strip() == SEQUENCE if expected == SEQUENCE else normalized(reply) == expected


def summarize(rows, samples):
    if not samples:
        raise ValueError("No macmon samples")
    for row, (name, body, label) in zip(rows, workload(), strict=True):
        if (row["name"], row["sha256"], row["expected"]) != (name, digest(body), label):
            raise ValueError(f"Workload changed at {name}")
    images = rows[1:9]
    sequence = rows[-1]
    good = [matches(row["reply"], row["expected"]) for row in rows[1:]]
    return dict(correct=sum(good), vision_correct=sum(good[:8]), long_correct=good[-2],
                sequence_correct=good[-1], long_kv=rows[-2]["kv_cache_length"],
                long_client_ms=rows[-2]["client_ms"],
                visible_tokens_s=round(1000 * VISIBLE_TOKENS / sequence["generate_ms"], 2) if good[-1] else None,
                vision_ms={key: round(median(r[key] for r in images), 2)
                           for key in ("client_ms", "wall_clock_ms", "prefill_ms", "generate_ms")},
                samples=len(samples), machine={k: round((median if k.endswith("power") else max)
                    (s[k] for s in samples), 4) for k in samples[0]})


async def run(args):
    rows = []
    samples = []
    monitor = None
    turns = list(workload())
    try:
        for name, body, label in turns:
            if len(rows) == 1:
                monitor = asyncio.create_task(telemetry(samples, os.getenv("PROBE_ENGINE_PID")))
            start = time.monotonic()
            reply, metrics = await predict(body, args.gateway, args.worker)
            elapsed = round((time.monotonic() - start) * 1000, 2)
            rows.append(dict(name=name, sha256=digest(body), expected=label, reply=reply, client_ms=elapsed,
                             **{key: metrics[key] for key in ("wall_clock_ms", "prefill_ms", "generate_ms",
                                                            "kv_cache_length")}))
    finally:
        if monitor:
            monitor.cancel()
            try:
                await monitor
            except asyncio.CancelledError:
                pass
    data = dict(model=MODEL, config=CONFIG, turns=rows, telemetry=samples, summary=summarize(rows, samples))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(args.output)
    print(json.dumps(data["summary"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gateway", type=int, default=int(os.getenv("CONTINUITY_GATEWAY", 18066)))
    parser.add_argument("--worker", type=int, default=int(os.getenv("CONTINUITY_WORKER", 22466)))
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
