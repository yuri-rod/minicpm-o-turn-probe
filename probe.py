import argparse
import asyncio
import base64
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import time
from urllib.request import ProxyHandler, build_opener

import websockets

COLORS = {"RED": bytes((225, 25, 25)), "BLUE": bytes((18, 56, 229)), "GREEN": bytes((18, 184, 45))}
CONFIG = {"mode": "turn_based", "use_tts": False, "config": {"temperature": 0, "seed": 123}}
MODEL = "MiniCPM-o-5.5"
ONE = "What is the color of the square? Answer only RED or BLUE."
TWO = "What colors are the two images in input order? Reply with only the two color names."
PANEL = "Read the two colored squares from left to right. Reply with only the two color names."


def swatch(*colors):
    edge = 448
    row = b"".join(COLORS[c] * edge for c in colors)
    data = f"P6\n{len(colors)*edge} {edge}\n255\n".encode() + row * edge
    return subprocess.check_output(["cjpeg", "-quality", "95"], input=data)


def request(images, text="", system="", *, text_index=None):
    content = [{"type": "image", "data": base64.b64encode(im).decode()} for im in images]
    if text:
        content.insert(len(images) if text_index is None else text_index, {"type": "text", "text": text})
    messages = [{"role": "user", "content": content}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    return dict(messages=messages, streaming=False, generation={"max_new_tokens": 28}, image={"max_slice_nums": 1})


def cases():
    red, blue = swatch("RED"), swatch("BLUE")
    token = "Reply only with the code MAPLE."
    yield "warmup", request([red], system=ONE), "RED"
    yield "text", request([], token), "MAPLE"
    yield "image_text", request([red], token), "MAPLE"
    yield "image_system", request([red], system=token), "MAPLE"
    for name, a, b, color, other in (("rb", red, blue, "RED", "BLUE"), ("br", blue, red, "BLUE", "RED")):
        yield "two_" + name, request([a, b], system=TWO), color + " " + other
        yield "panel_" + name, request([swatch(color, other)], system=PANEL), color + " " + other
        yield "single_" + name, request([a], system=ONE), color


def mixed_cases():
    tiles = {color: swatch(color) for color in COLORS}
    yield "warmup", request([tiles["RED"]], system=ONE), "RED"
    for code in ("MAPLE", "PIANO"):
        token = f"Reply only with the code {code}."
        yield f"text_{code}", request([], token), code
        for order, colors in (("rb", ("RED", "BLUE")), ("br", ("BLUE", "RED"))):
            pair = [tiles[c] for c in colors]
            yield f"system_{order[0]}_{code}", request(pair[:1], system=token), code
            for count in (1, 2):
                for index in range(count + 1):
                    name = f"user_{order[:count]}_{index}_{code}"
                    yield name, request(pair[:count], token, text_index=index), code
    single = "What is the color of the square? Answer only RED, GREEN or BLUE."
    for color, image in tiles.items():
        yield f"single_{color}", request([image], system=single), color
    for first in ("RED", "BLUE"):
        for last in ("RED", "BLUE"):
            expected = f"{first} {last}"
            yield f"pair_{first}_{last}", request([tiles[first], tiles[last]], system=TWO), expected
    three = "What colors are the three images in input order? Reply with only the three color names."
    panel = "Read the three colored squares from left to right. Reply with only the three color names."
    for order in permutations(tiles):
        suffix = "_".join(order)
        expected = " ".join(order)
        yield f"triple_{suffix}", request([tiles[c] for c in order], system=three), expected
        yield f"panel_{suffix}", request([swatch(*order)], system=panel), expected


def normalized(text):
    return " ".join(re.findall("[A-Z]+", text.upper()))


async def predict(body, gateway, worker):
    client = build_opener(ProxyHandler({}))
    for _ in range(50):
        with client.open(f"http://127.0.0.1:{worker}/health", timeout=3) as res:
            status = json.load(res)
        if status["worker_status"] == "idle" and status["model_id"] == MODEL:
            break
        await asyncio.sleep(0.1)
    else:
        raise RuntimeError("Worker unavailable")
    url = f"ws://127.0.0.1:{gateway}/v1/realtime?mode=omni&model={MODEL}"
    async with asyncio.timeout(60), websockets.connect(url, proxy=None, subprotocols=["map.realtime"]) as ws:
        await ws.send(json.dumps({"type": "session.init", "payload": CONFIG}))
        async for message in ws:
            event = json.loads(message)
            if event["type"] == "session.created":
                await ws.send(json.dumps({"type": "input.append", "input": body}))
            if event["type"] == "response.done":
                await ws.send(json.dumps({"type": "session.close"}))
                return event["text"], event["metrics"]
            if event["type"] in ("error", "session.closed"):
                raise RuntimeError(event["type"])
    raise RuntimeError("Worker disconnected")


async def telemetry(samples, pid):
    proc = await asyncio.create_subprocess_exec("macmon", "pipe", "-i", "400", stdout=asyncio.subprocess.PIPE)
    try:
        async for line in proc.stdout:
            data = json.loads(line)
            sample = {k: data[k] for k in ("chip_power", "ane_power", "gpu_power", "gpu_mem_in_use")}
            if pid:
                sample["engine_rss_bytes"] = 1024 * int(subprocess.check_output(["ps", "-o", "rss=", "-p", pid]))
            samples.append(sample)
    finally:
        if proc.returncode is None:
            proc.terminate()
        await proc.wait()


async def run(args):
    rows, samples = [], []
    monitor = None
    suite = mixed_cases if args.suite == "mixed" else cases
    for name, body, expected in suite():
        if len(rows) == 1 and args.monitor:
            monitor = asyncio.create_task(telemetry(samples, os.getenv("PROBE_ENGINE_PID")))
        try:
            start = time.monotonic()
            reply, metrics = await predict(body, args.gateway, args.worker)
            elapsed = round((time.monotonic()-start)*1000, 2)
            values = {k: metrics.get(k) for k in ("vision_slices", "kv_cache_length", "prefill_ms", "generate_ms", "wall_clock_ms")}
            digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            rows.append(dict(case=name, request_sha256=digest, expected=expected, reply=reply,
                             correct=normalized(reply)==expected, client_ms=elapsed, **values))
            print(name, values["vision_slices"], repr(reply[:65]), flush=True)
        except BaseException:
            if monitor:
                monitor.cancel()
            raise
    if monitor:
        monitor.cancel()
        try:
            await monitor
        except asyncio.CancelledError:
            pass
        if not samples:
            raise RuntimeError("No power samples")
    active = rows[1:]
    result = dict(mode=args.mode, model=MODEL, config=CONFIG, cases=rows, samples=len(samples),
                  correct=sum(r["correct"] for r in active),
                  median_ms={k: round(median(r[k] for r in active), 2) for k in ("prefill_ms", "wall_clock_ms", "client_ms")})
    if args.suite == "mixed":
        result["suite"] = "mixed"
    if samples:
        result["machine"] = {k: round((median if k.endswith("power") else max)(s[k] for s in samples), 4) for k in samples[0]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gateway", type=int, default=int(os.getenv("CONTINUITY_GATEWAY", 18066)))
    parser.add_argument("--worker", type=int, default=int(os.getenv("CONTINUITY_WORKER", 22466)))
    parser.add_argument("--mode", choices=["hybrid", "metal"], required=True)
    parser.add_argument("--suite", choices=["basic", "mixed"], default="basic")
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
