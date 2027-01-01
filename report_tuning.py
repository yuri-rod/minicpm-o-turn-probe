import argparse
from dataclasses import asdict
import json
from pathlib import Path

from profiles import FLASH_REVISION, FLASH_TESTS, profiles
from tuning import CONFIG, MODEL, summarize


def check(data):
    spec = profiles[data["name"]]
    if data["requested"] != asdict(spec):
        raise ValueError("Changed profile")
    result = data["results"]
    if result["model"] != MODEL or result["config"] != CONFIG:
        raise ValueError("Unexpected model or sampling configuration")
    if summarize(result["turns"], result["telemetry"]) != result["summary"]:
        raise ValueError("Measurement mismatch")
    observed = data["observed"]
    if data["name"] in FLASH_TESTS:
        if observed["revision"] != FLASH_REVISION or observed["vision_flash"] != FLASH_TESTS[data["name"]]:
            raise ValueError("Wrong flash build or setting")
    if observed["vision"] != spec.mode or observed["tts_loaded"] != spec.speech_start:
        raise ValueError("Backend or speech mismatch")
    if (observed["n_ctx"], observed["n_batch"], observed["n_ubatch"], observed["kv"]) != (
            spec.context, spec.batch, min(128, spec.microbatch), [spec.cache] * 2):
        raise ValueError(f"Unexpected effective settings: {observed}")


def report(folder):
    print("| Run | Load s | First ms | Vision ms | Recall ms | Tokens/s | Chip W | GPU GiB | Score |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    paths = sorted(folder.glob("*.json"))
    if not paths:
        raise ValueError("No measurements")
    for path in paths:
        if path.name == "pilot.json":
            continue
        data = json.loads(path.read_text())
        check(data)
        if not data.get("activity", {}).get("accepted", True):
            continue
        s = data["results"]["summary"]
        m = s["machine"]
        first = data["results"]["turns"][0]["client_ms"]
        print(f"| [{path.stem}]({folder.as_posix()}/{path.name}) | {data['startup_s']:.2f} | {first:.0f} | "
              f"{s['vision_ms']['client_ms']:.0f} | {s['long_client_ms']:.0f} | {s['visible_tokens_s']} | "
              f"{m['chip_power']:.1f} | {m['gpu_mem_in_use'] / 2**30:.2f} | {s['correct']}/10 |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    report(parser.parse_args().directory)
