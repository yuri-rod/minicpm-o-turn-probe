from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Profile:
    mode: str = "metal"
    threads: int = 4
    context: int = 16384
    batch: int = 2048
    microbatch: int = 512
    cache: str = "f16"
    speech_start: bool = False

    def flags(self):
        return ["-t", str(self.threads), "-c", str(self.context), "-b", str(self.batch),
                "-ub", str(self.microbatch), "-ctk", self.cache, "-ctv", self.cache, "-lv", "4"]


FLASH_REVISION = "708c31d78781122beb479906427fca6a6781583c"
FLASH_TESTS = {"flash-off": False, "flash-on": True}
base = Profile()
profiles = {
    "original": replace(base, speech_start=True),
    "vision": base,
    **dict.fromkeys(FLASH_TESTS, base),
    "hybrid": replace(base, mode="hybrid"),
    "original-hybrid": replace(base, mode="hybrid", speech_start=True),
    **{f"threads-{n}": replace(base, threads=n) for n in (6, 8, 12)},
    **{f"context-{n}": replace(base, context=n) for n in (4096, 8192)},
    **{f"batch-{n}": replace(base, batch=n) for n in (512, 1024)},
    **{f"micro-{n}": replace(base, microbatch=n) for n in (128, 256)},
    **{cache: replace(base, cache=cache) for cache in ("q8_0", "q4_0")},
}
