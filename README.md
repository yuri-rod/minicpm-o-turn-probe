# MiniCPM-o 5.5 turn-based input probe

Two solid colors and a one-word instruction expose two ways a turn can lose information. This is an independent client for the OpenBMB demo gateway. It creates its own JPEGs in memory. There are no input media files.

| Request | Expected | Metal and hybrid observations |
| --- | --- | --- |
| User text alone | MAPLE | MAPLE |
| Red image plus the same user text | MAPLE | Description of a red image without the code |
| Red image, instruction in system role | MAPLE | MAPLE inside model_answer tags |
| Separate red then blue images | RED BLUE | BLUE BLUE |
| Separate blue then red images | BLUE RED | RED RED |
| One image, red on the left | RED BLUE | RED BLUE |
| One image, blue on the left | BLUE RED | BLUE RED |

Both single-color checks passed. The two-image cases returned vision_slices 1. That field alone cannot establish what the model saw. Reversing the images changed the repeated color, and the single-image controls preserved both colors.

## Run locally

Use Python 3.12, libjpeg-turbo's cjpeg and websockets 17.4. Start the [OpenBMB demo](https://github.com/OpenBMB/MiniCPM-o-Demo/tree/696cd1f522389a6a0789eb4cea4daf018a527756) with the [C++ engine](https://github.com/OpenBMB/llama.cpp-omni/tree/b615cabab0615dc8b2a3efdc798f4d094a2420ad) and the [Q4_K_M model](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf/tree/002d2dcc2976b2a8619b6ee9d8fd6e9898a9557b). Use a dedicated idle worker. Each request starts a new turn-based session with TTS off. The client does not launch or reconfigure the server backend.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install websockets==17.4
.venv/bin/python -m unittest -v
.venv/bin/python probe.py --mode hybrid --gateway 8066 --worker 22465 --output local-hybrid.json
```

To compare, restart the server with Metal vision, then run the same command with `--mode metal --output local-metal.json`. Mode labels the record. Set it to match the actual server. The recorded runs used ports 18066 and 22466, context 16384, 99 requested GPU layers, seed 123, temperature 0, one image slice per image and a 28-token answer limit. The server used OMNI_O5_VPM_FLASH_ATTN=0. Hybrid mode used the 448 px Core ML vision encoder with CPU and Neural Engine scheduling. The language model stayed on Metal in both runs.

## Measurements

[Metal results](results/metal.json) and [hybrid results](results/hybrid.json) contain all ten responses per run. Each starts with a warmup excluded from medians and scores. The scorer keeps sequences of English letters and compares their uppercase order. Consequently the wrapped MAPLE is counted as a format failure. The two modes each scored 5 of 9 under this rule. These controls test request handling. They are too small to rank model quality.

The optional `--monitor` flag samples macmon on Apple Silicon every 400 ms. Chip, GPU and ANE power are whole-machine medians in watts. GPU memory is the peak sampled system value in bytes. Engine RSS is sampled separately if PROBE_ENGINE_PID is provided. RSS excludes part of the GPU allocation. Another workload overlapped the initial Metal trial on the M5 Pro. These telemetry values cannot establish an energy advantage for either backend. Hardware placement cannot be inferred from the mode label alone.

## Mixed input regression

Add `--suite mixed` and choose a separate output file, such as `--output local-mixed-hybrid.json`. The default suite is unchanged. Each mode gets one warmup followed by 45 independent turns.

* Two text-only controls ask for MAPLE or PIANO. Four controls place those instructions in the system role alongside one red or blue user image.
* Twenty turns put a user instruction in each possible position among one or two images, with both starting colors and both codes. The index in `user_rb_1_MAPLE` is the number of images preceding the text.
* Three single colors and four ordered red/blue pairs check color recognition and repetition. Two of those pairs contain identical images.
* Twelve turns compare all six permutations of red, blue and green as separate images and as one horizontal panel. The panel prompt names the reading direction.

The same scoring rule applies to both suites. Check for the requested code separately when a response contains extra text or tags. Keep timings from the two suites separate because the workloads differ.

### Recorded responses

[Metal](results/mixed-metal.json) and [hybrid](results/mixed-hybrid.json) each include every response. The table counts exact matches after normalization.

| Input | Metal | Hybrid |
| --- | ---: | ---: |
| Text alone | 2/2 | 2/2 |
| Code in system role plus one user image | 1/4 | 2/4 |
| Code in user role mixed with images | 0/20 | 0/20 |
| Single image, color question | 3/3 | 3/3 |
| Two separate images | 2/4 | 2/4 |
| Three separate images | 0/6 | 0/6 |
| One panel of three squares | 6/6 | 6/6 |

In both modes, 3 of 4 system-role replies included the code somewhere. None of the 20 mixed user replies included it. Changing where the text appeared made no difference.

All two-image replies repeated the last color, so the only passes were the two identical pairs. For three images, Metal repeated the last color in 6/6 turns and hybrid in 4/6. The two remaining hybrid replies both said Red Green Blue for inputs ending in red. Every three-image turn reported one vision slice. The panel control changes the layout and the instruction as well as the number of images.

Use `python score.py results/*.json` to recreate each request locally, check its SHA-256, recompute scores and verify warmup-excluded timing medians. The recorded JPEGs used libjpeg-turbo 3.2.2. Differences in JPEG bytes may change hashes. The checks need no server.

### Repeated basic runs

Four fresh workers ran the original suite in the following order. The suffixes identify runs within each backend. Each worker answered 5 of 9 correctly. No other supervised GPU job overlapped these runs. Background work outside the supervisor was possible. Timing and whole-chip power varied across repeats, and the faster backend changed between the two pairs.

| Order | Record | Engine median (ms) | Client median (ms) | Chip median (W) |
| ---: | --- | ---: | ---: | ---: |
| 1 | [Metal](results/metal-2.json) | 349.73 | 372.56 | 49.30 |
| 2 | [Hybrid](results/hybrid-1.json) | 426.46 | 448.16 | 86.25 |
| 3 | [Hybrid](results/hybrid-2.json) | 418.97 | 444.63 | 88.76 |
| 4 | [Metal](results/metal-3.json) | 437.54 | 464.99 | 61.28 |

The mixed suite ran during other work. Use those two records for response comparisons only.

For an exploratory paired comparison, use the four single-image and panel controls. The script requires identical correct replies and matching inputs. It returns hybrid minus Metal in milliseconds for each case and the median of those paired differences.

```sh
python score.py --paired results/metal-2.json results/hybrid-1.json
python score.py --paired results/metal-3.json results/hybrid-2.json
```

Median prefill differences were +50.51 ms and +26.37 ms. Median client differences were +77.47 ms and -2.00 ms. Prefill includes prompt processing beyond the vision encoder. These four controls were selected after inspecting the responses.

### Background activity checks

The follow-up ran the basic suite in fresh processes, with one warmup and nine scored turns each. Every included process scored 5/9. Before starting, the launcher required five consecutive idle checks, one second apart. It sampled other processes about twice per second during the run and checked the supervisor records afterward. It excluded runs with concurrent supervised work, detected media workers or another process at 100% CPU or more. Sampling can miss short overlaps.

| Order | Run | Prefill (ms) | Engine (ms) | Client (ms) | Chip (W) | GPU (W) | ANE (W) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | [Metal](results/screened-metal-q1-1.json) | 136.01 | 345.43 | 356.95 | 49.80 | 31.29 | 0.00 |
| 2 | [Hybrid](results/screened-hybrid-q2-1.json) | 164.91 | 370.81 | 383.81 | 41.91 | 25.96 | 1.10 |
| 3 | [Hybrid](results/screened-hybrid-q3-1.json) | 165.44 | 371.82 | 382.64 | 44.19 | 25.46 | 1.10 |
| 4 | [Metal](results/screened-metal-q4-2.json) | 139.66 | 338.45 | 359.30 | 44.26 | 30.40 | 0.00 |

Each column shows the median within a run. Power covers the whole machine. These short samples cannot establish energy per request or how this tradeoff changes on larger images.

After the third run, background video work delayed the final measurement by about five minutes. One attempt failed the activity check. The next passed. Both pairs favored Metal for engine time. Hybrid showed lower whole-chip power in both pairs, with just 0.07 W separating the second pair. With only two runs per mode, the size of any power benefit remains uncertain.

On four matching controls per pair, the median hybrid increases were 28.62 and 28.90 ms in prefill, 0.61 and 1.27 ms in generation, and 28.94 and 25.87 ms at the client. Each statistic is a median of per-case differences. The client includes more than engine time. One second-pair request finished 69.85 ms earlier at the hybrid client despite taking 33.59 ms longer inside the engine.

```sh
python score.py --paired results/screened-metal-q1-1.json results/screened-hybrid-q2-1.json
python score.py --paired results/screened-metal-q4-2.json results/screened-hybrid-q3-1.json
```

## Hardware tuning workload

Use `python tuning.py --gateway 8066 --worker 22465 --output local-run.json` with the pinned Apple Silicon stack and macmon on PATH. The workload uses the same fresh-session client, seed and model as the basic probe. Set PROBE_ENGINE_PID to the local server PID to include sampled process RSS. Keep local logs outside Git.

Start a fresh worker for each entry in [profiles.py](profiles.py). Pass the profile's `flags()` to llama-omni-server in addition to the checkpoint, port, `-ngl 99` and `--seed 123`. Keep OMNI_O5_VPM_FLASH_ATTN=0. For omni_init, set media_type=2, fc_mode=false, and use the profile's speech_start value for both use_tts and duplex_mode. Use vision_backend=metal for Metal. For hybrid, use vision_backend=coreml with the 448 px encoder and OMNI_COREML_COMPUTE_UNITS=ane. Both paths use Metal for the LLM. The original and original-hybrid controls start with speech synthesis enabled. All client turns request text output.

The first panel warms the model. Then the worker receives eight vision questions, one recall question with 1,152 filler words, and one fixed copying task. The repeated image controls measure consistency. They give four distinct inputs. The long case checks a larger prompt than the short vision turns. This is a synthetic correctness check and cannot establish general model quality.

The output sequence from 1 to 24 has 62 visible tokens under the pinned model. Verify using `llama-tokenize -m "$MODEL" --no-bos --no-escape --ids -p "$(seq -s ' ' 1 24)"`. The rate divides 62 by the server's generate_ms in seconds only when the returned text matches. It includes any server overhead in that interval. Vision medians exclude warmup and both text tasks. Power and peak memory span all scored turns and include activity outside the process. The client samples macmon at 400 ms intervals.

Use `python report_tuning.py results/tuning` to regenerate the table from the archived synthetic requests and macmon samples. The verifier recomputes hashes and medians, checks startup mode and compares the observed context, batch, microbatch and cache storage types to the profile. Thread counts are requested settings. Each load time ends when the worker registers with the gateway. The first request includes any session reinitialization. GPU GiB is the peak system GPU memory sample across the scored turns.

At 4,096 and 8,192 context tokens, the runtime allocated 80 and 160 MiB for the f16 KV cache. At 16,384 it allocated 320 MiB. The short vision controls showed no latency benefit from reducing the maximum context. The long case used about 1,200 entries, so performance near each context limit remains untested.

### Flash Attention comparison

Two profiles use a separate build of [OpenBMB 708c31d](https://github.com/OpenBMB/llama.cpp-omni/commit/708c31d78781122beb479906427fca6a6781583c). That revision guards the merger mask lookup when vision Flash Attention is enabled. Build the same llama-omni-server target with GGML_METAL and ENABLE_COREML enabled. Use `OMNI_O5_VPM_FLASH_ATTN=0` for flash-off and `OMNI_O5_VPM_FLASH_ATTN=1` for flash-on. Check the vision flash line in the server log. Language model Flash Attention remains automatic. Only compare on and off within this revision.

The fixed build completed all ten scored turns in each mode. Median engine latency was 335.90 ms with vision Flash Attention off and 335.63 ms with it on. Client medians were 346.04 and 358.66 ms respectively. The Metal vision compute buffer was 2,380.63 MiB in both logs. These short runs show the crash is resolved for this workload. They give no speed or memory reason to change the installed build. A first launch that coincided with Metal shader compilation was excluded before comparison.

### Starting directly in turn-based mode

The original setup initialized duplex speech and then switched to a text-only response. The engine loaded the LLM twice. Matching the startup mode to the first session reduced this to one load. Both paths still initialize the audio input encoder. All four confirmation workers returned 10/10. This is a startup improvement. Warm vision medians in the same pairs differed by less than 2 ms.

| Vision | Speech at startup | Ready (s) | First request (ms) | Warm vision median (ms) |
| --- | --- | ---: | ---: | ---: |
| Metal | On | 2.882 | 1907.62 | 346.90 |
| Metal | Off | 2.362 | 378.31 | 344.99 |
| Core ML | On | 2.545 | 1475.25 | 377.89 |
| Core ML | Off | 2.125 | 423.36 | 377.60 |

The Metal confirmation reversed the initial order. The hybrid comparison used a single pair. The first request is timed separately from worker startup. These are fresh processes on a running system with cached weights.

### Batch sizes

The engine confirmed 512, 1,024 and 2,048 logical batch sizes. Vision medians were 344.52, 347.02 and 342.41 ms. The recall prompt took 1205.36, 1200.92 and 1192.53 ms. The final LLM context reported a physical microbatch of 128 for every requested value (128, 256 or 512). The three microbatch rows repeat the same effective configuration. The original logical batch remains 2,048.

### KV cache

At 16,384 tokens, the engine allocated 320 MiB for F16, 170 MiB for Q8_0 and 90 MiB for Q4_0. Median vision latency was 342, 365 and 364 ms respectively. The quantized caches saved up to 230 MiB and both were slower in this pass. Keep F16. These settings change the key and value cache only. The model weights stayed the same.

### M5 Pro results

The Mac has 18 CPU cores, 20 GPU cores and 64 GiB of unified memory. Across 20 accepted starts, the workers passed all 200 scored synthetic turns. The same ten turns repeat on each start. The separate mixed-input probe covers failure cases outside this workload.

For short image requests, Metal had the lower warm client median in the confirmation runs (345 vs 378 ms). With Core ML vision, peak sampled system GPU memory was 3.35 GiB lower (21.83 vs 25.18 GiB). Both used Metal for the LLM. GPU allocation alone doesn't tell us how much unified memory the full pipeline saved.

Load ends at worker registration. First measures a separate warmup request. Vision is the median of eight warm client timings. Recall is one text request. Tokens/s uses the 62 visible tokens in the copying task. Chip power is the median for the whole chip. GPU memory is the highest system sample during scored turns. Each row links to its measurements.

| Run | Load s | First ms | Vision ms | Recall ms | Tokens/s | Chip W | GPU GiB | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [batch-1024](results/tuning/batch-1024.json) | 2.36 | 390 | 347 | 1201 | 64.1 | 47.5 | 25.18 | 10/10 |
| [batch-512](results/tuning/batch-512.json) | 2.37 | 385 | 345 | 1205 | 64.28 | 49.7 | 25.18 | 10/10 |
| [context-4096](results/tuning/context-4096.json) | 2.34 | 381 | 343 | 1196 | 64.11 | 46.7 | 24.96 | 10/10 |
| [context-8192](results/tuning/context-8192.json) | 2.35 | 379 | 344 | 1199 | 63.44 | 50.6 | 25.03 | 10/10 |
| [flash-off](results/tuning/flash-off.json) | 2.44 | 374 | 346 | 1197 | 64.56 | 45.8 | 25.26 | 10/10 |
| [flash-on](results/tuning/flash-on.json) | 2.44 | 378 | 359 | 1195 | 64.01 | 46.5 | 25.18 | 10/10 |
| [hybrid-confirm](results/tuning/hybrid-confirm.json) | 2.12 | 423 | 378 | 1202 | 64.51 | 44.1 | 21.83 | 10/10 |
| [hybrid](results/tuning/hybrid.json) | 2.19 | 424 | 376 | 1201 | 63.17 | 44.6 | 21.79 | 10/10 |
| [micro-128](results/tuning/micro-128.json) | 2.36 | 381 | 344 | 1198 | 63.92 | 49.2 | 25.14 | 10/10 |
| [micro-256](results/tuning/micro-256.json) | 2.37 | 382 | 343 | 1195 | 64.17 | 49.6 | 25.14 | 10/10 |
| [original-confirm](results/tuning/original-confirm.json) | 2.88 | 1908 | 347 | 1195 | 64.34 | 46.9 | 25.18 | 10/10 |
| [original-hybrid-confirm](results/tuning/original-hybrid-confirm.json) | 2.54 | 1475 | 378 | 1203 | 64.58 | 44.0 | 21.83 | 10/10 |
| [original](results/tuning/original.json) | 3.04 | 1902 | 347 | 1191 | 64.19 | 45.8 | 25.19 | 10/10 |
| [q4_0](results/tuning/q4_0.json) | 2.35 | 650 | 364 | 1218 | 62.26 | 48.7 | 24.92 | 10/10 |
| [q8_0](results/tuning/q8_0.json) | 2.36 | 680 | 365 | 1220 | 61.83 | 47.3 | 25.00 | 10/10 |
| [threads-12](results/tuning/threads-12.json) | 2.35 | 379 | 344 | 1191 | 63.02 | 50.1 | 25.15 | 10/10 |
| [threads-6](results/tuning/threads-6.json) | 2.36 | 383 | 342 | 1194 | 63.29 | 45.9 | 25.30 | 10/10 |
| [threads-8](results/tuning/threads-8.json) | 2.35 | 378 | 344 | 1193 | 64.32 | 49.1 | 25.15 | 10/10 |
| [vision-confirm](results/tuning/vision-confirm.json) | 2.36 | 378 | 345 | 1197 | 64.36 | 48.4 | 25.18 | 10/10 |
| [vision](results/tuning/vision.json) | 2.30 | 383 | 342 | 1193 | 64.91 | 47.1 | 25.19 | 10/10 |

### Mixed-input regression check

The original nine scored cases ran again with speech synthesis and duplex mode off at startup. [Metal](results/startup-metal.json) and [Core ML vision](results/startup-hybrid.json) each loaded the LLM once and scored 5/9. Request hashes and per-case scores matched the original runs. Both workers omitted the user code on the image-plus-text turn, returned the system code wrapped in tags and repeated the last color for both two-image orders. Both combined panels passed. The startup change leaves these failures unresolved.

## Ordered prefill experiment

The [Metal measurements](results/ordered/metal.json) compare two ways of submitting the same 45 synthetic requests plus a warmup directly to libomni at `b615cab`. This bypasses the gateway. To reproduce the comparison, use the same model and sampling flags as above, including `--temp 0 --seed 123`. Load the weights once with omni_models_load, create a fresh omni_init_from_models context per turn and use the server's no-TTS system template with the original roles. Set n_parallel to 1. Send stream_prefill at index 0 with the system template. Start user inputs at index 1.

* The joint control sends a single stream_prefill with the last still and any user text together.
* The ordered path walks the original user content array. Send one stream_prefill per item with either a JPEG path or the original text. Increment the index for each item. Keep one slice per JPEG. Both paths call stream_decode once with a 28-token limit.

Alternate which path goes first, starting with the control for warmup. turn_ms covers system prefill through decode. submit_ms stops when the last call returns and can exclude queued work. context_and_turn_ms includes context creation. None of these measures gateway latency.

**The first Metal result is withdrawn.** The runner returned a reply despite three failed llama_decode calls during turn 75. The first hybrid run stopped on a Metal command buffer error. No totals from these runs are valid for comparison.

For the rerun, initialize prefill_done to false before the first prefill of each new native context. The runner checks the engine log for failed evaluations, incomplete image counts and any prefill completion logged after decode started. Its raw logs stay local. The offline verifier checks the archived request hashes, item types in submission order and scores against the original suite.

The [Core ML vision rerun](results/ordered/hybrid.json) completed 92 decodes including warmups. The archived gateway and joint control scored 15/45 each. Ordered prefill scored 43/45, including all 20 mixed user questions, four pairs and six triples. Both misses were system-only instructions. Check with `python report_ordered.py results --mode hybrid`.

The replacement [Metal run](results/ordered/metal.json) completed 92 decodes, with vision Flash Attention off. In each backend's rerun, all 116 JPEG digests matched the filenames in the engine log in order. The two warmups per backend count toward decodes only. Use `python report_ordered.py results` to recompute the comparison.

| Backend | Archived gateway | Joint control | Ordered |
| --- | ---: | ---: | ---: |
| Metal | 14/45 | 14/45 | 42/45 |
| Core ML vision | 15/45 | 15/45 | 43/45 |

Across both backends the ordered path recovered the requested word on all 40 mixed user turns and the color sequence on all 20 separate-image turns. All five remaining misses were system-only code instructions paired with an image. The word requests can be answered without interpreting the colors. The sequence requests use a system instruction. These scores establish input handling on the specified tests. They don't establish general visual reasoning accuracy.
