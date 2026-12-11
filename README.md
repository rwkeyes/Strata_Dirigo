# Strata_Dirigo — release 0.2.29

Dirigo Agents' fork of [Strata](https://github.com/Niko1221/Strata) (MIT), based on upstream tag
**`v0.2.29`** (engine **strata-inkling 0.1.74**). **Source only** — no engine binaries, no model weights.
Upstream's own README (build, hardware, setup) is preserved at [`docs/UPSTREAM-README.md`](docs/UPSTREAM-README.md).

The engine, kernels, GGUF/`.strata` formats and quantisation are upstream's. This release carries a set of
server-side levers plus two engine-side changes; with none of them enabled the server behaves as stock v0.2.29.

## How it differs from stock v0.2.29

| difference | what it does | control | default |
| --- | --- | --- | --- |
| **SK3 expert-GEMV LUT** | the 3-bit S3_K weight decode in the two hot expert kernels (`.strata` models on HIP) goes through a 64-entry shared-memory table instead of ~6 integer ops per weight. Bit-identical output | compile-time, `engine/src/inkling2/hip/ink_hip_codecs.hip.h` | in the fork's HIP build |
| **GPU choice from `/dev/kfd`** | reads the topology directly (no `strata-device` subprocess, no 60 s timeout) and judges a card against the component manifest's own arches | `serve/server.py` (`hip_auto_devices`) | on |
| **Thinking policy** | suppresses the private scratchpad for requests that want a short direct answer; anything that must compute keeps it | `--thinking-policy` | off |
| **Conversation router** | a run of single-shot prompts gets the cache off; a conversation gets prefix reuse back | `--conv-route off\|shadow\|on` | `shadow` |
| **Per-request speculation window** | lets a request ask for a narrower draft window | `--spec-window`, `--spec-window-needle-min` | `0` (off) |
| **Code sampling profile** | per-request sampler for code-shaped prompts | `--code-tune`, config `code_tune` | `off` |
| **Live tuning API** | read and change engine settings without a restart | `GET /v1/tuning`, `POST /v1/tune` | answers; applies only where the engine has a TUNE channel |
| **Shadow autotuner** | measures candidate settings, proposes, never applies on its own | `--auto-tune` | shadow |
| **Per-model settings table** | applies the levers only to the model and box they were measured on | `serve/server.py` | on |

**Two of these reach our own model.** `strata-inkling` has no engine TUNE channel and no per-request
`spec=`, so the router, the speculation window, the code profile and the tuner are inert on an Inkling
deployment — they are live for the engines they were written for (the Qwen/llama line). On Inkling the
functional delta is the thinking policy, the `/dev/kfd` device choice and the LUT.

## Build

One script, three backends, architecture on the command line:

```bash
git clone https://github.com/rwkeyes/Strata_Dirigo && cd Strata_Dirigo

# AMD (gfx1100 and friends): one fat binary carrying gfx1100;gfx1101;gfx1102;gfx1103;gfx1150
tools/dirigo/dirigo-build.sh --backend hip

# NVIDIA: one fat binary for sm_86;sm_89;sm_120, AVX1-safe host code
tools/dirigo/dirigo-build.sh --backend cuda --archs "86;89;120" --isa-floor avx

# Intel Arc: AOT for bmg-g31 (builds the generic `strata` engine; see "what this is not")
tools/dirigo/dirigo-build.sh --backend sycl --aot bmg-g31 --target strata
```

The script prints the artifact's `--version`, its embedded device images and its `RUNPATH`, because a
build that produced the wrong architecture otherwise looks identical.

Verified in this release: HIP — 28,024,648 B, five offload bundles, `RUNPATH=$ORIGIN`; CUDA —
49,326,936 B with `sm_120 ×3, sm_89, sm_86` in one file, **run** on an RTX 4070 and an RTX 3060 from a
build made on a 5060 Ti.

A CUDA binary is not portable on its own: ship the build's `libcudart.so.12` beside it, or the loader on
the target may pick an older one from `/usr/lib` and fail on `cudaGetDriverEntryPointByVersion`.

## Serve

```bash
python3 terminal/serve/server.py --engine strata --config my-model.json --port 8080
```

with a config whose `exe` is either a component reference (`component:strata-inkling`) or a path to the
binary you built, and whose `args` are the engine's own:

```json
{ "exe": "/path/to/strata-inkling",
  "args": ["--native", "/models/Inkling-2-Mini-SQ-10-abliterated.strata",
           "--max-context", "65536", "--vram-experts-gb", "8.06",
           "--parallel", "2", "--draft", "auto"] }
```

## Options

Server-side, the ones this fork adds (all default off unless the table above says otherwise):

| flag | meaning |
| --- | --- |
| `--thinking-policy` | classify each request and skip the scratchpad when the answer is short and direct |
| `--conv-route off\|shadow\|on` | conversation-vs-single-shot routing; `shadow` classifies and logs only |
| `--spec-window N` / `--spec-window-needle-min N` | per-request draft window, clamped by the engine to its startup value |
| `--code-tune` / config `code_tune` | per-request code sampling profile (must be a dict in the config) |
| `--auto-tune` | shadow autotuner; never applies a change by itself |
| `GET /v1/tuning`, `POST /v1/tune` | read lever state / apply keys in place |
| `--conversation-cache-mib`, `--conversation-cache-min-tokens` | conversation-cache sizing |

Engine flags are upstream's (`--help` on the binary); the fork adds none.

## Performance

Measured on an **RX 7900 XTX (gfx1100)**, `Inkling-2-Mini-SQ-10-abliterated.strata`, both arms built from
the same tree and tag, one engine at a time with the GPU otherwise idle.

**Real serving lane** — server, `--draft auto`, 508-token prompt, 257 tokens generated, two separate
model loads per arm:

| engine | rep 1 | rep 2 |
| --- | ---: | ---: |
| stock v0.2.29 | 108.7 tok/s | 105.4 tok/s |
| **this fork** | **119.4 tok/s** | **116.1 tok/s** |

**+10 % decode**, ranges non-overlapping, output bit-identical.

**Engine micro-benchmark** (`--bench`, no speculation, synthetic prompt):

| lane | stock | fork |
| --- | ---: | ---: |
| decode, 512 tok | 80.0 tok/s | 79.5 tok/s |
| decode, 10,240 tok | 68.9 tok/s | 68.5 tok/s |

Parity. The two lanes disagree because only the serving lane drives the per-token expert GEMV pair the
LUT rewrote; the synthetic bench spends its time elsewhere. Do not quote the micro-benchmark as the
fork's speed and do not quote the serving number as a kernel-wide gain.

Full detail, including the SYCL build and the failures that shaped it: [`docs/dirigo/COMPARISON.md`](docs/dirigo/COMPARISON.md)
and [`docs/dirigo/ARCH-MATRIX.md`](docs/dirigo/ARCH-MATRIX.md).

### Other machines and backends

**Arc Pro B70 (SYCL), Qwen3.8 IQ1_M pack, 543-token prompt, 257 tokens generated.** Six reps per arm,
same server, same config, same flags, only the engine binary swapped:

| engine | decode, six reps | mean |
| --- | --- | ---: |
| v0.2.21 (the previously deployed engine) | 74.4 · 76.0 · 76.9 · 73.7 · 82.5 · 90.4 | 79.0 tok/s |
| this release (v0.2.29) | 72.5 · 74.4 · 81.3 · 81.4 · 77.9 · 79.5 | 78.0 tok/s |

Prefill ~570 tok/s on both. **Parity, and that is the expected result**: no SYCL kernel changed — the
SK3 LUT is HIP-only. The ±8 tok/s spread inside an arm is an order larger than the 1 tok/s gap between
them, so this is a tie, not a win or a regression.

**RTX 5060 Ti (CUDA, sm_120), Inkling-2-Mini IQ4_NL — 17.6 GB of weights on a 16 GB card.** Best run
**275 ppts prefill / 33.2 tok/s decode** at 512 tokens; across six runs of the *same two binaries* decode
ranged **8.5–33.2 tok/s** and prefill **42–275**. 32.7 tok/s lands exactly on the engine's own measured
CPU expert lane (29.3 ms/token), so this box is expert-lane bound, and the spread tracked run order
rather than which binary ran. **No fork-vs-stock claim is made on this machine.** What it establishes is
architecture coverage: the same 49 MB file carries `sm_120`, `sm_89` and `sm_86`, and executed on all
three — 5060 Ti here, and 336.8 prefill / 34.0 decode on an RTX 4070 (`sm_89`) and 338.3 / 32.6 on an
RTX 3060 (`sm_86`) from a binary built on the 5060 Ti's machine.

A note on why the CUDA numbers are so much lower than the HIP ones: neither the LUT nor a CUDA kernel is
the issue — the 4070/3060 pair runs with experts spilling to the CPU lane too (46.1 vs 93.3 ms/token,
i.e. 21.7 vs 10.7 tok/s for the lane choice). Those figures prove the images execute; they are not a
GPU speed claim.

## What this is not

- **No binaries and no weights.** Source only; build it or use upstream's packaging.
- **`strata-inkling` has no SYCL backend.** The SYCL project builds the generic `strata` engine, so an
  Arc-class box cannot serve an Inkling model from this tree.
- **The SK3 LUT is HIP-only and has no CUDA analogue** — the CUDA GGUF decode already maps four nibbles
  per byte permute through a constant table and feeds `dp4a`, so there is nothing to remove there.
- **The TUNE-dependent levers do nothing on Inkling.** Said again here because it is the easiest thing to
  over-claim from the feature table.
- Tested state: `terminal/serve` full suite, 2,810 tests, 27 skipped, one failure that is upstream's
  (`test_telemetry_adl.test_reader_choice`, an ADL/Windows reader test on Linux; it fails identically on
  the pristine tag).

## Licence

Upstream Strata is MIT; this fork keeps that licence and its notices. See [`LICENSE`](LICENSE).
