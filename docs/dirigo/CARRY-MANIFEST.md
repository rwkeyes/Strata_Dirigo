# Carry manifest — every change, how it is gated, what it is worth

Status legend: **KEPT** = in `port/0.2.29`; **NEW** = added 2026-12-09; **MISSING** = live on a box
but absent from the branch; **BLOCKED** = measured but not carried.

| ID | change | files | kind | gating | arch scope | evidence | status |
|---|---|---|---|---|---|---|---|
| C1 | prompt classifier (`short_answer` / thinking decisions) | `terminal/serve/prompt_kind.py`, `test_prompt_kind.py` | serve | config `--thinking-policy`, `--short-answer` | all | classifier tests | KEPT |
| C2 | thinking policy: skip thinking on direct-answer prompts | `terminal/serve/server.py` | serve | `--thinking-policy` (opt-in) | all | prior notes: 0/6 → 5/6 answers at a 24-token budget, 0.72 → 0.50 s wall | KEPT |
| C3 | short-answer policy (spec depth by prompt shape) | `terminal/serve/server.py`, `test_short_spec.py` | serve | `--short-answer` | all | **prior notes: −5.8 % on the 32-token code lane** → keep the code, default OFF | KEPT |
| C4 | per-request draft depth + lookup off | `engine/src/program/generate.cpp`, `engine/sycl/src/program/generate.cpp`, server | engine + serve | request fields `spec=`, `lookup=` | **generic `strata` engine only** — not linked into `strata-inkling` (see below) | engine-level; needs per-arch re-measure | KEPT |
| C5 | conversation-cache routing | `terminal/serve/conv_router.py`, `test_conv_router.py`, server | serve + engine TUNE | `--conv-route on` | all | needs the engine's TUNE channel | KEPT |
| C6 | autotune (shadow tuner) | `terminal/serve/autotune.py` (731), `test_autotune.py` | serve | config `code_tune` = dict | all | shadow mode only; never promotes silently | KEPT |
| C7 | code-lane tuning | `terminal/serve/server.py`, `test_code_tune.py` | serve | config `code_tune` (dict, not string) | all | — | KEPT |
| C8 | PLE parity kernels | `engine/src/kernels/ple_parity.cpp`, `engine/sycl/src/kernels/ple_parity.cpp` | engine | compile-time | HIP + SYCL | parity fixtures in ctest | KEPT |
| C9 | SYCL prompt-attention parity | `engine/sycl/src/kernels/qsa_prompt_attn_parity.cpp` | engine | compile-time | SYCL only | ctest | KEPT |
| C10 | fork dev targets (`strata-device/load/concurrent/overlap`) + guarded re-add | `engine/CMakeLists.txt` | build | compile-time | HIP + CUDA (SYCL gets them unguarded) | the server's AMD auto-choice shells out to `strata-device --list-devices` | KEPT |
| C11 | HIP `alignas` fix for two expert-decode staging arrays | `engine/src/kernels/cuda/iq_kernels.cu` | build fix | compile-time | HIP (`__HIPCC__`) | without it HIP clang rejects the TU; CUDA path unchanged | KEPT |
| C12 | SK3 expert-GEMV LUT (64-entry LDS table) | `engine/src/inkling2/hip/ink_hip_codecs.hip.h` | engine | compile-time | HIP, gfx11 (measured gfx1100) | **bit-identical** (md5 `df20cf84…`), w13 48.0→43.1 µs, w2 27.8→23.9 µs, deployed +3.2 % decode (142.0→146.6 tok/s) | NEW |
| C13 | SYCL oneMKL narrowing (BLAS domain only) | `engine/sycl/CMakeLists.txt` | build | compile-time | SYCL, Linux | 278 MB → 58 MB of linked MKL domains; `DT_NEEDED` is the gate | KEPT |
| C14 | measurement + tooling (`calibrate`, `verify_shapes`, 6 scripts, 7 test modules) | `terminal/tools/*`, `scripts/*` | tool | n/a (dev only) | n/a | test modules run in the serve suite | KEPT |
| C15 | GPU topology read from `/dev/kfd`, `cannot_run` from the component manifest's arches; probe kept as fallback | `terminal/serve/server.py`, `test_server.py` | serve | always on (Linux); probe fallback for Windows/no-amdgpu | HIP | measured on a 7900 XTX + gfx1036 host: iGPU `cannot_run` True, choice `[0]` where it was `None`; `serve.test_server` 461 tests OK on both trees | **KEPT** |
| — | per-codec kernel split (slim `…_s3`) | — | engine | — | HIP gfx11 | standalone copy 33.5 vs 43.1 µs; ~+6 % end-to-end projected | **BLOCKED** — 11 launch sites, 3 without a visible layer index; applier survives as `apply_sk3_split.py` |

## What is NOT in this manifest on purpose

- Upstream's own v0.2.29 content is the base, not a carry.
- The two upstream fixes adopted today into production (`f9f5e3599` vision-reader robustness,
  `0bf690c8b` unrenderable-prefix tolerance) come from the tag, so they are in the base rather than
  the carry — but note `strata-inkling` **ignores `--vision-reader`** (its pictures are read as
  before), and the `/dev/kfd` probe (C15) makes `strata-device` optional, so C10's role differs per box.

## Engine support on our model (checked 2026-12-09, v0.2.29 tree)

The serve levers were written for the generic `strata` engine line (Qwen/llama). Against
**`strata-inkling`** the support is not there, so several entries above are inert for our
deployment and must not be credited with a win:

| capability the lever needs | inkling2 has it? | consequence |
|---|---|---|
| per-request `spec=` / `lookup=` (`program/generate.cpp`) | **no** — `req_spec`/`req_lookup` appear nowhere in `engine/src/inkling2/`, and that TU is not linked into `strata-inkling` | **C4 is inert for our model.** It is live only for the generic engine |
| engine TUNE channel (`strata_tune`) | **no** — no `TUNE` handling in `engine/src/inkling2/` | **C5, C6, C7 cannot act on the engine.** `/v1/tuning` on production reports `"strata": {}`, `mode: shadow`, `seen: 0` — the tuner observes and proposes, nothing is applied |
| server-side thinking level | **yes** — the start line reports `thinking level: low (the Inkling default …)` | C2's thinking half is real for inkling; its spec half is not |

What this means for "keep what improves performance": for the inkling deployment the real carries
are **C8, C10, C11, C12, C13** (engine/build) plus the server's own work (caching, vision, API);
C1–C7 are worth keeping in the fork for the engines they were built for, but they are not evidence
of anything on this model.

## Open questions the measurements must answer

1. Does C12 (LUT) help or hurt on any gfx11 arch other than gfx1100? It is pure ALU removal and
   bit-identical, so no arch should degrade — the matrix must show it rather than assume it.
2. Does C4's per-request `spec=` behave the same on CUDA/SYCL as HIP? Same source, different backend.
3. Which serve levers (C1, C2, C3, C5, C7) are net-positive on each box, measured on that box's
   model? Prior numbers are from vega-era builds and do not transfer automatically.
4. ~~Is C15 worth carrying?~~ **Answered: yes.** The deployed component ships no `strata-device`, so
   upstream's path answered *nothing* on a real deployment; the direct read restores the choice, and
   with `cannot_run` taken from the component's arches it is not a downgrade. The test now forces the
   probe path it is about and a new test covers the direct read.
