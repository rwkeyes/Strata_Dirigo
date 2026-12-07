# Strata_Dirigo v0.2.24 — product carry onto upstream v0.2.24 (engine 0.1.72)

This is the fork's first release on the 0.2.24 line: upstream tag **`v0.2.24`** (317 commits over v0.2.23, engine
**0.1.72**) with the Dirigo carry replayed on top. Source only — no engine binaries, no weights.

## What is in it

* **Upstream v0.2.24** unchanged on the inference path: the engine diff against the tag is 8 files, +290/−25
  (the TUNE dispatch, one clamp fix, test guards, CMake target guards, +12 lines CUDA-only).
* **The carry** — 17 files in `terminal/`, +3 266/−42 — supplying the server behaviour upstream does not ship:

| feature | control | default |
| --- | --- | --- |
| Thinking policy (scratchpad suppressed for short direct answers, kept for anything that must compute) | `--thinking-policy` | on |
| Short-answer speculation (draft 4 instead of 6 when the answer budget is ≤16 tokens) | automatic | on |
| Conversation router (single-shot traffic → cache off, conversation → prefix reuse) | `--conv-route off\|shadow\|on` | shadow |
| Per-request speculation window | `--spec-window` | off |
| Code sampling profile | `--code-tune` | off |
| Live tuning: `GET /v1/tuning`, `POST /v1/tune`, `POST /props` | HTTP | inert until used |
| Engine `TUNE key=value …` dispatch between requests | server-side | on when a tune is set |

## Measured (Arc Pro B70 32 GB, coder IQ1_M pack, `strata-turnaround-probe.py`, 12 requests, medians)

512 tokens in / 128 out:

| arm | ctx | KV | MTP | TTFT | prefill | decode | wall/request |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| **this fork, shipped profile** | 131 k | int8 | yes | 779 ms | 756 ms | **90.7 tok/s** | **2 167 ms** |
| stock minimum | 32 k | fp16 | no | 589 ms | 567 ms | 61.5 | 2 629 ms |
| stock + MTP | 131 k | fp16 | yes | 858 ms | 834 ms | 50.2 | 3 370 ms |

8 000-token prompts: fork with `--prefill 4096` **4 658 ms prefill / 6 188 ms wall** against stock + MTP
5 918 ms / 8 584 ms — **−21 % prefill, −28 % wall**, and **+81 % decode** against upstream's own 131 k attempt.

Quality (143-case v3 battery): **127/143 (89 %)** with int8 KV, **128/143 (90 %)** with fp16 KV, 127/143 on the
0.2.21 control. Thinking-on with the same 2 048-token budget: 118/143.

## Verification on this build

* SYCL AOT build for `bmg-g31`, engine reports `strata 0.1.72` (122 MB binary).
* `ctest`: **83 % passed, 19 failed of 113** — all `native_expert_parity_new_*` (kernel-parity fixtures that
  need quant pairs this box does not hold), identical to the 0.2.23 tree and to the v0.2.24 stock tree; no new
  failure.
* **Serve suite: 2 528 tests, OK, 27 skipped, 0 failed** (`python -m unittest discover -s terminal/serve`,
  922 s on this box).
* Carry unit tests (`test_conv_router`, `test_short_spec`, `test_thinking_policy`, `test_code_tune`,
  `test_autotune`): **63 passed**, 0.4 s.
* The 19 ctest failures are the documented pre-existing kernel-parity fixtures, not regressions from this
  merge: the 0.2.23 fork tree on this box fails the same 19 (83 %, 268.5 s against 266.9 s).

## What this is not

* **Not faster than stock in the lean 32 k regime.** Stock's minimum is ~8 % faster per request than the 131 k
  profile; the fork wins at 131 k (−36 % wall, +81 % decode vs upstream's 131 k attempt). Two profiles are the
  right answer, not one tuned middle.
* **No concurrency claim.** Every arm served one request at a time; with several clients the queueing dominates
  and the advantage shrinks.
* **No CUDA/HIP measurement for this release.** The same carry compiles there; it was not measured.
* **No loop adapter.** It lives on branch `port/loop-adapter-0.2.24` and is CUDA/HIP-only by construction.
* **No binaries, no weights, no DeepSeek support** (that is an out-of-tree CUDA extension, never this tree).

## Build

```sh
source /opt/intel/oneapi/setvars.sh
cmake -S engine/sycl -B build-sycl-aot -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DSTRATA_SYCL_AOT=bmg-g31
cmake --build build-sycl-aot --target strata -j 8
./build-sycl-aot/strata --version     # strata 0.1.72
```

Upstream's setup and hardware documentation is unchanged at `docs/UPSTREAM-README.md`.
