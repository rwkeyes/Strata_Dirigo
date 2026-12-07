# Strata_Dirigo — release 0.2.24

Dirigo Agents' fork of [Strata](https://github.com/Niko1221/Strata) (MIT), based on upstream tag **`v0.2.24`**
(engine **0.1.72**). **Source only** — no engine binaries, no model weights. Upstream's own README (build,
hardware, setup) is preserved at [`docs/UPSTREAM-README.md`](docs/UPSTREAM-README.md).

The engine, kernels, GGUF format and quantisation are upstream's. What the fork adds is a layer of server
behaviour around it plus one engine-side retune hook. With none of it enabled, the server behaves as stock
v0.2.24.

## How it differs from stock v0.2.24

| difference | what it does | control | default |
| --- | --- | --- | --- |
| **Thinking policy** | suppresses the model's private scratchpad for requests that want a short direct answer; **anything that must compute or order keeps it** | `--thinking-policy`, config `thinking_policy` | on |
| **Short-answer speculation** | when the answer budget is ≤16 tokens, drafts 4 ahead instead of 6, for that request only | automatic (`apply_short_spec`); engine `--spec 6` stays the default | on |
| **Conversation router** | classifies traffic: a run of single-shot prompts gets the cache off, a conversation gets prefix reuse back | `--conv-route off\|shadow\|on`, `--conv-route-batch-after` | `shadow` (classify + log only) |
| **Per-request speculation window** | lets a request ask for a narrower draft window | `--spec-window`, `--spec-window-needle-min` | `0` (off) |
| **Code sampling profile** | per-request sampler for code-shaped prompts | `--code-tune`, config `code_tune` | `off` |
| **Live tuning API** | read and change engine settings without a restart: `GET /v1/tuning`, `POST /v1/tune`, `POST /props {"strata_tune": …}` | HTTP | inert until a tune is sent |
| **Engine TUNE dispatch** | accepts `TUNE key=value …` **between** requests and rewrites the options the per-request lambdas read (`prefill`, `short_read`, `prompt_cache`, `prompt_cache_every`, `adapt_every`, `mtp_max_t`, `pcie_frac`, `spec_min_p`) | sent by the server, not by clients | on when the server has a tune to apply |
| **Per-model settings table** | applies the levers only to the model and box they were measured on | `terminal/serve/server.py` settings table | on |

`--spec` itself is **not** retunable: the verify geometry is built from it at startup. `prefill` and
`suffix_draft` can only grow up to their startup value.

## Measured against stock v0.2.24

Same engine binary (our `release/0.2.24` SYCL AOT build, engine 0.1.72), same card (**Intel Arc Pro B70 32 GB**),
same model pack (**`coder-iq1_m`**, Qwen3.8-Flash-Next GSQ-RCO Coder, IQ1_M), same probe
(`strata-turnaround-probe.py`: 12 sequential requests, 512 tokens in / 128 out, medians, fresh load per arm).
"Stock" is the plainest configuration upstream needs for this pack: the engine demands `--spec >= 2` and a
`--prefill` for a native IQ pack, and the port's documented `STRATA_VERIFY_NO_HOST=1` needs `--expert-cache` +
`--expert-profile`.

| arm | ctx | KV | MTP | spec | TTFT | prefill | decode | wall/request |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| **this fork, shipped profile** | 131 k | int8 | yes | 6 | 779 ms | 756 ms | **90.7 tok/s** | **2 167 ms** |
| this fork, no MTP | 131 k | int8 | no | 6 | 775 ms | 751 ms | 70.5 | 2 566 ms |
| this fork, 32 k lean | 32 k | int8 | yes | 6 | 584 ms | 561 ms | 58.0 | 2 841 ms |
| **stock minimum** | 32 k | fp16 | no | 2 | **589 ms** | **567 ms** | 61.5 | **2 629 ms** |
| stock + MTP | 131 k | fp16 | yes | 4 | 858 ms | 834 ms | 50.2 | 3 370 ms |

Eight-thousand-token prompts (prefill-bound):

| arm | prefill | prefill tok/s | decode | wall/request |
| --- | ---: | ---: | ---: | ---: |
| **this fork, `--prefill 4096`** | **4 658 / 4 664 ms** | 1 717 | 81.2 / 82.1 | **6 188 / 6 269 ms** |
| this fork, `--prefill auto` | 4 817 / 4 822 ms | 1 661 | 74.8 / 78.2 | 6 488 / 6 533 ms |
| stock + MTP (fp16, 131 k, 2 048 chunk) | 5 918 ms | 1 352 | 46.2 | 8 584 ms |

In words: against upstream's own 131 k attempt the shipped profile is **−36 % wall per request** and **+81 %
decode**; against upstream's lean minimum it is **−21 % prefill** on 8 k prompts, at the cost of 190 ms of
TTFT for the larger window.

## What this benchmark cannot show

* **Concurrency.** Every arm served one request at a time. The fork's gain is a single-stream, single-user
  result; with several clients queueing dominates and the advantage shrinks.
* **The lean 32 k regime, where stock wins.** Stock's minimum is ~8 % faster per request than our 131 k
  profile — the price of a long window, not a defect. The recommendation is two profiles, not one tuned
  middle: `coder-iq1_m-sycl-tuned.json` (131 k, int8, MTP, `--prefill 4096`) for long-context work, and a lean
  32 k profile (fp16 KV, spec 2, no MTP) for short-prompt latency.
* **Quality beyond the standard suite.** The 143-case battery scores 127/143 (89 %) on this build with int8 KV,
  128/143 (90 %) with fp16 KV, and 127/143 on the 0.2.21 control; thinking-on with the same 2 048-token budget
  scores 118/143 — the answer budget matters more than any numerical setting here. Speculative decoding is
  exact (accepted drafts are verified); KV precision is not.
* **Other backends.** These numbers are SYCL on Battlemage. CUDA and HIP builds of the same tag compile from
  the same carry but were not measured for this release.

## Build

Upstream's build instructions apply unchanged (see `docs/UPSTREAM-README.md`). For the B70:

```sh
source /opt/intel/oneapi/setvars.sh
cmake -S engine/sycl -B build-sycl-aot -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DSTRATA_SYCL_AOT=bmg-g31
cmake --build build-sycl-aot --target strata -j 8
./build-sycl-aot/strata --version      # strata 0.1.72
```

## What is not in this release

* The **loop adapter** (upstream PR #7673, recurrent-depth execution for `qwen4exp`) is ported on branch
  `port/loop-adapter-0.2.24`, not here — it is CUDA/HIP-only by construction, and the SYCL build does not even
  parse `--loop-adapter`.
* No engine binaries and no weights: build from this source, or use Dirigo's engine payload for prebuilt
  binaries.
* No DeepSeek support: DeepSeek-V4-Flash exists only as an out-of-tree CUDA extension, never in this tree.
