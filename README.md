# Strata_Dirigo — release 0.2.11

Dirigo Agents' fork of [Strata](https://github.com/Niko1221/Strata) (MIT), based on upstream tag **`v0.2.11`**
(engine **0.1.57**).

**Source only.** This repository carries no engine binaries and no model weights.

---

## Results: this fork vs stock Strata v0.2.11

Measured **2026-11-06** on an **Intel Arc Pro B70 32 GB** (SYCL, AOT `bmg-g31`), model
`qwen3.8-flash-next-coder-iq1_m` (IQ1_M expert pack + MTP head), context 131,072.

Both arms are **the same engine version, built from the same tag**: stock `v0.2.11` with its own defaults, this
fork with its defaults. Tool: **GuideLLM 0.8.1**, synthetic 512-in / 128-out chat requests, streaming so TTFT is
measured rather than inferred, `temperature 0`, 40–45 s per concurrency level, both arms in one session on the
same card. Both arms fully resident (12,288 expert slots, **0 experts over PCIe**), so the numbers measure
compute, not PCIe traffic.

### Single-shot traffic — what GuideLLM measures

Unique prompts in a run, so the conversation-cache router settles into **cache off**:

| prefill / decode | stock | this fork | |
| --- | --- | --- | --- |
| pp512 | 710.9 | **880.9** | **+23.9 %** |
| pp2048 | 1,250.1 | **1,364.0** | +9.1 % |
| pp4096 | 1,535.6 | **1,628.9** | +6.1 % |
| pp8192 | 1,526.8 | **1,629.8** | +6.7 % |
| tg128 | 131.6 | **139.7** | +6.2 % |
| tg512 | 97.4 | **106.5** | +9.3 % |

| concurrency | TTFT median | ITL median | requests/s | output tok/s |
| --- | --- | --- | --- | --- |
| 1 | 827 → **729 ms** (−11.8 %) | 10.4 → 8.9 ms | 0.4 → **0.5** | 56.6 → **62.6** (+11 %) |
| 2 | 2,831 → **2,570 ms** (−9.2 %) | 9.4 → 9.2 ms | 0.4 → **0.5** | 56.0 → **65.4** (+17 %) |
| 4 | 7,279 → **6,044 ms** (−17.0 %) | 10.5 → 8.8 ms | 0.4 → **0.5** | 54.0 → **65.6** (+21 %) |
| 8 | 9,872 → **8,932 ms** (−9.5 %) | 9.9 → 10.8 ms | 0.4 → **0.5** | 54.4 → **59.7** (+10 %) |

Errors: **0** in every level of both arms. On this workload the fork wins every column that matters: −9 to −17 %
TTFT, +10 to +21 % output throughput, +6 to +24 % prefill.

**The pp512 caveat, in the same breath:** 880.9 tok/s is the *settled* number. Measured cold — the first four
requests of a burst, while the router still has the cache on — the same probe reads **463.8 tok/s**. Quoting the
cold figure understates the fork; quoting only the warm one hides that a burst's first few requests pay the cache
tax.

### Chat traffic — a context that repeats (router keeps the cache on)

| metric | stock | this fork | |
| --- | --- | --- | --- |
| TTFT, first request on a context | 827 ms | 943 ms | +14 % (+117 ms) |
| second request on the same context | 5.29 s | **0.29 s** | **17× faster** |
| 12 short extractions, 8-token budget | 0/12 correct | **9/12 correct** | thinking policy |
| 26-prompt accuracy battery | 88.5 % | **92.3 %** | +3.8 points |

The trade is deliberate and it breaks even on **one** repeat: 117 ms paid on a context's first request, ~5 s
returned on the next one. Removing the conversation cache returns prefill to exact stock parity
(pp512 705.6, pp2048 1,266.0, pp4096 1,551.5) and removes reuse with it — 0 tokens reused, 5.23 s every time.

### How to read these numbers

- **Throughput does not scale with concurrency** in either build. The engine serves one request at a time by
  design, so c=8 buys nothing and queues instead (TTFT 729 ms → 8.9 s). Size deployments for one in-flight request.
- **The single-shot win is the cache router, not a faster kernel.** The two arms run the same engine binary from
  the same tag; before the router the identical sweep put the fork at parity with a +117 ms TTFT penalty on *all*
  traffic.
- **One card, one model.** These are measurements, not a general claim about other GPUs or other packs.
- The first repeat of a context still pays a full prefill while the cache warms — no router can change that, it is
  how the engine commits checkpoints.

## What this fork adds over stock v0.2.11

Every change is a server-level behaviour or an opt-in setting; with none of them, the engine behaves as upstream.

| change | what it does | control |
| --- | --- | --- |
| conversation-cache routing by traffic shape | a run of single-shot prompts switches the cache off (the prefill win above), one conversation switches it back on (reuse) | `serve/conv_router.py`, `--conv-route off\|shadow\|on` (default `shadow`) |
| thinking policy | suppresses the scratchpad for short/factual asks, keeps it for anything that computes or orders — 0/12 → 9/12 on 8-token extractions | `serve/prompt_kind.py`, the compute/ordering guard |
| retune between requests | change engine settings on a live server, no restart, no reload | `POST /v1/tune`, `GET /v1/tuning`, `--auto-tune off\|shadow\|on` |
| single-load calibration | one engine load instead of six for FAST / FINE / STOCK | `tools/calibrate.py` |
| per-request draft depth | a client can set its own speculation depth for one request | `spec=N`, inert unless sent |
| build fixes carried for the payload | HIP `alignas` fix (upstream #778) and the oneMKL link narrowed to the BLAS domain | — |

Nothing here changes the model format: the engine still runs the Qwen3.8-Flash-Next pack family only.

## Build

Builds use upstream's CMake options and targets — this branch changes none of them:

```bash
cmake -B build -G Ninja -DSTRATA_ENABLE_CUDA=ON    # or DSTRATA_ENABLE_HIP=ON / DSTRATA_ENABLE_SYCL=ON
cmake --build build -j8 --target strata
```

Toolkit prerequisites, GPU targets, and the AVX1 CPU floor: upstream's own documentation, preserved in
[`docs/UPSTREAM-README.md`](docs/UPSTREAM-README.md) and the `docs/` directory (`AMD_HIP.md`, `INTEL_ARC.md`, …).

## Reproduce the benchmark

```bash
~/bench-venv/bin/guidellm run \
  --backend 'kind=openai_http,target=http://127.0.0.1:8095/v1,model=qwen3.8-flash-next-coder-iq1_m' \
  --tokenizer 'kind=huggingface_auto,model=/home/user/bench-tokenizer' \
  --data 'kind=synthetic_text,prompt_tokens=512,output_tokens=128' \
  --profile 'kind=concurrent' --override 'profile.streams' 1,2,4,8 \
  --constraint 'kind=max_duration,seconds=45' --output 'kind=json,path=guidellm.json'
```

Run it once per arm, swapping the server the endpoint points at: stock `v0.2.11` rebuilt from tag, then this branch.

## Licence

MIT — upstream Strata plus the Dirigo changes; see [`LICENSE`](LICENSE).
