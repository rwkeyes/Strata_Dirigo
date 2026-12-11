# Strata_Dirigo v0.2.29

Base: upstream **v0.2.29** (upstream's `project()` says 0.1.77; the inkling engine binary reports its own
**0.1.74** — quote the binary). Source only: no engine binaries, no model weights.

Previous release was `dirigo-v0.2.24` on v0.2.24. Five upstream releases landed between the two; this
release carries the fork's levers onto the new base and adds the two engine-side changes described below.

## What is new since dirigo-v0.2.24

| change | kind | measured effect |
| --- | --- | --- |
| **SK3 expert-GEMV LUT** — 3-bit S3_K decode in `k_moe_direct_w13_situ` / `k_moe_direct_w2_par` goes through a 64-entry shared-memory table instead of ~6 integer ops per weight | engine, HIP, `.strata` models | **+10 % decode** in the serving lane (below); bit-identical output |
| **GPU choice from `/dev/kfd`** — reads topology directly and judges a card against the component manifest's arches; no `strata-device` subprocess | serve | on a 7900 XTX + gfx1036 iGPU host the iGPU is now correctly marked unrunnable and the engine is handed only the 7900 XTX (previously: no choice at all, because a component ships no `strata-device`) |
| upstream's vision-reader robustness + unrenderable-prefix tolerance | serve (from the tag) | adopted; a failing vision reader no longer stops the engine |
| carry replayed onto v0.2.29 | 38 files, +5,327/−299 | four conflicts resolved keeping both sides (details in the commit) |

## Measured

**RX 7900 XTX (gfx1100), `Inkling-2-Mini-SQ-10-abliterated.strata`, both arms from the same tag.** Serving
lane = server + `--draft auto`, 508-token prompt, 257 tokens generated, two separate model loads per arm:

| engine | rep 1 | rep 2 |
| --- | ---: | ---: |
| stock v0.2.29 | 108.7 tok/s | 105.4 tok/s |
| **this fork** | **119.4 tok/s** | **116.1 tok/s** |

Engine micro-benchmark (`--bench`, no speculation): **parity** — 80.0 vs 79.5 tok/s at 512 tokens,
68.9 vs 68.5 at 10,240. The win is in the serving lane because that is where the per-token expert GEMV
pair the LUT rewrote is actually driven; the synthetic bench is not that workload.

**One binary per backend, architecture proven by execution:**

| backend | artifact | proof |
| --- | --- | --- |
| HIP | 28,024,648 B, `RUNPATH=$ORIGIN` | offload bundles `gfx1100 gfx1101 gfx1102 gfx1103 gfx1150` |
| CUDA | 49,326,936 B | `cuobjdump`: `sm_120 ×3, sm_89, sm_86`; **run** on an RTX 4070 (`sm_89`: 336.8 prefill / 34.0 decode) and an RTX 3060 (`sm_86`: 338.3 / 32.6) from a binary built on a 5060 Ti |
| SYCL | 127,360,168 B, `spir64_gen` | builds the generic `strata` engine; `DT_NEEDED` narrowed to `libmkl_sycl_blas` only |

The CUDA numbers are low because a 17.6 GB model on a 12 GB card spills experts and the engine chose its
CPU lane (46.1 vs 93.3 ms/token); they prove the architecture images execute, not the kernel's speed.

### Other machines (measured after the tag, added to the notes)

**Arc Pro B70 (SYCL), Qwen3.8 IQ1_M, 543-token prompt, 257 generated, six reps per arm, only the engine
swapped:** v0.2.21 — 74.4 · 76.0 · 76.9 · 73.7 · 82.5 · 90.4 (mean **79.0** tok/s); this release — 72.5 ·
74.4 · 81.3 · 81.4 · 77.9 · 79.5 (mean **78.0**). Prefill ~570 tok/s both. **Parity** — expected, because
no SYCL kernel changed; the LUT is HIP-only. The ±8 tok/s spread inside an arm dwarfs the gap.

**RTX 5060 Ti (CUDA sm_120), 17.6 GB model on a 16 GB card:** best **275 ppts / 33.2 tok/s**; across six
runs of the same two binaries decode ranged **8.5–33.2** and prefill **42–275**, tracking run order rather
than the binary. 32.7 tok/s is exactly the engine's measured CPU expert lane (29.3 ms/token), so the box
is expert-lane bound and **no fork-vs-stock claim is made there**. It proves coverage: one 49 MB file,
`sm_120`/`sm_89`/`sm_86`, executed on a 5060 Ti, an RTX 4070 (336.8 / 34.0) and an RTX 3060 (338.3 / 32.6).

## Verification

- `terminal/serve` full suite: **2,810 tests, 27 skipped, 1 failure** — `test_telemetry_adl.test_reader_choice`,
  an ADL/Windows display-reader test on Linux, which fails identically on the pristine v0.2.29 tag.
- `test_server`: **462 tests OK** on both the branch and the deployed tree.
- **Reproducible:** a fresh `git clone` of the branch builds to the same 28,024,648 B with no other setup
  (the sha differs only because build paths are embedded).
- The LUT was gated on md5 identity over both kernels' outputs before it was ever installed.

## What this is not

- `strata-inkling` has **no SYCL backend**; an Arc-class box cannot serve an Inkling model from this tree.
- The SK3 LUT is **HIP-only**; the CUDA GGUF decode already uses a constant table per byte permute plus
  `dp4a`, so it has no CUDA analogue.
- The TUNE-dependent levers (conversation router, speculation window, code profile, autotuner) are **inert
  on Inkling** — that engine exposes no TUNE channel and no per-request `spec=`. They are live for the
  Qwen/llama line.
- A fat CUDA binary needs its runtime beside it (`libcudart.so.12`) or a target's older copy in `/usr/lib`
  will win and the binary dies on `cudaGetDriverEntryPointByVersion`.

## Docs in the tree

- `docs/dirigo/COMPARISON.md` — fork vs upstream, features and both speed lanes.
- `docs/dirigo/ARCH-MATRIX.md` — per-backend build/verify evidence, including the failures that shaped it.
- `docs/dirigo/CARRY-MANIFEST.md` — every carried change with its gating and what is live on which engine.
- `docs/dirigo/PLAN.md` — how the port was run, and the risks.
