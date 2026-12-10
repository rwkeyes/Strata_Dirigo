# Architecture matrix — measured, not assumed

Method is identical across rows: `strata-inkling --bench --native <same model> --prompt-len N
--gen 128 --parallel 1`, one binary at a time with the GPU otherwise idle. `dirigo-verify.py
capture/compare` is the server-level gate (bit-identity + decode tolerance) and is used where a
server can be run.

## HIP — gfx1100 (regulus, RX 7900 XTX)

Deployed reference: `0.1.73` component, 28,038,752 B, built from v0.2.25 + the SK3 LUT.
Candidate: `0.1.74`, 28,024,648 B, five offload bundles `gfx1100 gfx1101 gfx1102 gfx1103 gfx1150`,
`RUNPATH=$ORIGIN`, built from v0.2.29 + the full carry + the SK3 LUT.

| lane | deployed 0.1.73 | candidate 0.1.74 | delta |
|---|---|---|---|
| prefill, 512 tok | 2098.7 tok/s | 2080.6 | −0.9 % |
| decode, 512 tok | 79.8 tok/s | 79.5 | −0.4 % |
| prefill, 10,240 tok | 1911.5 tok/s | 1905.5 | −0.3 % |
| decode, 10,240 tok | 68.7 tok/s | 68.6 | −0.1 % |

**Verdict: parity.** Every lane is inside the run-to-run spread. This is consistent with the
source: upstream changed `engine/src/inkling2/` three times across v0.2.24→v0.2.29 (a release
stamp, an NVIDIA-only CUDA lane, a data switch), and the candidate carries the same SK3 LUT the
deployed build carries. There is no reason to promote on speed; the candidate's value is the newer
server layer (including two upstream defect fixes) and a reproducible build.

Cross-check, same method, earlier build of the same tree: 512 tok prefill 2060.3 vs 2075.7,
decode 79.2 vs 79.0 — the same verdict from an independent run.

## CUDA — sm_86 / sm_89 / sm_120 (built on z820a, executed on z820a and z820b)

One fat binary, built once on z820a (CUDA 12.8) with `--archs 86;89;120`, ISA floor `avx`:
**49,326,936 B**, `strata-inkling 0.1.74`. `cuobjdump --list-elf` reports **sm_120 ×3, sm_89 ×1,
sm_86 ×1** — the three architectures really are inside the one file.

Executed (not just inspected), same model `Inkling-2-Mini-IQ4_NL.gguf`, `--bench --prompt-len 512
--gen 128 --parallel 1 --vram-experts-gb 8 --ram-experts-gb 9`:

| host | card | arch | prefill | decode |
|---|---|---|---|---|
| z820a | RTX 5060 Ti | sm_120 | (built here; earlier runs 2060 ppts / 79 tps with all experts resident) | |
| z820b | RTX 4070 | **sm_89** | 336.8 tok/s | 34.0 tok/s |
| z820b | RTX 3060 | **sm_86** | 338.3 tok/s | 32.6 tok/s |

The low decode is the card, not the kernel: a 17.6 GB model on a 12 GB card spills experts, and the
engine's own lane probe chose the CPU lane (46.1 vs 93.3 ms/token on the 4070, 36.2 vs 62.1 on the
3060) rather than copying them in. Prefill is identical across the two architectures (337 vs 338),
which is what you expect when the lane, not the GPU, is the limit.

**Precision caveat, stated by the engine itself**: in that lane it prints *"computed on the CPU where
they are (the answer can differ from an all-resident run in rounding)"*. So a spilled run on a 12 GB
card is **not** bit-comparable to an all-resident run on a 24 GB card — the difference is the hybrid
lane, not the build. Any bit-identity gate must compare like with like: same lane, same placement, or
force it with `STRATA_INK_EXACT=1`. Do not read the z820b numbers as evidence about the kernel.

**Portability finding — a fat CUDA binary is not portable by itself.** On z820b the binary died with
`undefined symbol: cudaGetDriverEntryPointByVersion, version libcudart.so.12`: z820b has CUDA 13.1
(`libcudart.so.13`) plus an **older `libcudart.so.12` in `/usr/lib`** that the loader preferred over
the 13.1 install. Fix: ship the build's own runtime next to the binary
(`libcudart.so.12.8.57` copied as `libcudart.so.12`, `LD_LIBRARY_PATH` pointing at it) — the same
pattern the packaged HIP engine uses with `RUNPATH=$ORIGIN`. A CUDA deployment across machines needs
the runtime bundled or matched, exactly as the HIP one does.

## SYCL — bmg-g31 (vega, Arc Pro B70)

**Not a target for our engine.** The SYCL project has no inkling targets; `strata-inkling` ships
HIP, CUDA and metal backends only. The SYCL build therefore produces the *generic* `strata` engine,
which is what the B70 deployment actually serves. **One real defect, and it is tag-only.** `kv_stream.hpp` uses `kWindowMaxT` with **no include** of
`window_limits.hpp`; it compiles only where the including TU happens to pull that header first. On
v0.2.29 the SYCL TU compiling `qsa.dp.cpp` does not, so a clean SYCL build dies on an undeclared
identifier. Fixed with one include line — and nothing else is needed: `window_limits.hpp` already
defaults `STRATA_VERIFY_MAX_T` to 8, so the compile definition I first added to the SYCL project was
redundant and has been reverted (an ineffective change is worse than no change).

**Not sent upstream.** `upstream/main` compiles this TU — the three files involved (`qsa.dp.cpp`,
`kv_stream.hpp`, `qsa.hpp`) are byte-identical between v0.2.29 and main, so main's include chain
reaches `window_limits.hpp` transitively and the breakage is confined to the tag. The workaround
becomes a no-op on the next base move; opening a PR against a tree that already builds would just be
noise, and the project's rule is a measured effect or a real defect on main.

**Built and verified** (tree on the 13 TB HDD, `memguard 40G`, `--aot bmg-g31`):

| check | result |
|---|---|
| build | **rc=0**, 160 objects, 0 errors; 127,360,168 B at `build-dirigo-sycl/sycl/strata` (sha256 `84e9f918…`) |
| version | `strata 0.1.77` (the generic engine reports the project version; inkling reports its own 0.1.74) |
| links | `--help` rc=0 with oneAPI libs on the path |
| device image | `spir64_gen` (AOT for bmg-g31) |
| **oneMKL narrowing (C13)** | `DT_NEEDED` lists **only `libmkl_sycl_blas.so.6`** — the carry's narrowed link is in effect on 0.2.29, not upstream's eight domains |

**No speed measurement on this backend, deliberately.** The B70 serves a different engine on a
different model (Qwen3.8-Flash-Next IQ1_M with streamed experts), so a bench there would compare two
different products rather than two builds of ours. The only carried change reaching SYCL is C13,
which narrows the linked oneMKL domains — a payload-size change with no kernel effect (proven by the
`DT_NEEDED` list above), so there is nothing on this backend to measure for "does it degrade".

## What this means for "on only where it does not degrade"

| change | HIP gfx11 | CUDA | SYCL | gating |
|---|---|---|---|---|
| SK3 LUT (C12) | on — bit-identical, +3.2 % decode vs the pre-LUT build | **n/a, checked**: the GGUF decode (`k_ink_moe_gu/dn_gguf_dp4a`) already maps 4 nibbles to int8 through a 16-entry constant table by byte permutes (`kInkIq4NlLut` l.572, `ink_iq4nl_lut4` l.651, called l.937-938/1365) and feeds dp4a. There is no per-weight bit-twiddle to remove, so the HIP LUT has no CUDA analogue | n/a — no inkling | compile-time (HIP) |
| carry's serve levers (C1–C7) | present but mostly inert on inkling: no TUNE, no `req_spec` | same | same | runtime flags, default off |
| build/system fixes (C10, C11, C13) | required | required | required | compile-time |

## Reproducibility: the branch builds from a fresh clone

`git clone --depth 1 -b port/0.2.29 https://github.com/rwkeyes/Strata.git` (242 MB), then
`tools/dirigo/dirigo-build.sh --backend hip` with no other setup:

| check | result |
|---|---|
| build | rc=0, 0 errors |
| binary | **28,024,648 B** — the same size as the worktree build it was compared against |
| version / images | `strata-inkling 0.1.74`, `gfx1100 gfx1101 gfx1102 gfx1103 gfx1150`, `RUNPATH=$ORIGIN` |
| sha256 | differs from the worktree build (`73019e05…` vs `beda74d2…`) — build paths are embedded in the binary, so the hash is expected to differ while the code is the same |
| tests from the clone | `serve.test_server -k GpuChoice -k cannot_run`: 12 tests OK |

That is the check that would have caught a carry depending on a file never committed. Nothing is
missing: the LUT, both tools and all three documents are in the clone.

## Suite result on the branch (post-carry, post-C15)

`terminal/serve`, full discovery: **2,810 tests in 913 s — 27 skipped, 1 failure**.

The failure is `test_telemetry_adl.OnlyTheMonitor.test_reader_choice` ("Expected `_AmdWin` to be
called once, called 0 times"), and it is **upstream's**: the same module run against the pristine
v0.2.29 tag fails the same way (19 tests, 1 failure). It is an ADL/Windows display-reader test on a
Linux host, in the same class as `test_hip_ordinal` - a test that reads the machine it runs on.

Everything else passes, including the 462-test `test_server` module that previously carried a
host-dependent failure (fixed in the C15 commit) and the new direct-read and suffixed-arch tests.
