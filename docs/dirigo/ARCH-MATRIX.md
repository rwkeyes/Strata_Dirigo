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

## CUDA — sm_86 / sm_89 / sm_120 (z820a builds, z820b runs)

Fat binary `sm_86;89;120`, ISA floor `avx`. Status: build in progress at the last update; the
multi-arch proof is *build once on z820a, run on z820a (sm_120) and z820b (sm_89, sm_86)* — the
build box cannot host the older cards, so a run there is the only real evidence the bundled images
work.

## SYCL — bmg-g31 (vega, Arc Pro B70)

**Not a target for our engine.** The SYCL project has no inkling targets; `strata-inkling` ships
HIP, CUDA and metal backends only. The SYCL build therefore produces the *generic* `strata` engine,
which is what the B70 deployment actually serves. Two upstream defects had to be fixed before it
would configure and compile at all:

- `STRATA_VERIFY_MAX_T` was defined by the top-level project **after** `add_subdirectory(sycl)`, so
  the SYCL subtree never inherited it → `kWindowMaxT` undeclared. Fixed inside the SYCL project.
- `kv_stream.hpp` uses `kWindowMaxT` with **no include** of `window_limits.hpp`, compiling only
  where the including TU happened to pull it first. Fixed with an include and a guard.

**Built and verified** (tree on the 13 TB HDD, `memguard 40G`, `--aot bmg-g31`):

| check | result |
|---|---|
| build | **rc=0**, 95 objects, 0 errors; 127,360,168 B at `build-dirigo-sycl/sycl/strata` |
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
| SK3 LUT (C12) | on — bit-identical, +3.2 % decode vs the pre-LUT build | n/a — different expert decode implementation | n/a — no inkling | compile-time (HIP source) |
| carry's serve levers (C1–C7) | present but mostly inert on inkling: no TUNE, no `req_spec` | same | same | runtime flags, default off |
| build/system fixes (C10, C11, C13) | required | required | required | compile-time |
