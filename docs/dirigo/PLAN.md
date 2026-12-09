# Dirigo carry on upstream Strata — plan

Goal: upstream Strata + every change our fork has accumulated + the 2026-12-09 SK3 LUT work,
organised so that **what improves performance is kept**, arch-specific changes are **enabled only
where they do not degrade**, and the whole thing is reproducible, verified and documented.

## Base

- Upstream tag **v0.2.29** (engine `strata-inkling 0.1.74`; note `project(VERSION)` says 0.1.77 —
  quote the binary, not CMake).
- Branch **`port/0.2.29`** on `rwkeyes/Strata`, commit `7f4c1bf73`: upstream + the complete Dirigo
  code carry (32 files) + the SK3 LUT. The product lineage's carry is a strict superset of the
  vega 0.2.21 lineage's 16 code files, so one branch serves both.

## Machine roles

| box | hardware | backends it can build | backends it can run |
|---|---|---|---|
| regulus | RX 7900 XTX (gfx1100), 1.1 T free NVMe | HIP | HIP gfx1100 |
| z820a | RTX 5060 Ti (sm_120), CUDA 13.0, AVX1 Xeon | CUDA (multi-gencode) | CUDA sm_120 |
| z820b | RTX 4070 (sm_89) + RTX 3060 (sm_86) | **no** — glibc 2.43 vs CUDA 13.1 breaks nvcc | CUDA sm_89, sm_86 |
| vega | Arc Pro B70 (bmg-g31) + iGPU | SYCL (AOT) — **NVMe 99 % full, use the 13 T HDD** | SYCL bmg-g31 |

The z820a-build / z820b-run split is deliberate: it is also the cheapest proof that a single fat
CUDA binary covers several architectures, because the binary is compiled once and executed on
hardware the build box cannot host.

## One binary across architectures

| backend | mechanism | status |
|---|---|---|
| HIP | multi-arch fat binary, `gfx1100;1101;1102;1103;1150` | **proven** — deployed 0.1.73 is 28,024,648 B carrying five arches |
| CUDA | multi-gencode fat binary `sm_86;89;120` | to prove in P2 (build on z820a, run on z820b) |
| SYCL | AOT is arch-gated; one bmg-g31 image plus a SPIR-V fallback | to prove in P2 — upstream added `MIN_RUNTIME` and a SPIR-V fallback rule; vega's disk is the constraint |

If a backend cannot produce one image, the fallback is the same shape as our existing
`build_engine.sh`: one source tree, one script, `--backend` and `--archs` arguments, and the arch
recorded in the output name and in the component manifest.

## Gating policy

1. **Runtime first.** A change that can be switched by config or environment ships enabled and
   controlled, so one binary serves every arch.
2. **Compile-time only when unavoidable** (kernel specialisation). Such a change must state its
   arch scope in the manifest and be inert elsewhere.
3. **Never on by default without a measurement on that arch.** "Improves on gfx1100" is not
   evidence for sm_86. Anything unmeasured per arch stays off in that arch's default config.
4. A change that is neutral is kept only if it is also a defect fix; parity alone is not a reason.

## Phases

| phase | deliverable | est. |
|---|---|---|
| P1 | `CARRY-MANIFEST.md`: every change, kind, gating, arch scope, evidence, status | 1 h |
| P2 | `tools/dirigo/dirigo-build.sh` — one script, three backends, arch lists; fat-binary proofs | 2–3 h |
| P3 | `tools/dirigo/dirigo-verify.py` — bit-identity gate + decode/prompt gate per backend | 2 h |
| P4 | Measurements on regulus / z820a / z820b / vega; fill `ARCH-MATRIX.md` | 2–3 h |
| P5 | Tidy commits, docs, push to the fork | 1 h |

## Known risks

- **vega NVMe at 99 %.** SYCL builds go to the HDD (slow) or the user frees space. Ask before
  filling the root filesystem — a failed build there can take the desktop down.
- **z820b cannot compile** (nvcc vs glibc 2.43). It only runs.
- **The SK3 LUT is HIP source.** Its CUDA equivalent would be new work in `iq_kernels.cu` (the
  expert decode there is a different implementation); SYCL likewise. Out of scope for a port,
  in scope for the matrix as "not applicable".
- **The per-codec split is blocked** (11 launch sites, 3 without a visible layer index). Not
  carried; the applier survives as `~/kfd-direct/apply_sk3_split.py`.
- **Local LLM subtasks must be verified.** The box's own model previously produced a confidently
  wrong reading of the LUT diff; its output is a draft, never evidence.
