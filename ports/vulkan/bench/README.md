# The port-side throughput harness (`ports/vulkan/bench/`)

**This is not the numeric gate.**  `gates/run_gate.sh` + `harness/vk_gate.cpp` stay the *correctness*
authority — they prove a kernel computes the right numbers.  This directory is a separate, opt-in
**throughput** measurement of the kernels the port has already landed, on whichever Vulkan device you point
it at.  It exists because the port is correct-but-slow by construction (every fast path was dodged by a
capability contract: `native_gdn_enabled() == false`, `gr_set_native_mmvf(false)`,
`layer_set_fused_gr(false)`), and the native/fused kernels that come next can only be called an
*improvement* against numbers this harness produces.  No claim without a measurement.

It reuses the port's own device layer (`harness/vk_compute.*`) rather than inventing one, and it builds in
its **own** tree (`bench/build/`, which the repo's `build*/` ignore rule covers), so it never touches
`harness/build/` or the gate's `.spv` files.

## Layout

```
ports/vulkan/bench/
  vk_bench.cpp     the harness: the kernels' shapes, the timing method, the report
  run_bench.sh     compiles the measured kernels from source, builds the binary, runs it under every ICD
  README.md        this file (the method, the limits, the baseline)
  build/           (git-ignored) spv/, vk_bench, icd-<name>.log
```

## How to run it

```bash
cd /home/user/strata-vulkan-wt
STRATA_VK_DESKTOP_RESERVE_MIB=0 STRATA_VK_RESERVE_FLOOR_MIB=0 \
  bash ports/vulkan/bench/run_bench.sh
```

`run_bench.sh` (1) compiles the measured kernels from `.comp` into `bench/build/spv/` with `glslc` and
validates each with `spirv-val`; (2) builds `vk_bench` with `-O2 -Werror`; (3) runs it once under **every**
Vulkan ICD that reports a device (`VK_ICD_FILENAMES=<icd>`), logging to `bench/build/icd-<name>.log`; and
(4) prints a cross-ICD comparison.  Extra arguments are passed through to the binary:

```
vk_bench [--spv-dir D] [--device N] [--reps R] [--warmups W] [--sampler-vocab N] [--list]
```

## The timing method (read this before quoting a number)

* **What is timed — the kernel dispatch only.**  Every input is uploaded *before* the timed region.  The
  timed region is a **batch** of `K` dispatches of one kernel, recorded into a single command buffer
  (`Ctx::record_begin` / `record_dispatch` / `record_end_and_submit`) with a compute→compute barrier
  between dispatches, so they execute back to back and do not overlap.  No transfer is inside the loop, so
  the unit is the kernel's throughput **on resident data**.  Upload and readback are not in the number.
* **Warmup.**  2–3 untimed replays of the batch before the timed ones (plus the first submit at record end),
  so the pipeline is warm and the driver's first-dispatch costs are not in the figure.
* **Repetitions and the reported statistic.**  `reps` timed replays (default **9**; **5** for the sampler).
  Each replay is one `vkQueueSubmit` + `vkWaitForFences` of the whole batch; the per-dispatch time is that
  replay's wall time divided by `K`.  The reported figure is the **median** over the `reps` replays, with
  **min and max printed beside it** (the raw logs carry all three, so the variance is visible, not asserted
  away).  `K` is per kernel (8–128) and is printed in the `batch` column.
* **Synchronisation — wall clock around a fence, not device timestamps.**  The port's device layer exposes
  no `VkQueryPool`/timestamp path, so `vk_bench` times `std::chrono::steady_clock` around the replay, which
  ends in `vkWaitForFences`.  This measures the GPU-bounded region including the submit and one fence wait
  per **batch** — amortised over `K` dispatches.  **The known limit, and it is visible in the tables
  below:** the wall-clock floor of a single batch replay is ~5–15 µs on the fast GPUs, so a kernel whose
  whole batch is smaller than that reads as the floor rather than as its own cost.  That is why some of the
  4×-work sizing arms scale ~1× on the Arc and the XTX (both sizes sit near the floor) while they scale ~3.5×
  on llvmpipe and the K620 (both sizes are work-bound).  A device-timestamp version is the natural next step;
  it is not available from this device layer today.
* **A ROW IS NOT A BANDWIDTH FIGURE — DO NOT QUOTE ONE AS SUCH.**  Two properties of the method make any
  bytes/second reading from a row wrong: (a) all `K` dispatches in a batch write the SAME destination buffer, so
  DRAM writeback is amortised over the batch (the L2 absorbs the repeats) and the traffic per dispatch is not the
  buffer's size; and (b) the operands are allocated by the harness (`Ctx::alloc`), whose type is
  HOST_VISIBLE|HOST_COHERENT preferring a device-local heap - the BAR-mapped VRAM type on the Arc - not the
  engine's device-local arena.  Worked example from the 12,800-superblock row: 3,276,800 f32 outputs = 13.1 MB in
  0.0272 ms is 482 GB/s "apparent", which is ABOVE this class of card's bandwidth and is therefore not sustained
  DRAM traffic.  The row is a marginal in-stream cost, good for comparing two kernels with each other and not for a
  bandwidth claim.
* **The ICD/device per run.**  `run_bench.sh` runs the binary once per ICD, so each row is measured on the
  device named in that log's `== device` line (printed with vendor id, subgroup size and the storage/fp64
  features).  A single-ICD run is not a cross-device proof and `run_bench.sh` says so.
* **The display-reserve setting.**  `configure_display_reserve()` reads `STRATA_VK_DESKTOP_RESERVE_MIB`
  (default 1024), `STRATA_VK_RESERVE_FLOOR_MIB` (default 512) and `STRATA_VK_MAX_BUDGET_MIB`, and prints what
  it decided (`vk_compute: heap total … free … desktop reserve … -> … usable`).  The harness needs only a few
  MiB of buffers, so the runs here use the reserve and its floor at **0**, exactly as the numeric gate does:
  with the real defaults a card that another process is holding back would (correctly) refuse the
  allocation, and on `the build box` the resident local model is that process.  **Measured budget lines (reserve 0):**
  Arc `heap total 31.89 GiB | free (driver) 28.64 GiB | reserve 0.00 GiB -> 28.64 GiB usable`; llvmpipe
  `46.26 / 39.19`; Ryzen iGPU `15.75 / 15.47`; **box XTX `24.00 / 22.45`**; box K620 `2.24 / 2.17`; box
  llvmpipe `92.29 / 79.96`.  The reserve policy itself is still verified by the gate's `case_reserve_policy`
  (as a pure function) and `case_memory_budget` (the live driver figures) — the escape hatch does not weaken
  it.

## THE ARM LEDGER, AND WHY A SWEEP MUST NAME WHAT IT DID NOT RUN

`vk_bench` runs its arms through a ledger.  Each arm prints `-- arm <name> ...` to stderr (flushed) BEFORE it
runs and `-- arm <name> OK (<rows>, <bytes>)` after; an arm that **printed nothing** is a named FAILURE, not an
absence; the run ends with `== arms: R ran | S skipped | F failed` and exits 1 if anything failed.  `--only
<name>` runs exactly one arm — an unknown name lists the valid ones and exits 2, because an unknown name is an
error and never a silent no-op.

**This exists because the harness failed silently once.** Against a hand-built `.spv` dir it printed 62 rows and
then `cannot open .../gemm_prefill_f16_m8_staged.spv` among the output and exited 1 — the message named a FILE,
not the arm, and a reader looking at the tail saw a truncated sweep.  A missing row is otherwise
indistinguishable from a pass.

**And the ledger's first version was itself wrong**: it counted only `ROW` lines, so it called
`gdn_rec_batch_sweep` (which emits `SWEEP` lines) an empty arm.  A check that fails on a good arm is as bad as
one that cannot fail, so evidence is now **bytes on stdout** (`ftell`, with the ROW delta as the fallback).
Both failure paths are demonstrated rather than asserted: an unknown `--only` exits 2 with the list, and a
missing `.spv` leaves `-- arm gemm_prefill ...` as the last line before `cannot open`.

## QUOTE A ROW AT THE ENGINE'S BATCH, OR SAY WHICH BATCH IT IS

The engine submits live dispatches in batches of `kLiveBatchMax` = **128 dispatches**
(`vulkan/src/device/vk_compute.cpp`).  A row measured at a different batch is a row about the probe, and for
the GDN recurrence chain the difference is large — `SWEEP gdn_rec pair` (step + closing norm, `batch` = PAIRS):

| batch (pairs) | dispatches/replay | chain ms/pair | ms/dispatch | fused ms/pair | fused/chain |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0.1069 | 0.0534 | 0.1028 | 0.962 |
| 8 | 16 | 0.0472 | 0.0236 | 0.0438 | 0.928 |
| 32 | 64 | 0.0407 | 0.0204 | 0.0373 | 0.916 |
| **64** | **128** | **0.0398** | **0.0199** | **0.0363** | **0.912** |
| 128 | 256 | 0.0393 | 0.0197 | 0.0359 | 0.913 |
| 199 | 398 | 0.0390 | 0.0195 | 0.0355 | 0.912 |

The per-dispatch cost FALLS with the batch and flattens near the engine's unit: **a batch-8 GDN chain row is
19% pessimistic and a batch-1 row 2.7x**.  The batch-8 rows elsewhere in this file are not wrong — they are
per-dispatch costs for comparing two kernels — but a claim about the engine must be made at (or corrected to)
the engine's batch, and the row's own `batch` column is the thing to read first.

## A ROW'S POSITION IN THE PROCESS DECIDES ITS VALUE — so quote the batch AND the arm, not just the row

`gdn_step_probe` measured the same `native_gdn_step` batch-8 row three times inside ONE process:
**0.2641 ms** the first time it ran, then **0.0428 ms** twice more (and 0.4478 ms at batch 1).  That is a
first-touch/warm artifact of the process, not a property of the kernel or its state, and it explains the
port's own discrepancy (`gdn_step_pair`'s native row read 0.1072 where the batch sweep read 0.0427).  So:

* **`gdn_step_probe` re-uploads the state before EVERY hot row**, so a state that decays across a long timed
  region cannot confound a comparison, and it prints the batch beside each row.
* **A `cold` row cycles 36 distinct 3 MiB states (108 MiB, over the 24 MB L2) at batch 128** — the engine
  owns one state per GDN layer, so a single replayed buffer is L2-hot in a way the engine's never is.  The
  footprint is worth **1.79x** on the Arc (0.0345 -> 0.0619 ms), and **device-local vs host-visible is not
  the difference** (0.0619 vs 0.0636 ms).
* **`gdn_step_unroll` compares BUILDS, bitwise.**  It dispatches the KU=1 (rolled), KU=8 and SHIPPED
  `native_gdn_step` — all three compiled from the same source by `run_bench.sh` — onto identical inputs and
  prints `BITEXACT <field> <n>/<N> differ`, naming the first mismatching index and both values.  It is
  **demonstrated to fail**: substituting the legacy `gdn_step.spv` (the same rule, a different rounding
  order) for the reference gives `615347/786432` and `6144/6144` differs.  A check whose failure path has
  never been exercised is not a check.

## What is measured

| kernel (shader) | shape | unit |
|---|---|---|
| `gdn_conv_step` | C=2560 d_conv=4 | elements/s (outputs) |
| `gdn_l2_norm` | rows=48 (h_v) cols=128 (S) | elements/s |
| `gdn_beta_gate` | h_v=48 | elements/s |
| `gdn_gate` | h_v=48 n_tokens=64 | elements/s |
| `gdn_step` | S=128 h_k=16 h_v=48 (3 MiB state) | GMAC/s (3·S MACs per output) |
| `gdn_out_norm` | h_v=48 S=128 | elements/s |
| `iq_dequant_f32` BF16 / IQ4_NL / IQ2_S | 256 superblocks (65536 floats); IQ2_S also at 1024 (262144); **IQ2_S and IQ4_NL also at 12,800 - ONE EXPERT'S PROJECTION (3,276,800 floats), the shape the engine actually dispatches** | elements/s |
| `iq2s_mmvq` | n_in=2560 n_out=512 and 2048, ncols=1 | GMAC/s (n_in MACs per output) |
| `sampler_kernel_f32` (the ONE-BLOCK fallback) | vocab=248320, n_tokens=1 | elements/s (logits scanned) |
| `sampler_split` (the engine's DEFAULT) | vocab=248320, n_tokens=1 and 64 | elements/s (logits scanned) |
| `quantize_q8_0` | n=65536 (2048 blocks) — **skipped where the device has no `shaderFloat64`** | elements/s |
| `quantize_q8_1` | n_in=2560 ncols=8 | elements/s |
| `quantize_q8_K` | n=65536 (256 blocks) | elements/s |
| `rope_neox` vs `native_rope_apply` | rows=512 head_dim=256 n_rot=64 | elements/s |
| `router_top10_f32` vs `native_router_top10` | n_tokens=16, n_expert=512, k=10 | elements/s |
| `moe_combine_f32` vs `native_moe_combine` | n_embd=2560 k=10 shared=1 | elements/s |
| `rms_norm` vs `native_qsa_rms_norm_weighted` | rows=128 cols=2560 | elements/s |
| `qsa_gate_apply_f32` vs `native_qsa_gate_apply` | n_head=24 head_dim=256 | elements/s |
| `gdn_conv_step` vs `native_gdn_conv_silu` | C=2560 d_conv=4 | elements/s (outputs) |
| `gdn_conv_step`+`silu_f32` vs `native_gdn_conv_silu` | C=2560 d_conv=4 (the 2-dispatch legacy chain) | elements/s |
| `gdn_l2_norm` vs `native_gdn_l2_norm` | rows=48 cols=128 | elements/s |
| `gdn_beta_gate` vs `native_gdn_beta_gate` | h_v=48 | elements/s |
| `gdn_gate` vs `native_gdn_gate` | h_v=48 n_tokens=1 | elements/s |
| `gdn_out_norm` vs `native_gdn_out_norm` | h_v=48 S=128 | elements/s |
| `gdn_step` vs `native_gdn_step` | S=128 h_k=16 h_v=48 (3 MiB state) | GMAC/s (3·S MACs per output) |
| `scale`+`gdn_step` vs `native_gdn_step` | S=128 h_k=16 h_v=48 (the 2-dispatch legacy chain) | GMAC/s |
| `fused_gdn_conv_l2` vs `native_gdn_conv_silu`+2× `native_gdn_l2_norm` | C=10240 qk_heads=32 d_conv=4 (the 3-dispatch native chain) | elements/s |
| `fused_gdn_ab` vs 2× `bf16_mmvf_f32` + `native_gdn_beta_gate` + `native_gdn_gate` | h_v=48 n=2560 (the 4-dispatch chain) | elements/s |
| `fused_gdn_step_norm` vs `native_gdn_step` + `native_gdn_out_norm` | S=128 h_k=16 h_v=48 (3 MiB state; the 2-dispatch chain) | GMAC/s |
| `gdn_step_probe` — the grid shape printed against the card's lanes, the hot batch sweep (1/8/64/128) with the state RE-UPLOADED per row, and the engine's real **36-state (108 MiB) footprint** cycled at batch 128 in host-visible AND device-local memory | S=128 h_k=16 h_v=48 (3 MiB state) | ms/dispatch (GMAC/s) |
| `gdn_step_unroll` — the KU=1 (rolled), KU=8 and SHIPPED builds of `native_gdn_step.comp` (all from the SAME source via `run_bench.sh`), compared **BITWISE** on state and `o` and then timed hot + through the 36-state footprint | S=128 h_k=16 h_v=48 (3 MiB state) | ms/dispatch + `BITEXACT n/N differ` |
| `gemm_prefill` — the four prefill GEMM schedules: `gemm_prefill_f16_m8` (matrix units, operands loaded straight from GLOBAL memory), `gemm_prefill_f16_m8_staged` (same tile, operands staged in SHARED memory as `mul_mm.comp` does), `gemm_prefill_fma` (tiled FMA) and `gemm_prefill_fma_small` (untiled FMA) | `T=8/16/64/199 x { gate/up N=1280 K=2560, down N=2560 K=640 }` — the engine's own expert shapes, one arm per schedule per shape | GMAC/s (T·N·K) |

| `iq1m_mmvq` — the IQ1_M weight row against q8_1 activations (one workgroup per row), at the engine's gate/up (`n_out=1280`) and down (`n_out=2560`) shapes, `ncols=1` and `ncols=3`, in mapped and DEVICE_LOCAL memory | `n_in=2560`, `n_out=512/1280/2560` | ms/dispatch (GMAC/s) |
| `dispatch_gap` — the per-dispatch GAP, ATTRIBUTED. Holds the work per dispatch constant and moves ONE structural property at a time: `gap_uniform` (K copies of `scale`, one mapped buffer), `gap_altshader` (`scale` <-> `add`: a DIFFERENT pipeline every dispatch, same grid, same buffer), `gap_devlocal` (DEVICE_LOCAL buffer), `gap_altbuffer` (128 views of ONE 1 GiB buffer, 8 MiB apart), `gap_engineshape` (all three at once), and `gap_batch` (`scale` at K = 1..1408 in ONE command buffer, which yields the fixed/marginal split F and c) | `scale`/`add` n=16384, grid 64x256 | ms/dispatch |

**WHY `dispatch_gap` EXISTS.** The engine's recorded replay costs **64.0 µs per dispatch** and its live
prefill **152.5 µs**, against this file's **5-20 µs** "in-stream marginal" — the comparison that produced
the port's "largest unexplained number". `dispatch_gap` tests the four overhead hypotheses one at a time, in
one process, and **falsifies all four**: a different pipeline every dispatch, a device-local buffer, 128
descriptor targets spread over 1 GiB, and all three at once each land within 20% of a settled uniform
baseline (3.7-4.4 µs against 3.8 µs). What the arm does establish is the split: **F = 67 µs per submit and
c = 3.3 µs marginal per dispatch** for a trivial kernel, and the engine pays the same F (a single-dispatch
live flush measures 70 µs in the real run). **The 64 µs is a mixture average, and the row this file was
missing is `iq1m_mmvq`:** the window's own weight-reading expert GEMV family measures **99.5-136 µs** per
dispatch at the engine's shapes, not 5-20. Two further traps the arm documents: the FIRST row measured in a
process reads ~4.5x its settled value (`gap_uniform` 17.2 µs vs the same configuration's 3.8 µs later), and
`iq1m_mmvq` at `ncols=3` costs **51.8 µs against 111.0 µs at `ncols=1`** — 3x the work for half the
per-dispatch cost, which is the measured size of the "fewer dependent pairs" lever.

The **sampler is measured last on purpose**: its one-block top-k is a single workgroup sweeping the whole
vocabulary `k` times, the port's heaviest single dispatch, and on one device (see below) it is heavy enough
to trip a driver timeout.  Running it last means a reset there costs only that row.  The split row (the
engine's default - see the sampler section below) is measured in the same pass, at the single-token shape and
at the engine's 64-row bound.

## Baseline — measured 2026-10-05

`reps=9` (sampler 5), median ms; the logs carry min/max and the batch.  `–` = not measured on that device.

### `the build box` (Arc Pro B70 / ANV, and the Ryzen iGPU / RADV, and llvmpipe)

| kernel | Arc B70 (ms) | Ryzen iGPU (ms) | llvmpipe (ms) |
|---|---:|---:|---:|
| `gdn_conv_step` | 0.0297 | 0.0074 | 0.0231 |
| `gdn_l2_norm` | 0.0198 | 0.0059 | 0.0762 |
| `gdn_beta_gate` | 0.0037 | 0.0010 | 0.0136 |
| `gdn_gate` | 0.0050 | 0.0028 | 0.0212 |
| `gdn_step` | 0.0469 | 0.5313 | 0.5015 |
| `gdn_out_norm` | 0.0059 | 0.0064 | 0.0782 |
| `iq_dequant_f32` BF16 | 0.0130 | 0.0195 | 0.1444 |
| `iq_dequant_f32` IQ4_NL | 0.0133 | 0.0220 | 0.1456 |
| `iq_dequant_f32` IQ2_S @256 | 0.0145 | 0.0458 | 0.1712 |
| `iq_dequant_f32` IQ2_S @1024 | 0.0158 | 0.1483 | 0.5946 |
| `iq_dequant_f32` IQ2_S @12800 | 0.0554 | 1.8197 | 6.7747 |
| `iq_dequant_f32` IQ4_NL @12800 | 0.0298 | 0.5709 | 6.0915 |
| `iq2s_mmvq` n_out=512 | 0.0224 | 0.2502 | 1.9112 |
| `iq2s_mmvq` n_out=2048 | 0.0464 | 0.9762 | 6.2754 |
| `quantize_q8_0` | 0.0265 | 0.0573 | 0.0693 |
| `quantize_q8_1` | 0.0095 | 0.0159 | 0.1340 |
| `quantize_q8_K` | 0.0875 | 0.2039 | 0.1938 |
| `sampler_kernel_f32` | **546.90** | **299.57** | **1164.75** |

Arc derived rates: `gdn_step` **50.3 GMAC/s**; `iq2s_mmvq` n_out=2048 **112.9 GMAC/s**; `iq_dequant` BF16
~5.0 Gelem/s (65536 outputs / 13 µs); `quantize_q8_K` 0.75 Gelem/s.

### `the Xeon box` (7900 XTX / RADV NAVI31, Quadro K620 / NVIDIA, and llvmpipe)

| kernel | 7900 XTX (ms) | Quadro K620 (ms) | llvmpipe (ms) |
|---|---:|---:|---:|
| `gdn_conv_step` | 0.0043 | 0.0073 | 0.0894 |
| `gdn_l2_norm` | 0.0040 | 0.0113 | 0.1355 |
| `gdn_beta_gate` | 0.0026 | 0.0027 | 0.0520 |
| `gdn_gate` | 0.0038 | 0.0046 | 0.0902 |
| `gdn_step` | 0.1050 | 0.4859 | 0.9662 |
| `gdn_out_norm` | 0.0036 | 0.0125 | 0.1451 |
| `iq_dequant_f32` BF16 | 0.0140 | 0.0391 | 0.4210 |
| `iq_dequant_f32` IQ4_NL | 0.0094 | 0.0343 | 0.4224 |
| `iq_dequant_f32` IQ2_S @256 | 0.0155 | 0.0305 | 0.4952 |
| `iq_dequant_f32` IQ2_S @1024 | 0.0162 | 0.0824 | 1.6704 |
| `iq2s_mmvq` n_out=512 | 0.0154 | 0.1932 | 6.6139 |
| `iq2s_mmvq` n_out=2048 | 0.0198 | 0.6887 | 23.7802 |
| `quantize_q8_0` | 0.0175 | 0.1440 | 0.2225 |
| `quantize_q8_1` | 0.0075 | 0.0277 | 0.2751 |
| `quantize_q8_K` | 0.0732 | 0.2394 | 0.8536 |
| `sampler_kernel_f32` | **202.03** | **353.83** | **5627.97** |

XTX derived rates: `gdn_step` **22.5 GMAC/s**; `iq2s_mmvq` n_out=2048 **264.3 GMAC/s** (the fastest device
measured on every kernel).

### The class-B NATIVE vs LEGACY pairs — measured 2026-10-05

The performance tier's first four kernels: each NATIVE fast path timed against the legacy kernel it replaces,
**at the same shape, on the same device**.  `run_bench.sh` now compiles both sides from source and each pair
prints an `XPAIR` line: `native/legacy`, so **< 1.0 means the native kernel is faster**.  `reps=9`.

| pair (native ← legacy) | Arc B70 med (ms) native / legacy | native/legacy | Ryzen iGPU | native/legacy | llvmpipe | native/legacy |
|---|---:|---:|---:|---:|---:|---:|
| `native_rope_apply` ← `rope_neox` | 0.0084 / 0.0280 | **0.301** | 0.0490 / 1.2242 | **0.040** | 0.0512 / 0.1121 | 0.457 |
| `native_router_top10` ← `router_top10_f32` | 0.0245 / 0.3125 | **0.078** | 0.0300 / 0.3842 | **0.078** | 0.2036 / 0.1644 | 1.238 |
| `native_moe_combine` ← `moe_combine_f32` | 0.0058 / 0.0058 | 0.998 | 0.0059 / 0.0060 | 0.988 | 0.0224 / 0.0227 | 0.986 |
| `native_qsa_rms_norm_weighted` ← `rms_norm` | 0.0107 / 0.0106 | 1.007 | 0.1338 / 0.1198 | 1.117 | 0.2214 / 0.2240 | 0.988 |

The same pairs on the **box `the Xeon box`** — the RX 7900 XTX is the primary RADV target:

| pair | XTX (RADV NAVI31) med (ms) native / legacy | native/legacy | K620 (nvidia) | native/legacy |
|---|---:|---:|---:|---:|
| `native_rope_apply` ← `rope_neox` | 0.0076 / 0.0644 | **0.118** | 0.0482 / 0.3169 | 0.152 |
| `native_router_top10` ← `router_top10_f32` | 0.0134 / 0.1641 | **0.082** | 0.0600 / 0.1609 | 0.373 |
| `native_moe_combine` ← `moe_combine_f32` | 0.0040 / 0.0039 | 1.018 | 0.0119 / 0.0112 | 1.056 |
| `native_qsa_rms_norm_weighted` ← `rms_norm` | 0.0060 / 0.0060 | 0.988 | 0.0209 / 0.0117 | 1.795 |

**The honest reading, including the pair that is NOT a win.**

* **RoPE is a genuine 3.3× on the Arc, 8.5× on the XTX and 25× on the RADV iGPU** (2.2× on llvmpipe).  The
  legacy kernel is ONE THREAD PER ROW (the CUDA's own decomposition), so at 512 rows it launches 2 workgroups;
  the native kernel is one thread per (row, PAIR) - 512 workgroups - and computes the angle on device.  Same
  shape, same device.
* **The router is 12.8× on the Arc, 12.2× on the XTX and 12.8× on the iGPU.**  Both kernels are one workgroup
  per token, and the native body's win here survives the port: this port's native shader reduces with the
  port's pairwise trees, while the legacy `router_top10_f32` sums 512 experts on ONE lane with Kahan
  compensation and runs its ten selection passes through a single-lane combine.  That is the cost the native
  path removes.
* **`native_moe_combine` is a WASH (0.998 on the Arc, 1.018 on the XTX).**  Both are elementwise, one thread
  per column, so there is no algorithmic difference to win - the native body's only advantage (plain f32
  instead of fma+Kahan) is not a throughput difference.  Recorded as measured, not tuned.
* **`native_qsa_rms_norm_weighted` is NEUTRAL on the Arc (1.007) and 12% SLOWER on the RADV iGPU.**  Both
  kernels are one workgroup per row with the same stride loop; the native body's block-per-row reduction is
  not faster than the legacy warp-per-row one at 2560 columns, and on RADV the extra shared traffic costs a
  little.  **This is a finding, not a defect** - a native kernel need not be faster, and the capability
  contract still requires the answer to be honest; the flag has since flipped TRUE (batch 5 ported its last gated
  symbol, `native_qsa_gate_apply`, so every symbol the flag gates now has a shader).  See `STATUS.md`.
* **The K620 (a Kepler Quadro) is where the native reductions HURT**: `native_qsa_rms_norm_weighted` is 1.795×
  the legacy there, because the native body's block-per-row tree does more shared-memory traffic than the
  legacy warp-per-row warp-shuffle on a device with no fast shared path.  Reported, not hidden.

The pairs are measured through the same fence-clock method as everything else here, and on the Arc, the XTX and
the iGPU the kernel batch is above the ~5-15 µs floor; on llvmpipe the `native_router_top10` pair sits at the
floor for the native row (0.2036 ms for 16 tokens) and reads slightly slower than legacy there - a
toolchain/execution-model artifact of a CPU driver, not a device result.  Both rows are printed so the reader
sees it.

### The class-B QSA GATE pair — `native_qsa_gate_apply` ← `qsa_gate_apply_f32` — measured 2026-10-05

The last symbol `native_qsa_enabled()` gates (batch 5).  Same `XPAIR` convention (`native/legacy`, **< 1.0 means
the native kernel is faster**); `reps=9`, shape `n_head=24 head_dim=256` (the artifact).  **There is NO
two-dispatch chain to measure here** — the QSA layer's gate is ONE dispatch either way
(`layer.cpp:1010-1012`) — so this is a drop-in pair and only the single pair is reported.

| pair (native ← legacy) | Arc B70 med (ms) n / l | native/legacy | Ryzen iGPU | native/legacy | lvp (the build box) | native/legacy |
|---|---:|---:|---:|---:|---:|---:|
| `native_qsa_gate_apply` ← `qsa_gate_apply_f32` | 0.0048 / 0.0048 | 1.001 | 0.0213 / 0.0217 | 0.984 | 0.0043 / 0.0042 | 1.018 |

The same pair on the **box `the Xeon box`**:

| pair | XTX (RADV NAVI31) med (ms) n / l | native/legacy | K620 (nvidia) | native/legacy | lvp (box) | native/legacy |
|---|---:|---:|---:|---:|---:|---:|
| `native_qsa_gate_apply` ← `qsa_gate_apply_f32` | 0.1011 / 0.0992 | 1.019 | 0.0049 / 0.0054 | 0.904 | 0.0022 / 0.0020 | 1.120 |

**A WASH on all six devices (0.904–1.120), and that is the expected result.**  Both kernels are one thread per
output element with no reduction and no shared memory, and the RULES are identical — the native body computes
`attn * sigmoid(second-half gate)` in f32 (`expf`), the legacy CUDA in f64; because the target has no
`shaderFloat64`, this port's legacy shader **already** computes in f32, so the two device shaders agree to within
the transcendental gap.  The XTX's 1.019 is a 2 µs difference on a 6.1k-element dispatch, at the fence-clock
resolution; the K620's 0.904 is the same magnitude the other way.  **Recorded as measured, not tuned** — a native
kernel is not required to be faster, and the point of this increment is the branch, not the throughput.

### The DEFAULT QSA decode attention — `qsa_decode_attn` (SOLO row) — measured 2026-10-05

`qsa_decode_attn_step` (`layer.cpp:980`) is the engine's DEFAULT decode attention (the `g_fast_attn` branch, whose
defaults the shipped launch keeps) and had no shader in this tree until this batch.  The port's shader
(`qsa_decode_attn.comp`) re-derives the engine's CHUNK+MERGE CUDA onto **one workgroup per query head with
barrier-tree reductions** (subgroup ops are banned here) and an ONLINE softmax, needing no scratch.  It is a
**SOLO** row — there was no second implementation to pair against — timed at the artifact's geometry
(`n_head=24 kv_heads=2 head_dim=256 page_size=4`) across the engine's real selection widths
(`qsa_selection_width`, `idx_top_k = 2048`).  `reps=3 warmups=1 batch=1`; `the build box`'s Arc B70.

| `qsa_decode_attn` | Arc B70 med (ms) |
|---|---:|
| `n_ids=256` | **0.3797** |
| `n_ids=1024` | **1.2946** |
| `n_ids=2048` (the engine's real width) | **2.5203** |

**The cost is LINEAR in `n_ids`, and that is the honest shape of this kernel:** it does ONE workgroup barrier-tree
reduction PER CELL per head, because the port's reduction rule bans subgroup ops and the CUDA's chunked
decomposition (each block reducing 64 cells, then a merge) is the PERFORMANCE form this port did not take.  At the
artifact's 12 QSA layers a ~2.5 ms per-layer attention is the correctness-first price; the row is recorded so the
next performance increment has a baseline.  Bit-identity with the chunked CUDA is NOT claimed (the softmax
summation order differs); the gate measures the difference against a double transcription of the rule (worst rel
9.65e-04 on the masked arm, within the abs floor).

### The class-B NATIVE vs LEGACY pairs, batch 2 — the GDN / DeltaNet MIXER — measured 2026-10-05

The mixer runs on **36 of the model's 48 layers**.  These are the first three native mixer kernels, each timed
against the legacy kernel it replaces at the same shape on the same device, plus (for the conv) against the
**two-dispatch legacy chain** the layer actually issues.  Same `XPAIR` convention: `native/legacy`, **< 1.0
means the native kernel is faster**; `reps=9`.

| pair (native ← legacy) | Arc B70 (ms) native/legacy | ratio | Ryzen iGPU | ratio | XTX (box) | ratio | K620 (box) | ratio | llvmpipe (the build box/box) | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_gdn_conv_silu` ← `gdn_conv_step` | 0.0047 / 0.0050 | **0.938** | 0.0067 / 0.0074 | **0.909** | 0.0018 / 0.0026 | **0.694** | 0.0073 / 0.0078 | **0.936** | 0.0189 / 0.0214 | 0.881 |
| `native_gdn_conv_silu` ← `gdn_conv_step`+`silu_f32` (2 dispatches) | 0.0047 / 0.0082 | **0.574** | 0.0067 / 0.0088 | **0.764** | 0.0018 / 0.0033 | **0.544** | 0.0073 / 0.0101 | **0.720** | 0.0189 / 0.0377 | 0.501 |
| `native_gdn_l2_norm` ← `gdn_l2_norm` | 0.0050 / 0.0050 | 0.997 | 0.0059 / 0.0059 | 1.013 | 0.0024 / 0.0026 | 0.938 | 0.0116 / 0.0123 | 0.942 | 0.0679 / 0.0692 | 0.981 |
| `native_gdn_beta_gate` ← `gdn_beta_gate` | 0.0037 / 0.0037 | 1.011 | 0.0010 / 0.0010 | 1.045 | 0.0012 / 0.0011 | 1.068 | 0.0025 / 0.0029 | 0.865 | 0.0118 / 0.0116 | 1.016 |

**The honest reading, including the two pairs that are NOT wins.**

* **`native_gdn_conv_silu` is a win everywhere, and a bigger win against what the branch runs.**  Per DISPATCH
  it writes a second output and computes the SiLU, yet it beats the `gdn_conv_step` it replaces by 6-31%
  (0.694-0.938 across the four GPUs).  The legacy branch is `gdn_conv_step` -> a D2D copy -> `silu_f32`
  (`layer.cpp:255-257`); the copy cannot be timed as a kernel, but the two KERNELS can, and the native one
  dispatch is **1.3-2.1x faster than that chain** (0.481-0.764).  Both rows are printed.
* **`native_gdn_l2_norm` is a WASH (0.938-1.039).**  The native rule is numerically the SAME as the legacy's
  (`x / sqrt(sum(x^2)+eps)`; the `1/S` and `1/sqrt(S)` factors cancel), and both kernels are one workgroup per
  128-wide row - the arithmetic change (f32 sums, a `rsqrtf` of the mean form, a folded `scale_after`) buys no
  throughput.  Recorded as measured.
* **`native_gdn_beta_gate` is a WASH (0.865-1.068).**  Its rule is `1/(1+expf(-x))`, the SAME expression as the
  legacy `sigmoid_f`, one thread per head either way - nothing to win.  On the Arc/iGPU/XTX it reads 1-7%
  SLOWER, which is run-to-run noise at a dispatch of 48 elements, but it is reported rather than hidden.
* **A native kernel is not required to be faster.**  The batch's value for these two is that the ONE
  `native_gdn_enabled()` flag now has all three of its simple mixer stages on the native arithmetic path; the
  flag stays false until the six remaining gated symbols land (see `NEXT.md`).

### The class-B FUSED GDN PATHS, batch 4 — measured 2026-10-05

The three fused mixer paths, each timed against the **multi-dispatch chain it replaces** (that is where a fusion
shows — the batches so far found the win is in REMOVING DISPATCHES) and against the non-fused native kernel(s)
where a comparison exists.  Same `XPAIR` convention (`fused/legacy`, **< 1.0 means the fused path is faster**);
`reps=9`.  Each fused path is ONE recorded dispatch; the chains are recorded with a compute→compute barrier
between dispatches (`time_chain`).

| pair (fused ← what it replaces) | the build box Arc B70 (ms) fused/chain | ratio | Ryzen iGPU | ratio | llvmpipe (the build box) | ratio |
|---|---:|---:|---:|---:|---:|---:|
| `fused_gdn_conv_l2` ← conv_silu + 2× l2_norm (**3 dispatches**) | 0.0059 / 0.0131 | **0.452** | 0.0212 / 0.0298 | **0.712** | 0.0705 / 0.1259 | **0.560** |
| `fused_gdn_conv_l2` ← `native_gdn_conv_silu` (1 dispatch) | 0.0059 / 0.0053 | 1.122 | 0.0212 / 0.0235 | 0.903 | 0.0705 / 0.0252 | 2.803 |
| `fused_gdn_ab` ← 2× bf16_mmvf + beta_gate + gate (**4 dispatches**) | 0.0075 / 0.0188 | **0.398** | 0.0240 / 0.0273 | **0.878** | 0.1319 / 0.1773 | **0.744** |
| `fused_gdn_ab` ← `bf16_mmvf_f32` (1, one row set) | 0.0075 / 0.0066 | 1.136 | 0.0240 / 0.0128 | 1.868 | 0.1319 / 0.0742 | 1.776 |
| `fused_gdn_step_norm` ← native_gdn_step + native_gdn_out_norm (**2 dispatches**) | 0.0442 / 0.0476 | **0.929** | 0.4148 / 0.4202 | **0.987** | 0.4247 / 0.4566 | **0.930** |
| `fused_gdn_step_norm` ← `native_gdn_step` (1 dispatch) | 0.0442 / 0.0433 | 1.021 | 0.4148 / 0.4154 | 0.998 | 0.4247 / 0.3887 | 1.092 |
| `fused_gdn_step_norm` ← `native_gdn_out_norm` (1; NOT like-for-like) | 0.0442 / 0.0059 | 7.533 | 0.4148 / 0.0065 | 63.722 | 0.4247 / 0.0683 | 6.220 |

The same rows on the **box `the Xeon box`** (RX 7900 XTX / RADV NAVI31 and Quadro K620 / NVIDIA):

| pair (fused ← what it replaces) | XTX (ms) fused / chain | ratio | K620 (ms) | ratio | llvmpipe (box) | ratio |
|---|---:|---:|---:|---:|---:|---:|
| `fused_gdn_conv_l2` ← conv_silu + 2× l2_norm (3) | 0.0026 / 0.0045 | **0.584** | 0.0163 / 0.0298 | **0.547** | 0.1845 / 0.3691 | **0.500** |
| `fused_gdn_conv_l2` ← `native_gdn_conv_silu` (1) | 0.0026 / 0.0022 | 1.175 | 0.0163 / 0.0150 | 1.089 | 0.1845 / 0.1206 | 1.530 |
| `fused_gdn_ab` ← 2× bf16_mmvf + beta_gate + gate (4) | 0.0030 / 0.0065 | **0.466** | 0.0289 / 0.0332 | **0.869** | 0.2731 / 0.4293 | **0.636** |
| `fused_gdn_ab` ← `bf16_mmvf_f32` (1, one row set) | 0.0030 / 0.0032 | 0.946 | 0.0289 / 0.0147 | 1.969 | 0.2731 / 0.1563 | 1.747 |
| `fused_gdn_step_norm` ← step + out_norm (2) | 0.0509 / 0.0507 | 1.003 | 0.3597 / 0.3620 | **0.994** | 0.9909 / 1.0932 | **0.906** |
| `fused_gdn_step_norm` ← `native_gdn_step` (1) | 0.0509 / 0.0504 | 1.009 | 0.3597 / 0.3550 | 1.013 | 0.9909 / 0.9337 | 1.061 |
| `fused_gdn_step_norm` ← `native_gdn_out_norm` (1; NOT like-for-like) | 0.0509 / 0.0028 | 17.945 | 0.3597 / 0.0123 | 29.310 | 0.9909 / 0.1443 | 6.867 |

**And the ONE non-win it produced, reported as measured: the XTX's `fused_gdn_step_norm` chain pair reads 1.003**
(0.0509 vs 0.0507 ms) — a wash inside run noise.  The XTX's step is fast and memory-bound (0.050 ms for 3 MiB),
so the second dispatch (`native_gdn_out_norm`, 0.0028 ms) fits inside the same fence window and the fusion buys
nothing there — the SAME effect batch 3 measured for the XTX's `scale`+`gdn_step` chain (1.022).  Every other
chain pair on every other device is a win (0.466–0.994).

**The honest reading, including the pairs that are NOT wins.**

* **Every fused path BEATS the multi-dispatch chain it replaces on every device measured, with ONE exception at a
  wash (0.398–1.003).**  The conv+L2 path is 1.7–2.2× the `native_gdn_conv_silu`+`2× native_gdn_l2_norm` chain;
  the AB path is 1.15–2.5× the `2× bf16_mmvf + beta_gate + gate` chain; the step+norm path is ~1.01–1.13× the
  `native_gdn_step + native_gdn_out_norm` chain SAVE the XTX, where that pair reads **1.003** (a wash — the XTX's
  memory-bound step leaves no room for a 0.0028 ms second dispatch to matter; see above).  This is the same
  finding as batches 2–3: a fusion's win here is the dispatches it removes, not arithmetic.
* **The fused-vs-SINGLE-native rows are washes-to-slower, and that is expected.**  Per dispatch the fused path
  does MORE than any one kernel it replaces: `fused_gdn_conv_l2` reads the conv inputs and writes the normed
  output (1.122 / 0.903 / 2.803 the `native_gdn_conv_silu` it also subsumes); `fused_gdn_ab` does BOTH mat-vecs
  and BOTH epilogues (1.136 / 1.868 / 1.776 one `bf16_mmvf_f32`); `fused_gdn_step_norm` does the whole step PLUS
  the norm (1.021 / 0.998 / 1.092 `native_gdn_step`).  Recorded as measured, not tuned.
* **The fused-vs-`native_gdn_out_norm` row (6.2–63.7) is NOT a like-for-like fusion ratio.**  The fused dispatch
  still carries the whole 3 MiB step (~0.42 ms) while the standalone out_norm is a ~0.006 ms 48-workgroup
  elementwise pass — the ratio is the step's cost over a ~70× smaller kernel.  Printed so the reader sees it;
  the like-for-like comparator is the two-dispatch chain above.
* **The llvmpipe conv/L2 rows are above the fence-clock floor for the chain and near it for the fused path**, so
  the CPU driver's 2.803-vs-`native_gdn_conv_silu` is a floor/toolchain artifact of comparing one fused pass
  against one smaller pass, not a device result; the CHAIN ratio (0.560) is the meaningful llvmpipe number.

### The class-B NATIVE vs LEGACY pairs, batch 3 — the REST of the GDN / DeltaNet MIXER — measured 2026-10-05

The remaining three native mixer kernels, completing the six.  Same `XPAIR` convention (`native/legacy`, **< 1.0
means the native kernel is faster**); `reps=9`.  For `native_gdn_step` the legacy branch runs a SECOND dispatch
the native kernel fuses (the `1/sqrt(S)` readout scale, applied by `scale_inplace` at `layer.cpp:276`), so that
pair is ALSO measured against the two-dispatch chain.

| pair (native ← legacy) | Arc B70 (ms) native/legacy | ratio | Ryzen iGPU | ratio | XTX (box) | ratio | K620 (box) | ratio | llvmpipe (the build box/box) | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_gdn_gate` ← `gdn_gate` | 0.0041 / 0.0042 | 0.998 | 0.0014 / 0.0015 | 0.901 | 0.0021 / 0.0020 | 1.044 | 0.0032 / 0.0031 | 1.037 | 0.0123 / 0.0126 · 0.0544 / 0.0523 | 0.980 / 1.042 |
| `native_gdn_out_norm` ← `gdn_out_norm` | 0.0061 / 0.0061 | 0.995 | 0.0065 / 0.0065 | 1.000 | 0.0035 / 0.0031 | 1.144 | 0.0119 / 0.0117 | 1.020 | 0.0680 / 0.0698 · 0.1399 / 0.1429 | 0.974 / 0.979 |
| `native_gdn_step` ← `gdn_step` | 0.0437 / 0.0476 | **0.917** | 0.4133 / 0.5327 | **0.776** | 0.0924 / 0.0977 | **0.946** | 0.3556 / 0.4909 | **0.724** | 0.3864 / 0.4464 · 0.9369 / 0.9937 | **0.866 / 0.943** |
| `native_gdn_step` ← `scale`+`gdn_step` (2 dispatches) | 0.0437 / 0.0504 | **0.867** | 0.4133 / 0.5358 | **0.771** | 0.0924 / 0.0904 | 1.022 | 0.3556 / 0.4909 | **0.724** | 0.3864 / 0.4661 · 0.9369 / 1.0778 | **0.829 / 0.869** |

**The honest reading.**

* **`native_gdn_step` is a WIN against the legacy kernel on EVERY device measured (0.724–0.946 pair), and it is
  a MEMORY-TRAFFIC win, not a compute one.**  Both kernels do the same two S-long passes; the legacy kernel's
  first pass STORES the decayed state back to the (S, h_v, S) buffer, while the native body contracts the
  UNDECAYED state and folds the decay into the second pass — so the native moves ~one third less state traffic.
  **Against the two-dispatch legacy chain it is a win on five of the six GPUs (0.724–0.869) but NOT on the
  XTX**, where the chain reads 1.022: the XTX's step is fast and memory-bound (0.098 ms) and the extra
  `scale_inplace` dispatch (2048 q elements) fits in the same fence window, so the fused kernel's advantage is
  inside run noise there.  Both rows are printed.
* **`native_gdn_gate` (0.901–1.044) and `native_gdn_out_norm` (0.974–1.144) are WASHES-with-noise.**  At the
  layer's shapes (gate: 48 heads, one token; out_norm: one row per head) both do the same work per element as the
  legacy kernel; the largest deviation is the XTX's `out_norm` at 1.144 (native ~14% slower, i.e. ~0.4 µs on a
  0.003 ms row — near the fence-clock floor).  Recorded as measured, not tuned.
* **A MEASUREMENT THAT CHANGED THE SHIPPED KERNEL, and it is the batch's real finding.**  The native `step` body
  is ONE 32-LANE WARP per column (four rows/lane in registers, `__shfl_xor_sync`).  Subgroup ops are banned in
  this port, so the warp was ALSO rendered as a workgroup-per-column BARRIER TREE and timed: **1.564x the Arc,
  8.328x the Ryzen iGPU and 43.501x llvmpipe** the legacy kernel (chain 1.471 / 8.078 / 41.597).  The causes are
  both structural: 6144 workgroups × two 8-round barrier trees is a lot of synchronisation, and the
  warp-shaped row ownership makes adjacent invocations read rows `h_v*S` floats apart — 32 cache lines per warp
  instead of one.  The port therefore SHIPS the coalesced one-thread-per-column serial decomposition (which the
  legacy `gdn_step` port already uses; the CUDA's warp shape is a parallelism strategy, not the rule) carrying
  the native arithmetic and the fused readout scale.  The barrier-tree variant is NOT in the tree; its numbers
  are recorded here and in `NEXT.md`/`STATUS.md` as the price of the port's no-subgroup rule at this shape.

## The BF16-projection pair (`bf16_gemv` / `bf16_gemv_split`) — the DEFAULT side of `native_bf16_projections` (2026-10-05)

`project_bf16` (`src/core/layer.cpp:94-100`) selects `bf16_gemv_fp32_mmvf` only while `native_bf16_projections`
is TRUE (`--native`, generate.cpp:1805 → :2286); the setting **defaults false** and the port pins it nowhere, so
the default side — `bf16_gemv` (QSA indexer projections, `split=false`) and `bf16_gemv_split` (GDN alpha/beta,
router logits, `split=true`) — is on the main forward path.  Both are now ported as ONE shared shader, ONE
WORKGROUP per output row (the CUDA's warp/tpr shapes are a parallelism strategy, and subgroup ops are banned
here).  There is **no legacy sibling** to compare against (this IS the non-native branch), so the pair is the
ported `bf16_gemv` against the ported native sibling `bf16_gemv_fp32_mmvf`: the same workgroup-per-row
decomposition, only the activation precision differs (bf16 vs f32), so a WASH is expected.

| pair (ported `bf16_gemv` ← native `bf16_gemv_fp32_mmvf`) | Arc B70 (ms) native/ported | ratio | Ryzen iGPU | ratio | lvp (the build box) | ratio |
|---|---:|---:|---:|---:|---:|---:|
| `bf16_gemv` n_in=2560 n_out=512 | 0.0089 / 0.0089 | 1.000 | 0.1127 / 0.1131 | 0.996 | 0.6626 / 0.7099 | 0.933 |
| `bf16_gemv` n_in=2560 n_out=48  | 0.0066 / 0.0065 | 1.006 | 0.0134 / 0.0134 | 0.997 | 0.0777 / 0.0812 | 0.956 |

**The honest reading.**  A WASH on the GPUs (0.996–1.006), exactly as a same-decomposition drop-in should be: the
only difference is that `bf16_gemv` carries the activation as bf16 (products bf16×bf16, exact in f32, half the
activation bytes) while the native sibling takes it already f32.  llvmpipe reads 0.933 / 0.956 — the
bf16-activation form is marginally FASTER there; reported, not tuned.  **NOTE on the raw log:** the `XPAIR
bf16_gemv n_out=512` line on the GPUs interleaved with the device layer's descriptor-pool-growth notice on
stderr; the ratios above are taken from the two `ROW` medians.

**A variant that is NOT shipped, with its numbers.**  The CUDA's naive ONE-THREAD-PER-ROW decomposition was built
and benchmarked first: at these shapes it is **14–18x slower** than the workgroup form — Arc `split/serial` 0.073
(n_out=512) / 0.057 (48), Ryzen iGPU 0.103 / 0.055, llvmpipe 1.084 / 0.646 — because it is uncoalesced (the
CUDA's own comment: 32 transactions per load at a fixed `i`).  CUDA takes the naive path only below n_out=64,
which this engine never does for `bf16_gemv`, so the port ships the workgroup-per-row rendering.

## THE SAMPLER, MEASURED PROPERLY: the engine's DEFAULT (the split) vs the one-block fallback — 2026-10-05

The baseline above carried the sampler as **one number with a caveat**: `sampler_kernel_f32` 546.9 ms (Arc) /
202.0 ms (XTX), labelled the *one-block fallback* rather than the engine's default.  That caveat is now measured
and the default path is fixed.

**WHICH PATH THE ENGINE TAKES.**  `sample_tokens` (`src/kernels/cuda/sampler.cu:1005-1026`) takes the **SPLIT**
whenever `sampled_path() == Split` (the default — neither `STRATA_OLD_SAMPLER` nor `STRATA_SAMPLER_ONE_BLOCK` set),
`n_blocks = ceil(n_vocab / 4096) <= 64` (`kSplitMaxBlocks`) and `n_tokens <= 64` (`kSplitMaxRows`) and the stream
is not capturing and the scratch allocates.  **At the model's vocab 248,320 that is 61 blocks — inside the bound —
so the SPLIT is what the engine runs on the shipped model**, and the one-block kernel is the FALLBACK (a wider
vocabulary, more than 64 rows, a captured stream, or no scratch).  `run_bench.sh` now measures BOTH, at the same
shape on the same device (`reps=5`, one dispatch per batch; the split accumulates its tail in double, so it is
SKIPPED BY NAME where the device has no `shaderFloat64`).  `split/block < 1.0` means the DEFAULT is faster:

| device | `sampler_kernel_f32` (the ONE-BLOCK fallback) | `sampler_split` (the **DEFAULT**) | split/block | DEFAULT at n_tokens=64 |
|---|---:|---:|---:|---:|
| the build box Arc B70 (intel_icd) | 546.81 ms | **13.50 ms** | **0.025** | 13.97 ms |
| the build box Ryzen iGPU (radeon_icd) | 301.55 ms | **9.06 ms** | **0.030** | 74.91 ms |
| the build box llvmpipe (lvp_icd) | 1171.46 ms | **67.64 ms** | **0.058** | 391.29 ms |

**WHAT THE SPLIT COST BEFORE THE FIX, AND WHY.**  The split was ported correct but slow: **348.95 ms on the Arc /
161.62 ms on the iGPU / 665.46 ms on llvmpipe** at `n_tokens=1` (a focused probe of the same device layer and
shader: one dispatch per replay, median of 5).  Measured, not assumed: **not bandwidth** (the 248,320-float row is
993 KB, microseconds to load once); **not the one-workgroup-per-row decomposition** (64 rows cost about what 1 row
cost — Arc 348.95 -> 384.54 ms pre-fix, 13.50 -> 13.97 ms post-fix — so the workgroups run concurrently and the
cost is per row); **it was a serial scan in the wrong place.**  With the penalty window removed entirely the split
fell to **12.66 ms on the Arc — a 27.6× drop** (the one-block f32 kernel 546.76 -> 210.37 ms).  `sampler_row_topk`
(`common/sampler_select.glsl`) re-read each logit and re-scanned the whole history window on **every one of the `k`
rounds** — `O(k · span · hlen)` — where the engine builds a 4,096-bit bitmap of the block and penalises each element
**once** into registers (`src/kernels/cuda/sampler.cu:690-706`).

**THE FIX.**  `sampler_row_topk` now computes each partition element's penalised logit **once** into the lane's
registers (the lane's `SC_PER_LANE = 4096/256 = 16` slice — the engine's own `s[kSplitPerLane]` shape) and runs the
k rounds over the cached values.  Candidate set, order, tie rule and penalty count are unchanged, so the selection
is byte-for-byte the old one; the include is shared with `coupled_sample.comp`.  **Before -> after: 348.95 -> 13.50
ms (Arc, 25.8×), 161.62 -> 9.06 (iGPU, 17.8×), 665.46 -> 67.64 (llvmpipe, 9.8×).**  Nothing slower was shipped
(nothing was rejected — the single candidate was a win on all three devices).  The stream headroom left on the
table is the engine's stage-1 grid over (61 blocks × rows), which the port's one-workgroup-per-row form does not
take — visible in the `n_tokens=64` column on llvmpipe (391 ms, 5.8× the 1-row figure) and the iGPU (74.9 ms, 8.3×),
while the Arc's 64 workgroups run concurrently (13.97 ms, ~1.03×).

**THE RELEASE NOTE'S CAVEAT, RESTATED.**  546.9 / 202.0 ms was the FALLBACK's cost, never the default's: on the Arc
the default measured 348.95 ms pre-fix, so the headline was 1.6× the default's real cost — and it is now **40×**
above it (546.81 vs 13.50).  The XTX's default cost is **NOT MEASURED** (the box is suspended): **202.0 ms stands
as the XTX ONE-BLOCK FALLBACK figure, and the XTX SPLIT row is PENDING.**

**THE PARAMETERS THE ENGINE ACTUALLY USES, AND THE DECOMPOSITION AT THEM (added 2026-10-05).** The row above
was measured at the HARNESS's parameters — `top_k 64` and `penalty_last_n 64`. The engine's own defaults
(`include/strata/kernels/sampler.hpp`) are **`top_k = 20`** (`sampled_k` keeps 1..63 as given, so k = 20) and
**`penalty_last_n = 0`, i.e. the penalty window is DISABLED** (generate.cpp:250/:6250 set the same). A
performance number quoted at parameters the engine does not use is a number about the probe, so the bench now
measures the engine's DEFAULT beside the old row (`reps=5`, one dispatch per batch; the penalty-cost and
k-round-cost rows are the same instrument with ONE parameter changed, so the differences are the components).

| Row (Arc B70 / intel_icd, med ms) | k | window | Arc | Ryzen iGPU | llvmpipe |
|---|---:|---:|---:|---:|---:|
| `sampler_split` (the row the tables above quote) | 64 | 64 | 13.4965 | 9.1644 | 67.6972 |
| `sampler_split_k64w0` | 64 | 0 | 8.2954 | 6.6868 | 59.0819 |
| `sampler_split_k20w64` | 20 | 64 | 8.0522 | 4.7237 | 29.7570 |
| **`sampler_split_def` (THE ENGINE'S DEFAULT)** | **20** | **0** | **2.8448** | **2.3532** | **20.0418** |
| `sampler_kernel_f32` (one-block fallback) | 64 | 64 | 546.73 | 300.02 | 1172.42 |

**The reading, on the Arc:** the engine's REAL default is **2.84 ms**, not 13.50 — 4.7× lower, because the
default disables the penalty window AND keeps only 20 candidates. The component split, same instrument:
the k-round scan is `k64w0 - k20w0` = 5.45 ms for 44 extra rounds ≈ **0.124 ms per round** (so k=20 ≈ 2.5 ms),
and the penalty-window scan at k=20 is `k20w64 - k20w0` = **5.21 ms** — i.e. **whenever the window is ON it
costs more than the rounds it wraps**; at the default (window off) the rounds are the whole 2.84 ms. The 61
partition merges and the 993 KB row load are the remainder. **Nothing was changed in the shader for this** —
the row is a measurement of what ships, at the parameters the engine uses.

**THE NEXT-LARGEST COMPONENT IS THEREFORE PARAMETER-DEPENDENT, and it is stated as such:** with the shipped
default (`penalty_last_n = 0`) it is the k-round scan over the 61 partitions; with a penalty window enabled it
is the window scan, which the port does per element (`O(hits × hlen)`) where the engine builds a 4,096-bit
block bitmap. Attacking either is a post-integration question — it was descoped here by re-prioritisation (see
`NEXT.md`).

## THE PREFILL GEMM — the matrix-unit schedule against the FMA paths, and the SHARED-MEMORY staging the reference has (measured 2026-10-06, `the build box`, Arc Pro B70)

`strata::prefill::Gemm::f16` (`Y[T x ldy] = X[T x K] . W[N x K]^T`, f16 operands, f32 accumulate) is the prompt
path's one deep kernel, and the engine calls it **once per expert per projection**: an expert's gate/up is
`N = n_ff = 1280, K = n_embd = 2560`, its down is `N = n_embd = 2560, K = n_ff/2 = 640`, and **T is the row-batch
routed to that one expert** - on the 199-token arm that is ~8 tokens for a popular expert, which is why the T
column below starts at 8 rather than at the prompt length.

Four schedules are measured at every shape, each as ONE dispatch per replay of a batch of 8, median of `reps=9`
(all rows in `bench/build/icd-intel_icd.log`):

| shape | cm-global (ms) | cm-staged (ms) | fma-untiled (ms) | fma-tiled (ms) | staged/global | global/untiled | tiled/untiled |
|---|---:|---:|---:|---:|---:|---:|---:|
| gate/up T=8 N=1280 K=2560 | 0.4017 | 1.2930 | 0.1952 | 0.2384 | **3.219** | **2.058** | 1.221 |
| gate/up T=16 | 0.4057 | 1.2985 | 0.2822 | 0.2393 | **3.201** | 1.438 | 0.848 |
| gate/up T=64 | 1.2511 | 3.4052 | 2.8117 | 0.3611 | **2.722** | 0.445 | **0.128** |
| gate/up T=199 | 3.3341 | 9.0432 | 6.3302 | 1.0564 | **2.712** | 0.527 | **0.167** |
| down T=8 N=2560 K=640 | 0.1099 | 0.3345 | 0.0688 | 0.0846 | **3.045** | **1.597** | 1.229 |
| down T=64 | 0.5358 | 1.3594 | 1.1797 | 0.1390 | **2.537** | 0.454 | **0.118** |
| down T=199 | 1.6094 | 4.9149 | 3.3530 | 0.4822 | **3.054** | 0.480 | **0.144** |

`cm-global` = `gemm_prefill_f16_m8.spv` (the shipped matrix-unit kernel: `coopMatLoad` straight from global),
`cm-staged` = `gemm_prefill_f16_m8_staged.spv` (the SAME tile with the operand tiles staged in shared memory, as
llama.cpp's `mul_mm.comp`/`mul_mmq.comp` do - both are built by `run_bench.sh` and by the gate).

**THE `fma-untiled` COLUMN HAS SINCE MOVED, BY 1.6-5.6x, AND THE TABLE ABOVE IS THE PRE-UNROLL BASELINE.**
`gemm_prefill_fma_small.comp` walked its reduction with a RUNTIME bound (`pc.k`), so no compiler could unroll it
and its two global f16 loads were issued one iteration at a time. It now carries a compile-time K unroll
(`-DKU=<n>`, 8 shipped). Measured on the Arc Pro B70, same arm, same shapes (median of `reps=9`):

| shape | pre-unroll | KU=4 | **KU=8 (shipped)** | KU=16 |
|---|---:|---:|---:|---:|
| gate/up T=8 N=1280 K=2560 | 0.1952 | 0.1008 | **0.1025** | 0.1069 |
| gate/up T=16 | 0.2822 | 0.1506 | **0.1519** | 0.1477 |
| gate/up T=64 | 2.8117 | 0.7873 | **0.4994** | 0.6109 |
| gate/up T=199 | 6.3302 | 2.1875 | **1.4690** | 1.5769 |
| down T=8 N=2560 K=640 | 0.0688 | 0.0438 | **0.0439** | 0.0436 |
| down T=64 | 1.1797 | 0.3425 | **0.2245** | 0.2456 |
| down T=199 | 3.3530 | 1.0226 | **0.6445** | 0.6908 |

KU=8 is the best or tied-best at every shape. **Two consequences worth reading off this table:** (a) the unrolled
FMA kernel is now FASTER THAN THE SHIPPED COOPERATIVE-MATRIX DEFAULT at every shape here - the T=8 comparison is
0.1025 against `cm-global`'s 0.4017 and T=199 is 1.4690 against 3.3426 - which the engine's `Gemm::f16` shape
rule does not yet reflect (it sends T >= 8 to the matrix units); (b) end to end the engine gained 5.3% of the
prefill, not the per-call multiple, because `gemm gate/up` + `gemm down` also carry the expert dequant, the
staging and the swiglu. Price a kernel change against the PHASE it lands in.

**THE READING, AND IT HAS THREE PARTS THAT DO NOT AGREE WITH EACH OTHER - WHICH IS THE POINT.**

* **The shared-memory staging is a 2.5-3.2x LOSS at every shape on this card.**  It is not the idea and not the
  barriers: it is the TILE'S ARITHMETIC INTENSITY.  A workgroup here covers `TM = 8` token rows (one
  cooperative-matrix row block - the engine's expert row-batches are ~8 tokens, so a taller block would stage
  mostly zeros), so `CM_BN = 128` columns of W are staged and consumed by ONE row block:
  `8 x 128 x BK` MACs per `(128 + 8) x BK` staged elements = **7.5 MACs per staged element**.  The reference's
  `mul_mm.comp` stages `BM = 64 x BK` and `BN = 64 x BK` and computes `64 x 64 x BK` MACs from them = **16 MACs
  per element** (more once `WMITER`/`WNITER` are counted), which is what pays for the staging, the barriers and
  the shared round trip on Xe2.  Making it pay here needs a TALLER output block (BM 32-64 with a guarded store
  for the blocks that hang off T) - a future increment, and the staggered guard for it is already in the body.
* **At T = 8 - the engine's own expert row-batch - the UNTILED FMA kernel is the fastest of the four** (0.195 ms
  against the matrix units' 0.402 and the tiled kernel's 0.238), and at T >= 64 **the tiled FMA kernel wins by
  2.2-6x** (gate/up T=199: 1.056 against cm 3.334 and untiled 6.330).  Neither of those is the shipped default,
  because an isolated row is not a token rate: the engine's own end-to-end A/B (n=5 per arm, `NEXT.md`) has the
  matrix-unit path 17.4% ahead of the untiled FMA path on the 199-token arm, and a wash for the tiled path
  (19.52 against 19.74 tok/s).  The rows here RANK the kernels; they do not decide the default - the engine
  arm does, and that ordering is exactly the port's oldest lesson (the tiled GEMM was 6.2x in isolation and a
  wash end to end).
* **Both readings are the SAME instrument**, and the caveat that applies to every row above is the one in the
  timing-method section: these are per-dispatch medians of a batch of 8 dispatches into one command buffer in
  the harness's host-visible memory type.  They are a ranking and an in-stream marginal cost; they are NOT
  bandwidth figures.

## THE GROUPED EXPERT GEMV AT THE ENGINE'S SHAPE, THE EMPTY LAUNCH, AND THE `fused_gr_*` GROUP TIED TO DATES (measured 2026-10-06, `the build box`, Arc Pro B70)

Three arms added by the batch that falsified the "grouped GEMV ncols" lever. All rows are the file's standing
instrument (wall clock around a recorded-batch fence, median/batch, device-local unless the row says otherwise).

**`iq1m_controlled`** — the six rows of `iq1m_mmvq` n_out=1280 (ncols 1/3 × mapped/device-local, plus repeats)
in **ONE process, interleaved**. It exists because the committed `ncols=3 51.8 µs` against `ncols=1 111.0 µs`
pair crossed a memory type: measured properly, **mapped 111.0 → 58.2 µs** but **device-local 28.5 → 58.2 µs**.
Quote the memory type with the ncols count, or the ratio is the type.

**`native_grouped_engine`** — `native_gu_any` / `native_down_any` driven at the ENGINE's own shape (IQ3_XXS gu /
IQ4_NL down, n_embd 2560, n_ff 1280, 30 groups = the `--spec 2` window's 3 tokens × top-10, the launcher's
8-window loop). Rows: `gu_1win` / `gu_port8` / `gu_engine1` / `gu_1grp30` / `gu_empty` / `dn_*` plus a **`gy`
sweep** (1,2,4,8,16,30) of both the working and the empty launch. The two results worth keeping: (a) **token
batching is SLOWER than the port's existing per-group form** (`gu_1grp30` 1.4725 ms against `gu_port8` 0.4932
ms/dispatch), and (b) **an EMPTY launch is 65% of the gu call** (0.3168 ms for gu, 0.1606 for down at the
caller's `gy`=30; 0.1092 / 0.0619 at `gy`=1) — it is `~0.102 ms fixed + ~2.8 ns per workgroup`, the same species
as this file's `F = 67 µs per submit`. The working launch is also fastest at `gy`=1.

**`gr_pricing`** — the four `fused_gr_*` kernels at the artifact's geometry (N=2560 HC=4 LR=320), singly and as
the engine's per-token chain: `rs` 14.7 µs, `down` 22.2, `mix` 68.3, `inject` 15.1, and
`fused_gr_read_multi` **0.1114 ms/token** (T=3) / 0.0955 (T=8). These replaced a mixture model's 112.7 µs
placeholder and showed the group is **10% of the verify window, not 38%**.

## THE OTHER LAUNCHERS AUDITED, THE WINDOW-INDEPENDENT STAGES, AND `fused_gr_mix`'s REDUCTION COST (measured 2026-10-06, `the build box`, Arc Pro B70)

Three arms added by the batch that carried the empty-launch cap to the port's other grouped launchers and found
the mechanism is not there. Same standing instrument as the rest of the file (wall clock around a recorded-batch
fence, median/batch, device-local unless a row says otherwise).

**`native_k_mmvq_engine`** — `native_k_mmvq` (Q6_K, `ty=14`) at n_in 2560, n_out 1280, on a ONE-DIMENSIONAL grid
(`n_out`). Rows: `k_mmvq_batched` (**5.9188 ms** for 198 tokens = **0.0299 ms/token**, ONE dispatch),
`k_mmvq_pertoken` (**0.0408 ms** per token, 198 dispatches — the form the "41,580 dispatches" figure counted),
and `k_mmvq_gy8_spurious` (**0.2006 ms = 4.9x**). The last row is the point: the shader reads no
`gl_WorkGroupID.y`, so a y-grid multiplies **workgroups**, never guarded-and-empty ones — there is no `gy` here
to cap, which is why the empty-launch lever does not transfer.

**`native_grouped_hoist`** — the grouped launcher's FOUR stages at the engine's shape (30 groups = 3 tokens ×
top-10, n_embd 2560, n_ff 1280, the arena's 8 windows), in the shipped order against the hoisted order:
`grp_call_current` **4.1465 ms/call** (8 × (gu + swiglu + q8_1 + down), 32 dispatches) against `grp_call_hoist`
**4.0780 ms/call** (8 × gu + swiglu + q8_1 + 8 × down, 18 dispatches) — and the two stages on their own
(`grp_swiglu1` 0.0205 ms, `grp_q8_1` 0.0216 ms). The windows exist only for the WEIGHT READ; the SwiGLU and the
q8_1 quantise do not read weights, so 7 of each were byte-identical recomputes. The delta (0.0685 ms over 14
removed dispatches) is the port's own recorded-batch marginal, **~4.9 µs/dispatch**.

**`fused_gr_mix_pass`** — `fused_gr_mix` at N=2560 LR=320 with `hc` varied on the SAME shader: **hc=4 0.0683 ms**
(the priced row), hc=2 0.0455, hc=1 0.0338. Each of the four `wg_sum` reduction trees is ~**11.5 µs (17%)**, so
~46 µs of the 68.3 µs is barrier reduction over a 5-MAC-per-thread body. The lever that would remove one changes
the summation tree (the last bits, and the ids the engine pins), and a subgroup reduction is banned by the gate
census — so the kernel is priced a NO, not optimised.

## Evidence the harness measures something real

1. **Cross-ICD (the same binary, the same kernel, different device).**  `run_bench.sh` runs every ICD, and
   the ordering is physical on both boxes — discrete GPU fastest, CPU slowest — with ratios far outside run
   noise.  On `the build box`: `iq2s_mmvq` (n_out=2048) Arc 0.0464 vs llvmpipe 6.2754 = **135×**; `iq_dequant`
   IQ2_S 0.0158 vs 0.5946 = **38×**; `gdn_l2_norm` 0.0198 vs 0.0762 = **12.9×**.  On `the Xeon box`:
   `iq2s_mmvq` XTX 0.0198 vs llvmpipe 23.78 = **1201×** vs K620 = **35×**; `gdn_step` XTX 0.1050 vs llvmpipe
   0.9662 = **9.2×**.  A harness that could not resolve a difference would not produce this ordering on two
   independent machines.
2. **Same kernel, 4× the work.**  `iq2s_mmvq` n_out=512→2048 (4× the MACs) and `iq_dequant` IQ2_S
   n_sb=256→1024 (4× the outputs) scale ≈ 4× where the sizes are work-bound: XTX `iq2s` **1.29×** (both
   sizes near the ~15 µs wall-clock floor), llvmpipe `iq2s` **3.60×** and `iq_dequant` **3.37×**, K620
   `iq2s` **3.57×**, Ryzen iGPU `iq2s` **3.90×** (**4× work in 3.9× time** — the cleanest single result).
   The size-scaling proof is therefore device-dependent *by design*: it is clean exactly where a dispatch is
   longer than the timer's floor, and that is itself the documented limit of a fence-clock timer.
3. **What the harness could NOT be made to show, stated rather than hidden.**  On the fastest GPUs the
   4×-work arm is **`~1×`** for `iq_dequant` (Arc 0.0145→0.0158, XTX 0.0155→0.0162) because both sizes sit
   below the ~5–15 µs fence-clock floor; the harness reports the floor, not the kernel.  This is why the
   cross-ICD arm (1), not the sizing arm (2), is the primary distinguishability evidence.

## Findings the harness produced on its first real run

* **The one-block sampler is unusable at the real vocabulary** (above): 202 ms/token on the 7900 XTX.
* **The Ryzen iGPU (RADV) hard-recovered** on the first version of the sampler row: a *batch of 8* live
  full-vocabulary sampler dispatches in one command buffer tripped RADV's "hard recovery" (context lost).
  The harness now both runs the sampler last and records **one dispatch per batch** for it, and it completed
  on every ICD — so this was a launch-shape hazard, now documented and contained, not a kernel defect.
* **A device-layer robustness gap, hit when the harness allocates many descriptor sets:** on the box's
  RADV / **Mesa 26.0.8** an exhausted descriptor pool returns **`VK_ERROR_FRAGMENTED_POOL`**, and
  `Ctx::set_alloc` only listed `OUT_OF_POOL_MEMORY` (what the build box's Mesa 25.2.8 returns), so the grow-on-demand
  path never fired and the XTX arm aborted at the first pool exhaustion.  Fixed in
  `harness/vk_compute.cpp` (both codes now grow the pool).  The numeric gate never fills a pool, so this
  changes no gate verdict — it makes the header's "no fixed ceiling" promise true on a second Mesa version.

## THE GRID-WIDTH CURVE (`grid_curve`) — the per-workgroup cost as a function of the GRID's extent (added 2026-10-07)

The two trees' MEANS agree (this port 1,105.6 workgroups per decode dispatch against upstream's 234.5, 4.71x,
beside 66.8 µs per dispatch against 14.5, 4.61x) but their TOTALS do not, so a strictly linear "~60 ns per
workgroup" model cannot fit both and the cost was suspected to be SUPER-LINEAR in workgroups per dispatch.
`grid_curve` measures the second derivative that suspicion assumes.

ONE kernel (`scale`), ONE device-local buffer sized for the widest point (256 MiB), ONE pipeline, ONE
descriptor set — the ONLY thing that moves between points is the grid width, at the ENGINE'S BATCH
(`kLiveBatchMax` = 128 dispatches per replay). Two sweeps on that one buffer, because "per-workgroup cost" has
two readings that price different things:

* **`work`** — `n = W*256`, so every workgroup does real work (a read, a multiply, a write per lane);
* **`pad`** — `n = 256`, so workgroup 0 works and W−1 workgroups run their lane guard and exit (the EMPTY
  launch, which is what the "0.102 ms fixed + ~2.8 ns per workgroup" fit describes).

Widths: **1, 64, 256, 1,024, 4,096, 12,288, 65,536, 262,144**. Each point prints a `ROW` and a `GRIDCURVE`
line carrying µs/dispatch and **ns per workgroup**.

**Measured on the Arc Pro B70 (reps 9, warmups 3), `bench/build/vk_bench --only grid_curve`:** the `pad` sweep
is **LINEAR over the whole range with a FALLING marginal** — least squares over W ≥ 1,024 gives
**µs/dispatch = 3.625 + 0.0007155·W** with a maximum residual of **0.094 µs** at W = 1 and **< 0.013 µs**
above W = 256 — so ns/workgroup falls monotonically from 3,719.9 to **0.729**, and there is no rising marginal
anywhere. The `work` sweep's one super-linear segment (W 12,288 → 65,536 is 5.33x width for 13.69x time) is
where the per-dispatch working set crosses this card's L2 (25.2 → 134.2 MB); above it the same 4x width costs
3.99x time again. **The grid width is not the decode lever** — see `NEXT.md`, "TARGET 2 CLOSED WITH THE
OPPOSITE SIGN". `--only grid_curve` bounds the run to this arm; the default sweep runs the whole file.

## The link-cost arms: `membw_pattern` and `membw_onchip`

Two arms added by the link-cost batch to price what a decode LINK spends outside its kernel.  Both live in
`bench/shaders/*.comp` (compiled into `bench/build/spv/` by `run_bench.sh`, NOT by `run_gate.sh`, so the gate's
shader census never sees them - `bw_atomic` carries an atomic by design and would fail that census).

`--only membw_pattern` runs the SAME byte volume through three store patterns and prints one `ROW` per pattern at
three sizes plus an `XPAIR membw` line:

* `bw_stream`  - contiguous store, `out[i]      = f(in[i])`;
* `bw_scatter` - the SAME bytes, scattered store, `out[perm[i]] = f(in[i])` (`perm = i*2654435761 mod N`, a
  bijection mod the power-of-two N);
* `bw_atomic`  - N atomic read-modify-writes into a 1024-bucket array (the top-k prime suspect's pattern).

`--only membw_onchip` prices the ON-CHIP alternative: a two-dispatch chain whose intermediate goes to GLOBAL
memory (`time_two`), against ONE dispatch that keeps the identical intermediate in SHARED memory after a single
`barrier()`, with a stream-only row as the floor.  The `XPAIR onchip` line prints `chain/fused` and
`fused - stream` (the intra-workgroup barrier the fusion adds).

Measured on the Arc Pro B70 (reps 9, warmups 3, n=3 interleaved): scatter/stream = 1.1x at 256 KiB, ~2.3x at
4 MiB, ~1.8x at 16 MiB; the atomic arm is ~4.2x the byte-matched stream; the on-chip fusion is **1.72x on a
16 MiB intermediate** with the shared staging costing **+0.6 us** per dispatch.  See
`/home/user/strata-linkcost-findings.md` for the batch report.
