# Fork vs upstream v0.2.29 — features and speed

Fork = `port/0.2.29` (upstream v0.2.29 + the Dirigo carry + the SK3 LUT + C15). Everything below was
measured or grepped on this LAN, not read from release notes.

## Features the fork adds

Every marker is **absent** in a stock v0.2.29 tree and present in the fork (checked by grep on both
trees, not by memory).

| feature | where | live on our inkling model? |
|---|---|---|
| `/v1/tuning` + in-place retune | `serve/` (3 files) | endpoint answers, but reports `strata: {}` — inkling2 has no TUNE channel |
| `--thinking-policy` + prompt classifier (`prompt_kind.py`) | `serve/` | **yes** — server-side prompt rendering; the thinking level applies |
| `--conv-route` + router (`conv_router.py`), `--conversation-cache-*` | `serve/` | no effect on the engine (needs TUNE) |
| `--spec-window` / `--spec-window-needle-min` | `serve/` + engine | no effect on inkling (needs per-request `spec=`, which `strata-inkling` does not implement) |
| `--auto-tune` shadow tuner (`autotune.py`) | `serve/` | observes only, proposes nothing applied |
| **SK3 expert-GEMV LUT** | `engine/.../ink_hip_codecs.hip.h` | **yes** — HIP, bit-identical, the speed win below |
| direct `/dev/kfd` card read (C15) | `serve/server.py` | **yes** — the component ships no `strata-device`, so upstream's path answered nothing |
| dev tools: `verify_shapes.py`, `calibrate.py` + 6 `scripts/` | tree | n/a (tooling) |
| serve tests | 238 modules vs 231 | — |

So on *our* model the fork's functional additions are the thinking policy, C15's device choice, and
the LUT. The TUNE-dependent levers are genuinely there for the engines they were written for, but
they are inert on inkling2 — worth knowing before anyone credits them with a number.

## Speed

### Engine bench (`--bench`, no speculation, synthetic prompt)

Same model, same flags, two interleaved passes each:

| lane | stock | fork | delta |
|---|---|---|---|
| prefill 512 | 2103.6 tok/s | 2102.1 | −0.1 % |
| decode 512 | 80.0 tok/s | 79.5 | −0.7 % |
| prefill 10,240 | 1905.2 tok/s | 1899.6 | −0.3 % |
| decode 10,240 | 68.9 tok/s | 68.5 | −0.5 % |

Parity, at or inside the run-to-run spread.

### Production lane (server.py, `--draft auto`, real prompts, 257 tokens generated)

Each engine served by the same `server.py` on a scratch port, one at a time, production stopped:

| engine | rep 1 | rep 2 |
|---|---|---|
| stock v0.2.29 | 108.7 tok/s | 105.4 |
| **fork** | **119.4 tok/s** | **116.1** |

**+10 % decode**, and the two ranges do not overlap (105.4–108.7 vs 116.1–119.4).

### Why the two lanes disagree

They are not the same workload. `--bench` generates from a synthetic prompt with no draft model, so
its per-step cost is dominated by kernel paths the LUT does not touch. The server lane runs
`--draft auto` against real prompts, and every decode step goes through `k_moe_direct_w13_situ` /
`k_moe_direct_w2_par` — exactly the pair the LUT rewrote (per-weight bit-twiddle + convert replaced by
one shared-memory lookup per weight pair). Removing the decode ALU is worth ~10 % there and ~0 in
the lane that does not exercise it.

This also explains the earlier, smaller number: the deployed 0.2.25 build measured +3.2 % over its
own pre-LUT build on a 400-token probe. Same effect, different prompt mix and base.

## Summary

- **Speed:** parity on an engine micro-benchmark, **+10 % decode in the real serving lane**, bit-identical output.
- **Features:** a real set of serve levers, of which only the thinking policy, C15 and the LUT do
  anything on inkling2. The rest are live for the engines they were written for.
- **Cost of the fork:** one extra file to keep in sync (`ink_hip_codecs.hip.h`), two small serve
  changes, and the test modules that cover them.
