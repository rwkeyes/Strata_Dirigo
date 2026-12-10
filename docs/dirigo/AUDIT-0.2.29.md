# Audit — 0.2.29 (against the standing code guideline)

Scope: **the code this fork adds**, not upstream's 1,770-file delta. That is the SK3 LUT, the
`/dev/kfd` device read and its tests, and `tools/dirigo/`. Upstream's files are reviewed only where the
carry touches them.

Guideline axes applied: correctness, completeness, security, dead code, hardcoded values, DRY, YAGNI,
bloat, and "before deleting anything, be sure it is not needed".

## Findings — two real defects, both fixed

| # | defect | axis | proof |
| --- | --- | --- | --- |
| 1 | `tools/dirigo/dirigo-build.sh` checked the target list with `cmake --build --target help` **before** configure had run, so `build.ninja` did not exist. The check always failed and the script silently fell back to `strata` on any tree — building the wrong target on a tree that had the one asked for | correctness | split into `configure()` / `build()` (one shared path still), configure first; verified the HIP rebuild reproduces the identical sha256 `beda74d2…`, and the check matches `strata` on a real SYCL tree while not matching a nonexistent `strata-inkling` |
| 2 | the `/dev/kfd` path judged a card with a plain string compare, so a manifest arch carrying a target suffix (`gfx1100:sramecc+`) marked a **runnable** card `cannot_run` — and `pick_hip_devices` then refuses to start the server | correctness | compare the base arch name; test `test_direct_kfd_read_tolerates_a_suffixed_engine_arch` pins it; `test_server` 462 tests OK |

## Checked and clean

- **Dead code / unused imports** — AST pass over `dirigo-verify.py`: every module-level name is
  referenced, no unused stdlib import. In the LUT, `decode_sk_8_unscaled_f16` is still called from the
  other S3_K sites, so the new helper did not orphan it (guideline: "be sure it is not needed").
- **Hardcoded values** — no absolute paths in `tools/dirigo/*` (everything is `$HOME`/env/argument).
- **DRY** — one `configure`/`build` pair serves all three backends instead of three copies.
- **YAGNI / bloat** — the tools are ~150 lines each and do one job; the LUT patch is 38 lines.
- **Mock data** — the test fixtures (`DEVICES_MINI_PC`, the suffixed-arch table) are constructed in
  the tests and live nowhere else, which is what the guideline asks for test data.
- **LUT reviewed line by line**: the `uint16` read at `payload + (j0 >> 2)` is 2-byte aligned because
  `j0` is a multiple of 8; bits 16–31 of the widened load are masked off by the 0xF mask; threads above
  index 64 return from the builder but all threads still reach the following `__syncthreads()`. Output is
  byte-identical, which was the gate before it was installed.

## Secret scan (this repo is public)

Two structurally different checks, plus controls to prove they can find things:

| check | result |
| --- | --- |
| key-shaped strings in the working tree (`hf_`, `ghp_`, `sk-`, `AKIA`, `BEGIN … PRIVATE KEY`) | **0** |
| the same over **all history** (`git log --all -p`) | **0** |
| credential-shaped assignments (`PASSWORD=`, `SECRET=`, `API_KEY=` …) | 4 hits, all read and cleared: a benchmark fixture (`"fixture-secret-do-not-record"`), a tokenizer token (`<\|unused_200054\|>`), a test API key (`"a-long-enough-key-123456"`), and `SECRET = 'SAPPHIRE'` in a cache soak test — a **recall marker** the prompt asks the model to remember, not a credential |
| files ever added matching `.env`/`.netrc`/`id_rsa`/`*.pem`/`*.key` | `docker/compose/.env.example` and `tools/docker/compose/.env.example` — both templates, all-comment, no values |
| control 1: a string known to be in history | 6 matches (the scan works) |
| control 2: commit headers | 10,604 (the scan is reading history, not an empty set) |
| private-key blocks added in history | 0 |

## Verification run for this audit

- HIP rebuild after the build-script fix: rc=0, 28,024,648 B, sha256 `beda74d2…` (unchanged).
- `serve.test_server`: **462 tests OK** on the branch and on the deployed tree.
- Full `terminal/serve` discovery: 2,810 tests, 27 skipped, 1 failure — upstream's
  `test_telemetry_adl.test_reader_choice`, reproduced identically on the pristine v0.2.29 tag.
