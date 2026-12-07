# REVIEW-RESULT-pascal-ple - the issue #4 PLE lead branch (acec96dbe + e480cf833) against PLAN/REPORT-pascal-ple

**Verdict: MERGE-WITH-NITS.** The code change is a 27-line, stderr-only startup warning; I found no correctness
bug, no behaviour change on any existing path, and every load-bearing claim in the report checks out against the
tree and the git history - the root cause, the citations, the arithmetic, the compile, and the card script's
config-copy logic all re-verified independently. The nits are a report-citation conflation (N1) and two
card-script observations that do not bite the intended config (N2, N3). No GPU was run by me; the manager's
card tests are listed at the end.

## Scope

`git diff ec20e9978..HEAD` = two commits: `acec96dbe` (`engines/qfn/src/program/generate.cpp`, +27) and
`e480cf833` (`REPORT-pascal-ple.md`, +191). Nothing else; `serve/qfn_engine.py` untouched, so no
generated-file/regeneration question arises. `PLAN-pascal-ple.md` uncommitted as the plan requires;
`scratch/pascal-ple/` (run.sh + the q36 references) untracked under the gitignored `scratch/`
(`.gitignore:22`), as the plan's scratch rule and the report's §8 state. `git diff --check` clean.

## What the change does (verified)

`engines/qfn/src/program/generate.cpp:4962-4988`: after the slow-probe branch, when the direct-read probe is
healthy (`rps >= kSlowRowsPerS`, 4968) and the configured chunk still exposes >= 50 ms of gather
(`cref * PLE_N_HEADS / rps * 1e3`, 4969-4972), print one stderr line naming the first chunk's SSD gather wait
with the table's GiB (`ple_table.rows() * row_bytes()`, 4973), the available RAM (`mem_sample`, 4974-4976) and
the two ways out. Recommend, never force; no numerics, no mode chosen.

## Findings - none blocking

### N1 (report prose): the KQ-types citation in §6 conflates two lists

REPORT §6 item 1 says "KQ types `q4_k;q5_k;q5_1;q6_k;q8_0` (CMakeLists.txt:120)". The engines/qfn default cache
value is `q4_k;q5_k;q5_1;q6_k` (`engines/qfn/CMakeLists.txt:119`) - no `q8_0`; `q8_0` appears only in the :120
docstring and in the top-level build's override (`CMakeLists.txt:2617`, `-DSAGUARO_MMQ_TAB_KQ_TYPES=q4_k;q5_k;
q5_1;q6_k;q8_0` via `$<SEMICOLON>`). The report's own next sentence ("the top-level saguaro-qfn build already
passes both", verified at `CMakeLists.txt:2616-2617`) is correct, and the substantive point - Qwen4's q4_k is
covered - stands. Citation conflation only.

### N2 (script): `ARM=direct` leaves a config-named `--ple-io` alone

`scratch/pascal-ple/run.sh:87-91` replaces/appends `--ple-io ram` only for the ram arm; the direct arm leaves
args untouched (documented at run.sh:14-15: "the engine default is direct"). If the card config already names
`--ple-io mmap|ram`, the "direct" arm would not be direct and the A/B would mislead. The summary's
`--ple-io` grep (run.sh:183) would show it, and the Qwen4 setup does not write `--ple-io` into configs, but the
manager should confirm the tester's config names no `--ple-io` before trusting the direct arm.

### N3 (script): the env `*_SLOT_DIR` redirect only fires without `--session-dir` in args

run.sh:78-86: when args carry `--session-dir`, the config's `*_SLOT_DIR` env entries are left pointing at their
live folders; a config carrying both would write session data outside the out folder. QFN/Qwen4 configs use
`--session-dir` (saguaro.py:10619), so this does not bite the intended card - noted for completeness.

### Observations (no action required)

- **O1:** the warning has no dedicated opt-out; the only escape, `SAGUARO_PLE_PROBE` (4930), also disables the
  probe itself. Consistent with the house default-on startup-warning style (the slow-probe warning at 4955, the
  rotational-disk warning at 4996), so not a finding - but a future log-spam complaint would have no knob.
- **O2:** no CPU test exercises the warning (it lives in `main()`, a stderr block with no seam). The report is
  transparent about this and defers the fire-path check to the manager's card run (REPORT §5 item 2). The plan
  names no test module ("CPU-side tests where possible"), so nothing was runnable here; my independent checks
  below stand in for it.
- **O3:** `scratch/pascal-ple/syntax.log` is 0 bytes - it records the compile's silence, not the command. I
  reproduced the compile myself (below), so the claim is verified regardless.

## Verified independently (CPU-only; no GPU, no engine)

- **Compile:** `g++ -std=c++20 -fsyntax-only -Wall -Wextra -DSTRATA_VERSION='"1.3.5"' -Iengines/qfn/include
  -I/usr/local/cuda/include engines/qfn/src/program/generate.cpp` -> exit 0; warnings only at 17562 and 10975
  (both pre-existing, both outside 4962-4988); the third of the report's three (`gguf_split.hpp:41`,
  `scratch/pascal-ple/warn.log`) is include-side. Matches the report's §4 claim.
- **Guards and arithmetic (generate.cpp:4968-4988):** the `rps >= kSlowRowsPerS` gate excludes probe failure
  (`ple_direct_rows_per_s` returns <= 0, 2860/2871/2876 - no division by zero) and the slow/auto-mmap branch
  (4935-4961, mutually exclusive ranges); `SAGUARO_PLE_PROBE` skips the whole block (4930). `cref` falls back
  to 2048 exactly as the existing convention does (3886); `o.prefill_chunk` is `int64_t` (782) and final by
  4968 (all later-reading assignments - 3332/3618/3654/3967 - precede it). `crows = cref * PLE_N_HEADS` cannot
  overflow (`int64_t` x 16; `PLE_N_HEADS = 16`, `strata/kernels/ngram.hpp:37`, included at generate.cpp:83).
  Format specifiers 7/7 with correct types: `%.0f`/double, `%lld`/`(long long)` x2, `%.0f`/double,
  `%.1f`/double, `%s`/`ram.c_str()`, `%s`/ternary const char*. `rows()`/`row_bytes()` are `uint64_t`/`uint32_t`
  (ngram.hpp:209/219), product cast to `uint64_t` (4973). `MemSample::avail_mib` is `unsigned long long` with a
  Windows branch (1843-1857); `std::to_string` overload exists. All new variables are block-local `const`; no
  control flow, no locks, no threads; one `fprintf(stderr)` on the main thread at startup, before any gather
  thread exists - no interleaving question. Feature-OFF paths unchanged: the block only adds a line under
  (healthy probe) AND (>= 50 ms exposure); every other branch's output is byte-identical to before.
- **Arithmetic:** 2048 x 16 = 32768 rows; at ~200k rows/s that is ~164 ms - the tester's 159 ms (REPORT §2);
  the 50 ms bar fires for any chunk >= ~1K tokens on such a drive. The 50 ms bar itself is a judgement call,
  stated in the comment (4962-4967).
- **Root-cause narrative (REPORT §1-2):** the first chunk's rows are read beside layer 0 -
  `engines/qfn/src/prefill/prefill.cpp:3772-3776` says exactly that; `kPfPle` marks at 4144/4152/4190; the host
  timing line ends "PLE %.0f ms" (`stats_.ms_ple`, prefill.cpp:6494-6496); the read-gap summary prints
  "gather (thread) mean/p90" and "ple@L1 mean/p90" (`strata/prefill/read_gap.hpp:151-162`); the q36 driver was
  removed in 1.3.0 (`d9fb15b53`, verified) and its `load_ple` took the table via `gm.shard(s).tensor_data(*t)`
  (`scratch/pascal-ple/q36_engine.cu:1344` fn, `:1387` assignment) with timings "PLE gather (host, GPU idle)" /
  "PLE apply" (`q36_engine.cu:2648`); Pascal bf16 GEMMs widen to fp32 because cuBLAS BF16 is NOT_SUPPORTED on
  sm_61 (#395, `src/prefill/gemm.cu:979-981`); the `SAGUARO_DENSE_F32` note at `gemm.cu:1086-1089`; the
  sm_75 table carries `SAGUARO_MMQ_DIRECT=1` bitwise (`src/core/nv_defaults.cpp:52-56`) and the sm_61 table
  carries only `SAGUARO_PATTN_SM60=1` with the p40_sweep join rule (nv_defaults.cpp:67-82) - REPORT §6's
  conditional answer matches the code. Defaults `ple_io = "direct"` / `ple_inflight = 256` at
  generate.cpp:641/644, help text at 1050-1053, `PleIoOptions::lock` at ngram.hpp:158-161, `--ple-io` help's
  ram description - all as cited.
- **Card script:** `bash -n scratch/pascal-ple/run.sh` clean; I re-ran the config-copy step against a fake
  config in `scratch/pascal-ple/review/`: `--session-dir` redirected, an existing `--ple-io mmap` value replaced
  (ram arm) / left (direct arm) without duplication, `api_key` dropped, `log` redirected - matching REPORT §4.
  `serve.server` honours `--config`/`--port` (`serve/server.py:11820/11831`) and the config's `log`/`api_key`
  (`serve/server.py:11400/3983`); `health_status` exists (`tools/card_tests/health.sh:21`); the summary greps
  match the real format strings (prefill.cpp:6491-6496, read_gap.hpp:151-162). The script writes only under its
  out folder and reads the live config only.
- **Hygiene:** each commit touches only its named path; no attribution lines in either message (grepped);
  `REPORT-pascal-ple.md` is named by the shared `info/exclude` (line 699) and was committed past it - the house
  way, as §8 states (I confirmed the rule names it with `git check-ignore --no-index`). No paths outside the
  repo in the code change; no secrets anywhere (the script drops `api_key` from its test copy).

## Plan compliance

- Plan asked: root cause from the code + git history (REPORT §1-2 - delivered, verified above); fix exactly,
  behind a switch only if numerics change (the fix is the existing `--ple-io ram`, identical bytes/results, no
  numerics - so no switch needed; the added warning is diagnostics, not a fix, and changes no numerics);
  CPU-side tests where possible (the plan names no test module - I ran none; my compile + dry runs above are
  the CPU-side verification); the card script `scratch/pascal-ple/run.sh` timing 2K/8K with
  `SAGUARO_PREFILL_TIMING=1` before/after (delivered, reviewed); the `SAGUARO_MMQ_DIRECT`-on-sm_61 note
  (REPORT §6 - delivered, matches nv_defaults.cpp/CMakeLists.txt). No GPU runs by the coder or by me.

## GPU / card tests for the manager (none run here)

1. **The A/B:** `CFG=<qwen4 2xP40 config> ARM=both scratch/pascal-ple/run.sh` on a P40 - direct arm's per-chunk
   `ple` vs the ram arm's, plus the read-gap `gather (thread)` and `ple@L1` columns (REPORT §5 item 1).
   Before trusting the direct arm, confirm the config names no `--ple-io` (N2).
2. **The warning fires:** on this branch's build the direct arm's engine log carries "PLE direct reads are
   healthy (... about N ms ...)"; the ram arm carries "PLE table ... locked in RAM (--ple-io ram)" (REPORT §5
   item 2). This is also the only test of the new code path (O2).
3. **Identity of results:** the two arms' `resp_2k.json` / `resp_8k.json` (temperature 0) byte-identical
   (REPORT §5 item 3).
4. **Parity tests** (the PLE ones that exist; the plan names none): `ple_parity` (needs
   `bench/micro/ple_in.bin` / `ple_out.bin` - not in the tree, the CMake cache doc at
   `engines/qfn/CMakeLists.txt:1515-1516` calls them required), `verify_batch_parity`
   (`CMakeLists.txt:1551`), `ple_reader_test` (needs a readable table file), `gemm_f32_parity` only if a
   `SAGUARO_DENSE_F32` experiment is run (REPORT §5 item 4).
5. **Watchdog sanity:** the ram arm must not trip the stall watchdog; the slow-drive warning path is unchanged
   code (REPORT §5 item 5).