# REPORT-pascal-ple - the 2 x P40 PLE regression (issue #4 lead): root cause, fix, card script

Branch `saguaro/q1-pascal-ple`, base `saguaro/dev` (`ec20e9978`). Code commit: `acec96dbe`
(`engines/qfn/src/program/generate.cpp`, +27 lines). No GPU runs were made (the plan's rule); the card
measurements below are for the manager on Paul's P40.

## The lead

On 2 x P40 (sm_61), Qwen4, the tester's `SAGUARO_PREFILL_TIMING=1` numbers: the `ple` phase
(PLE apply + the n-gram table gather) costs **159 ms per 2K prompt chunk in 1.3.1 vs 26 ms in 1.2.15**.
The plan also asks about the ~150 ms per-chunk expert gather and whether `SAGUARO_MMQ_DIRECT` applies
(§6), and wants a card script timing a 2K/8K read before/after the fix (§4.3).

## 1. What the `ple` phase is

`kPfPle` in `engines/qfn/src/prefill/prefill.cpp` spans two things, marked around layer 1:

- the wait for the chunk's PLE rows (`ple_land`, prefill.cpp:3794ff, marked at 4144): the n-gram rows
  (16 per token, `PLE_N_HEADS`, ngram.hpp:37) gathered from the table file - an SSD read per missed row
  in the default mode - then landed on the device;
- the PLE block itself (prefill.cpp:4152ff): key/value projections as GEMMs plus the conv/gate postops,
  batched over the chunk (`ple_batch`, prefill.cpp:3437) or per token.

The printed line is `saguaro prefill timing: N tokens, GPU timeline X ms, ... ple M (P%)` plus the host
line ending `PLE D ms` (`stats_.ms_ple`, prefill.cpp:6481-6496). So 159 ms = gather wait + apply.

## 2. Root cause: the table's residency changed with the runtime, not with a kernel

**1.2.15 (q36, 26 ms).** The q36 runtime held the n-gram table in host RAM: `load_ple` took
`P.table = gm.shard(s).tensor_data(*t)` (the GGUF shard's tensor, in memory; the driver is in this
worktree's `scratch/pascal-ple/q36_engine.cu:1344ff`), and its gather was a memcpy out of that table -
its own timing names say so: `"PLE gather (host, GPU idle)"`, `"PLE apply"`
(`q36_engine.cu:2648`). The q36 driver was removed in 1.3.0 (`d9fb15b53`): Qwen4 runs only on the
compiled engine from there on.

**1.3.1 (compiled engine, 159 ms).** The compiled engine reads the table from the model file through
`PleReader` (`engines/qfn/src/ngram/ple_reader.cpp`), and the default `--ple-io` is `direct`
(generate.cpp:641: `std::string ple_io = "direct"`; help text at 1050: "direct (default): unbuffered
SSD" random reads). The rows of a chunk are gathered on a thread; **the first chunk's rows are read
beside layer 0** (prefill.cpp:3772-3776: "a later chunk's were read ahead during the previous chunk;
the first chunk's are read beside layer 0 ... gathering them here first left the GPU idle for the whole
read"), so for a single-chunk prompt the whole gather wait lands on `ple`.

The arithmetic matches the tester's number exactly: a 2K-token chunk gathers 2048 x 16 = **32768 random
rows**; at the ~200k random 4 KiB reads/s a good NVMe does with direct's 256-deep queue
(`--ple-inflight` default 256, generate.cpp:644), that is **~160 ms** - the 159 ms. The 26 ms baseline
had no SSD read in it at all.

**Why the engine said nothing.** The startup probe (`ple_direct_rows_per_s`, generate.cpp:2858) measures
the drive and warns only below 15000 rows/s (#1425 #1549 #1629: drives that run at 34 MB/s). A healthy
NVMe passes the bar in silence - while still exposing ~160 ms per 2K chunk. The auto-switch to `mmap`
is deliberately never made on its own (#1984 #1971 #2040: Windows page-fault stalls, a SATA SSD where
mapped reads were 7x slower), so nothing else fires either. The cost was real, known-shape, and
invisible.

**Ruled out (code-level).** The PLE kernels did not regress: `ple.cu`, `native_ple_postops.cu`,
`ple.hpp`, `kernels/ngram.cpp` and `ngram/ple_reader.cpp` changed only cosmetically between v1.2.15 and
v1.3.1 (geometry generalization; `PleWeights::value_native_data`). The batched apply path is sound on
sm_61: its GEMMs go through `Gemm::bf16`, which on Pascal widens both operands to fp32 by an exact
shift and runs `cublasSgemm` (BF16 cuBLAS is NOT_SUPPORTED on sm_61, measured on a P40, #395 -
gemm.cu:979-981); `native_ple_postops_batch` is elementwise/reduction and `verify_batch_parity` proves
it bitwise against the per-token kernels. The gather code itself has no bug: it is I/O-bound by design
in `direct` mode. (One config-dependent caveat, §7 open question 1: the batched path needs
`ple_native_postops_enabled()` and a BF16 or native key - prefill.cpp:3437-3440 - which the tester's
config decides; the card script separates gather from apply either way.)

## 3. The fix

### 3.1 For the tester's box: `--ple-io ram` (existing, identical results)

The engine already has the mode that reproduces 1.2.15's shape: `--ple-io ram` maps the table and locks
it in RAM at open (`PleIoOptions::lock`, ngram.hpp:158-160; generate.cpp:4908), so no SSD read ever
sits on the prompt path - exactly what q36 did implicitly. The bytes are the same, the gathered rows are
the same, the apply consumes the same rows: **identical results, no numerics change**. It needs RAM for
the table (the engine prints the table's GiB and the available RAM - §3.2); if the lock fails the engine
says `loaded (not locked)` and the pages stay pre-touched in the OS cache. In a config file's `"args"`
it is two entries: `"--ple-io", "ram"`. `--ple-io mmap` (OS cache holds the pages) is the middle arm -
with the #2040 SATA caveat the slow-probe warning already states.

### 3.2 Code change (commit `acec96dbe`): the probe now names the exposure

`engines/qfn/src/program/generate.cpp`, after the slow-probe branch: when the probe is healthy and the
configured chunk (`o.prefill_chunk`, else the 2048 reference) still exposes >= 50 ms of gather
(chunk x `PLE_N_HEADS` rows / rows-per-s), the engine prints the wait with the table's GiB, the
available RAM (`mem_sample`) and the two ways out, and points at `SAGUARO_READ_GAP_LOG=1`. Host-side
stderr only - no mode is chosen on the user's behalf (#1984 #1971 #2040 respected), no numerics touched,
and `SAGUARO_PLE_PROBE` set still skips the whole block. On the tester's drive (~200k rows/s) the line
reads "about 160 ms of it waits on the SSD" for a 2K chunk - the 159 ms, explained at startup instead of
found in a timing line after the fact.

### 3.3 Card script: `scratch/pascal-ple/run.sh` (in the worktree, gitignored)

    CFG=/path/to/qwen4-2xp40.json ARM=both ./scratch/pascal-ple/run.sh

Per arm it makes a test copy of the card config in its own out folder (own session dir, own engine log,
api_key dropped - the live config is only read; `ARM=ram` appends/replaces `--ple-io ram`), starts the
server with `SAGUARO_PREFILL_TIMING=1` and `SAGUARO_READ_GAP_LOG=1`, sends fresh ~2048- and ~8192-token
prompts (same seed per size across arms, so both arms gather the same rows), and collects into
`summary.txt`: every `saguaro prefill timing` line (the `ple N (P%)` figures and the host `PLE N ms`),
the read-gap split (`gather (thread)` mean/p90 - the SSD read's own wall - and `ple@L1` - layer 1's
wait), and the engine's PLE probe/mode lines (the new exposure warning on the direct arm; `locked in
RAM` on the ram arm). `ARM=direct|ram|both`; `PORT` (default 8093) and `OUT` overridable; the script is
engine-build agnostic - run it on the 1.3.1 build for the true "before" and on this branch's build for
the warning line. Expected shape: direct arm's first-chunk `ple` near 159 ms with the gather wall behind
it; ram arm's `ple` down to the PLE block's own cost (the q36 shape, ~26 ms) and the gather column ~0.
Later chunks' gather hides behind the previous chunk's GPU work when that work outlasts the read - every
timing line is printed, so the per-chunk shape is visible.

## 4. What was verified here (CPU-only, per the plan's rule)

- `engines/qfn/src/program/generate.cpp` compiled clean: `g++ -std=c++20 -c -Wall -Wextra` with the CUDA
  13.1 includes and `STRATA_VERSION` defined as the build does - exit 0; the file's three pre-existing
  warnings (10975, 17562, `gguf_split.hpp:41`) unchanged, **none in the edited region** (4962-4989).
  The new block's format specifiers were checked against its arguments (7/7).
- `run.sh`: `bash -n` clean; the config-copy step dry-run against a fake config for all three cases
  (`--ple-io ram` appended; an existing `--ple-io mmap` value replaced, not duplicated; `--session-dir`
  redirected, `api_key` dropped, engine log redirected); the summary grep patterns verified against
  synthetic log lines in the real formats (taken from the source format strings: prefill.cpp:6491-6496,
  read_gap.hpp:152-160, the probe/warning lines).
- No GPU run, no engine build beyond the one translation unit, nothing outside the worktree written
  (one stray `/tmp` test file from an earlier attempt could not be removed - the rule blocks it; it is
  inert).

## 5. Card / GPU tests for the manager (Paul's P40)

1. **The A/B, the lead's answer:** `CFG=<qwen4 2xP40 config> ARM=both scratch/pascal-ple/run.sh` -
   the direct arm's `ple` per chunk vs the ram arm's, plus the gather wall and `ple@L1` columns.
2. **The warning fires:** on this branch's build, the direct arm's engine log carries
   `PLE direct reads are healthy (... about N ms ...)`, and the ram arm's carries
   `PLE table ... locked in RAM (--ple-io ram)`. (On a 1.3.1 build the warning is absent by design.)
3. **Identity of results:** the two arms' `resp_2k.json` / `resp_8k.json` texts (temperature 0) must be
   identical - same bytes, same rows, same apply.
4. **Parity tests** (the plan names no test modules; these are the PLE ones that exist):
   `ple_parity` (engines/qfn/CMakeLists.txt:1511, needs `bench/micro/ple_in.bin` / `ple_out.bin`),
   `verify_batch_parity` (CMakeLists.txt:1551, the batched postops vs the per-token kernels),
   the `PleReader` direct-mode tests (`ple_reader_test`, needs a readable table file), and
   `gemm_f32_parity` only if a `SAGUARO_DENSE_F32` experiment is run (§7 open question 3).
5. **Watchdog sanity:** the ram arm must not trip the stall watchdog (#1425 #1629); the direct arm on a
   slow drive must still warn as before (unchanged code path).

## 6. `SAGUARO_MMQ_DIRECT` on Qwen4 / sm_61 (the plan's second question)

**Applies - conditionally.** The sm_75 (T4) default table has carried `SAGUARO_MMQ_DIRECT=1` since K1
with the note "bitwise; ... Qwen4's K-quant types all in strata_kq_tab; a build without SAGUARO_MMQ_TAB
ignores it" (`engines/qfn/src/core/nv_defaults.cpp:52`). What it would take on the P40 box:

1. **Build with the pointer table:** `-DSAGUARO_MMQ_TAB=ON` (CMake option, OFF by default,
   engines/qfn/CMakeLists.txt:112; ~37 MiB VRAM per GPU - fine on a 24 GB P40), KQ types
   `q4_k;q5_k;q5_1;q6_k;q8_0` (CMakeLists.txt:120) - Qwen4's experts are q4_k, covered. Note the
   top-level `saguaro-qfn` build already passes both (CMakeLists.txt:2616-2617); a hand-made
   engines/qfn build with default options does not.
2. **The library next to the engine:** `strata_kq_tab` is opened from the engine's own folder
   (`src/prefill/mmq_kq_loader.cpp`); missing / version-mismatched / not-startable, and the K-quants
   keep the FP16 prompt path with a one-line notice.
3. **The switch itself:** `SAGUARO_MMQ_DIRECT=1` is **not** in the sm_61 default table (only
   `SAGUARO_PATTN_SM60=1`, nv_defaults.cpp:67-80). The sm_61 table's own rule: a switch joins only when
   `tools/card_tests/p40_sweep.sh` measures it faster on a P40 **and** its greedy tokens equal the
   default's bitwise. MMQ_DIRECT is documented bitwise, so if the sweep measures the gain it is a
   candidate to join the sm_61 table - that measurement is card work, not this branch's to make.

What it buys: "prompt MMQ reads resident experts in place ... no per-chunk gather"
(prefill.cpp:1466, 5644) - it removes the **expert** gather (~150 ms/chunk per the plan), a different
phase from the PLE gather this report fixes. The two are complementary: `--ple-io ram` for the PLE
table, MMQ_DIRECT for the experts.

## 7. Open questions

1. **The tester's 1.3.1 config:** was `--native` passed (the batched PLE path needs
   `ple_native_postops_enabled()` plus a BF16 or native key, prefill.cpp:3437-3440; without them the
   per-token `ple_block` runs for every token)? The card script's host `PLE N ms` and the read-gap
   columns separate apply from gather, so the run answers this without asking.
2. **RAM on the P40 box:** `--ple-io ram` needs the table's size in RAM (the warning prints GiB and
   available MiB; ngram.hpp:159 quotes 28.8 GB IQ4_NL / 51.2 GB FP8 for the full table - trust the
   warning's runtime figure). If it does not fit, `--ple-io mmap` is the fallback, with the #2040 SATA
   caveat; a row-cache bump would not help a single-chunk prompt (every row misses).
3. **Whether any of this needs `SAGUARO_DENSE_F32`:** no - the batched path's GEMMs already run on
   Pascal via the bf16->fp32 widening route (gemm.cu:979-981). `SAGUARO_DENSE_F32` is a separate,
   opt-in dense-projection experiment "measured on IQ3_S only" (gemm.cu:1086-1089 says run
   `gemm_f32_parity` first); it is not part of this fix and was not touched.
4. **The sm_61 table:** whether `SAGUARO_MMQ_DIRECT` (and the p40_sweep's other candidates) join the
   sm_61 default table - the sweep's measurement decides (§6).

## 8. Files

- `engines/qfn/src/program/generate.cpp` - the exposure warning, commit `acec96dbe` (named-path add).
- `scratch/pascal-ple/run.sh` - the card script (§3.3); `scratch/` is gitignored, so it stays in the
  worktree untracked, as the plan's scratch rule implies. The q36 reference extracted earlier
  (`scratch/pascal-ple/q36_engine.cu`, `q36_kernels.cuh`, `q4_kernels.cuh`) stays beside it.
- This report is force-added past the shared `info/exclude` (which names it) per the task's instruction
  to commit it - the house way (cf. `217dc3ae4`); `PLAN-pascal-ple.md` stays uncommitted, as the plan
  itself requires.