# REPORT-port-df2-suffix — Strata #9326 (a)+(b): the suffix DFlash2 copy-ahead skip and the dynamic 131K draft-vocab band, on the Qwen4 DFlash2 port

Ken, unattended run. Plan `PLAN-port-df2-suffix.md` on base `saguaro/q1-port-df2-qwen4` (tip `f4bca04c9a`,
the DFlash2 port whose review passed), branch `saguaro/q1-port-df2-suffix`. DONE: both FITQ-independent
commits of Strata PR #9326 — `7afbfa4` (the lossless suffix copy-ahead DFlash2 skip) and `2824b77` (the
dynamic restricted Qwen4 vocab band with its mid-vocab fallback) — ported onto engines/qfn's DFlash2 path,
behind one switch, `SAGUARO_DF2_FASTDRAFT` (default OFF), with the two new pure-CPU unit tests registered.
Compile- and CPU-checked on this host (no GPU here, no ROCm, no nvcc / hipcc); every card run is the
manager's (§7). The greedy tokens are the verify window's by construction (both mechanisms change only
which tokens are *drafted*); the on-card greedy-identity bar is §7.4. Nothing outside the worktree was read,
listed or written.

## 0. Source, license, base

- **The port's source**: Strata PR #9326 (`perf(spec,dflash2,fitq): lossless suffix DFlash2 skip, dynamic
  131K vocab band, and FITQ MoE verify/overlap speedups`, radbrad86, OPEN, base `main`). Its five commits
  stack on the FITQ engine (#9311); the plan and the survey (`REPORT-up-strata-1211.md` §2 #5 / §3 batch 1)
  name the two FITQ-independent ones as the carry-outs: **`7afbfa4c920d`** (suffix skip: the copy-ahead gate
  helpers + `decide_deferred_suffix_window` + the two loops' defer/resolve wiring + `suffix_draft_test`) and
  **`2824b77e83b7`** (vocab band: `dflash2_vocab_band.hpp` + `df2_topk_band` + the band head path in
  `dflash2.cpp` + `dflash2_vocab_band_test`). Their numbers (RTX 3090, Qwen4-35B-A3B, single-user spec):
  **+11.7% spec decode (551.5 → 616.0 tok/s), -21.2% DFlash2 drafting overhead, ~-47% draft LM-head traffic,
  100% bit-exact greedy** — to re-measure on our cards, not inherit (§7.5).
- **How the diffs were read**: the Strata commits are not in this repo's object store (checked: `git
  cat-file` misses) and the repo has no Strata remote, so the plan's "fetch #9326 from the Strata upstream
  remote" had no remote to fetch from. The house way for a public PR's diff (the precedent
  `REVIEW-RESULT-port-strata-mixed-pack-t4` M1, the survey and the #8605 review) is a disclosed read-only
  `gh` query: `gh pr view 9326 -R Niko1221/Strata` (the commit list + messages — the plan and the survey's
  §3 batch 1 name the two FITQ-independent commits of the five) and `gh api
  repos/Niko1221/Strata/commits/<sha>` with the diff accept header
  (the two commit diffs, under `scratch/port-df2-suffix/`), plus `engine/include/strata/spec/window_rule.hpp`
  at `7afbfa4` (the copy-ahead helpers the commit adds, and the `skip_draft_for_lookup` / shadow machinery
  they build on — this tree has no `window_rule.hpp`). Network reads of the public repo only; no path
  outside the worktree.
- **The base report**: `REPORT-up-strata-1211.md` recovered from this repo's git history at `fb4fd6c113`
  into the gitignored `scratch/` (the plan's "copy the report into your worktree first, do not commit it";
  the originals live outside the worktree and were not read). Its §2 #5 and §3 batch 1 are the plan's input;
  §0.3 #2 names 9326 as the DFlash2 ecosystem's acceleration package. The base port's own report
  (`REPORT-port-df2-qwen4.md`, tracked) §7 deferred 9326 as "CHECK + follow-up" — this run is that
  follow-up, and its §5's check methodology (the sanctioned no-toolkit gates) is this run's (§5).
- **License**: Strata is MIT and `NOTICE.md`'s tree-wide Strata credit covers the ported code (the plan's
  "NOTICE credit (MIT)"); the new `NOTICE.md` entry names the two commits and the files. The copy-ahead
  gate's and the band's *algorithms* are, per the upstream commits, adapted from **GPTware TensorFold
  (Copyright 2026 GPTware / TensorFold contributors, Apache License 2.0)** — the same credit the upstream
  files carry, kept in the ported files' headers and named in the new NOTICE entry. Nothing unlicensed.
- **The Qwen4 vocabulary the band keys on is this tree's**: `geometry.hpp:28` (`n_vocab = 248320`) and
  `compiled_geo.hpp:42` (`kVocab = 248320`) — the band's constants (prefix 131072, tail start 248044, 276
  special tail tokens) apply as written; Flash-Next's vocabulary is not 248320, so the band is inactive
  there by construction.

## 1. What changed

**The port (both mechanisms, one switch).** With `SAGUARO_DF2_FASTDRAFT=1` and the Qwen4 DFlash2 drafter
running (`SAGUARO_DF2_QWEN4=1`, `--draft dflash2`):

1. **(a) The copy-ahead skip** (`7afbfa4`): a round whose suffix match already reaches the gate (8 tokens —
   the upstream build default, `kSuffixCopyGate`) skips the DFlash2 neural drafter's forward pass. The
   round's draft is deferred (`df2_deferred` + the deferred rows/position/anchor); the round's start
   resolves it through the pure `decide_deferred_suffix_window`: the policy's own lookup width is honored
   when it chose a lookup window, otherwise the copied continuation takes the window directly (up to the
   DFlash2 cap, without letting DraftPolicy veto the saved pass), and the deferred rows reach the drafter's
   KV ring through the existing `context()` call — the ring holds only committed rows, so a skip leaves a
   gap the next `context()`/`draft()` fills, contiguously. When the resolution takes no copy (possible only
   when `SAGUARO_BURST_EDIT`'s re-lock changes the proposal between the skip check and the resolution), the
   draft is made then, from the same taps — the skip undone. Greedy runs only: a sampled run is never
   skipped (upstream's `gated_proposal` guard is this tree's `sp.greedy || temperature <= 0` check).
2. **(b) The dynamic vocab band** (`2824b77`): with no static draft-vocabulary file and Qwen4's 248,320-row
   head, the draft head scores `[0, 131072)` plus the 276-token special tail `[248044, 248320)` — about
   47% less head traffic a round, no vocab file, no extra head VRAM (the two slices score into the existing
   logits buffer; `df2_topk_band` reads them as one compact band and emits true token ids). A per-stream
   mid-vocab fallback: an anchor token in the unscored middle band bumps the counter (+2, cap 8), clean
   rounds decay it by one, and while it is up the round scores the full head. The band's and the
   full-vocabulary rounds capture into separate graph tables (`exec_` / `exec_full_`), so neither mode ever
   recaptures a graph it may still launch. One log line at bind says the band is on.

**Exactness.** With the switch off (the default) nothing changes: the band is never built, the skip never
fires, and every round runs the full-head neural drafter exactly as before (the band's kernels are additive;
the graphs hold the same kernels as today, in `exec_full_`). With it on, both mechanisms are draft-side
only — the target's verify window decides every committed token — so the greedy output must equal the
switch-off arm's token for token (upstream measured 100% bit-exact greedy; §7.4 is the on-card check of
that). A sampled run's windows differ under the band (distributionally exact, trajectory not) — upstream
ships it unguarded; the skip is greedy-only here.

## 2. Commits (named-path, one per part, no attribution lines)

| commit | part |
| --- | --- |
| `62650fca04` | (b): the vocab band — `dflash2_vocab_band.hpp` (new), `df2_topk_band` (`dflash2.cu` + `kernels/dflash2.hpp`), the band path in `core/dflash2.hpp/.cpp` (members, `record_block`/`capture`/`prepare`/`draft`, `reset`, the destructor's new table) |
| `def41de1e4` | (a): the copy-ahead skip — `suffix_copy.hpp` (new), `generate.cpp`'s solo loop (the skip in `draft_next`, the resolution at the round's window choice) |
| `9d483dca45` | the two pure-CPU unit tests (`src/spec/suffix_copy_test.cpp`, `tests/core/dflash2_vocab_band_test.cpp`) + their CMake registration |
| `07c0ce6d73` | the switch classified (`test_repeatable_switches.py` NEUTRAL, `test_settings_doc.py` ENGINE_CHECKED) + the docs (`docs/SETTINGS.md` row, `CHANGELOG.md` line, `NOTICE.md` credit) |

The PLAN stays uncommitted (the plan's rule; the shared exclude names it). This REPORT is committed per the
run brief (which overrides the plan's "not committed unless the supervisor asks"); it is force-added past
the shared `info/exclude` that names `REPORT-port-df2-suffix.md` (line 1101, confirmed via
`git check-ignore -v`), the house way.

## 3. Files (the diff over the base: 15 files, +777 / -15)

- `engines/qfn/include/strata/spec/dflash2_vocab_band.hpp` (+159, new) — the pure band: the geometry
  (`Df2VocabBand`: prefix / tail / the index mapping / the parse's gates), the fallback state machine
  (`Df2MidVocabState`: `observe_token`, `observe_span`, `use_full_vocab`, `reset`). No device types, no
  environment read (the engine's one switch is read in `dflash2.cpp` and the default band built from
  `from_env_str(..., nullptr)`).
- `engines/qfn/include/strata/spec/suffix_copy.hpp` (+61, new) — the pure copy-ahead gate:
  `skip_draft_for_copy_ahead`, `decide_deferred_suffix_window`, `SuffixCopyDecision`,
  `df2_fastdraft_from_str`, `kSuffixCopyGate = 8`.
- `engines/qfn/src/kernels/cuda/dflash2.cu` (+66) — `topk_part_band_kernel` (the split-band top-16 partial
  reduction, in this tree's non-PDL topk form) + `df2_topk_band` (the merge runs with no `idx_map`: the
  partial kernel writes true token ids).
- `engines/qfn/include/strata/kernels/dflash2.hpp` (+5) — the `df2_topk_band` declaration.
- `engines/qfn/include/strata/core/dflash2.hpp` (+11/-3) — the band's include, `record_block`/`capture`'s
  `full_vocab` parameter, the `exec_full_` / `head_row_bytes_` / `vocab_band_` / `midvocab_` members,
  `reset()`'s counter clear.
- `engines/qfn/src/core/dflash2.cpp` (+79/-9) — `bind_raw`'s band construction (the head's row stride via
  `native_mmvq_weight_bytes`, guarded: a head type the band cannot stride keeps the full head), `bind`'s
  band log line, `record_block`'s two-slice head + band top-16, `capture`'s two graph tables, `prepare`'s
  band-first capture, `draft()`'s anchor observe + graph pick, the destructor's new table.
- `engines/qfn/src/program/generate.cpp` (+59) — the include, the solo loop's deferred-state declarations,
  the skip in `draft_next`'s DFlash2 branch, the resolution at the round's window choice (both under
  `SAGUARO_HAVE_DFLASH2`).
- `engines/qfn/src/spec/suffix_copy_test.cpp` (+193, new) — the copy-ahead unit test.
- `engines/qfn/tests/core/dflash2_vocab_band_test.cpp` (+135, new) — the band unit test.
- `engines/qfn/CMakeLists.txt` (+10) — both tests registered in the header-only no-GPU test blocks.
- `tools/test_repeatable_switches.py` (+1), `tools/test_settings_doc.py` (+1) — the switch classified.
- `docs/SETTINGS.md` (+1), `CHANGELOG.md` (+1), `NOTICE.md` (+10) — the row, the line, the credit.

`serve/qfn_engine.py` untouched (the generated-file rule is not engaged — the new switch is a C++ `getenv`
read, not a Python switch). The DFlash2 benches / parity tools' call sites are unchanged (the band's
additions are new declarations; `df2_topk`'s signature is untouched).

## 4. The switch and its default (the plan's rule: one SAGUARO_* key, documented)

| switch | what it selects | default | why |
| --- | --- | --- | --- |
| `SAGUARO_DF2_FASTDRAFT` | both mechanisms: the copy-ahead skip (greedy runs only) + the dynamic vocab band (Qwen4's 248,320-row head, no static vocab file) | **off** (`=1` on) | a new opt-in speculative acceleration → default OFF until the manager card A/B (the house rule `SAGUARO_DF2_QWEN4` and the batch-slot reclaim carry); the plan asks for one key to switch the port off, and the manager's A/B is one on/off arm pair |

The parse is the house idiom the other `SAGUARO_DF2_*` switches read with (`e[0] == '1'`). Upstream ships
(a) default ON (`STRATA_SUFFIX_DRAFT`) and (b) default ON for Qwen4 (`STRATA_DF2_VOCAB`, numeric); this
tree's one key replaces both envs (the gate is the build default's 8, the prefix the band's 131072 — §6).
Both new reads are C++ `getenv` reads and are NEUTRAL in `test_repeatable_switches.py` (they change which
tokens are DRAFTED; the verify window decides every emitted token — the same classification
`SAGUARO_DF2_QWEN4` and `SAGUARO_BURST_EDIT` carry), and `SAGUARO_DF2_FASTDRAFT` is on
`test_settings_doc.py`'s ENGINE_CHECKED list beside its `docs/SETTINGS.md` row.

## 5. Tests run, and their results (CPU only; no GPU binary is run)

This host has g++ 14.2 but no nvcc, no hipcc, no ROCm, so there is no real CUDA / HIP device compile here;
the tree's sanctioned no-toolkit gates are the source scans (the base port's §5 methodology), and the host
code is syntax-checked over the tree's own Metal-stub host shim (`engines/qfn/metal/include/metal_compat`).

- **`tools/test_repeatable_switches.py`** → **5/5 OK** (the new switch classified NEUTRAL; no list stale).
- **`tools/test_settings_doc.py`** → **5/5 OK** (the ENGINE_CHECKED name has its SETTINGS.md row).
- **`tools/check_pre75.py`** → **rc 0**, 184 CUDA sources: the new band kernel's intrinsics sit where the
  existing topk kernels' do (the scan accepts them; a real sm_61 build needs CUDA 12.x — the manager's).
- **`tools/check_hip_compat.py`** → **rc 0**: every CUDA name the HIP build compiles has a mapping, no
  inline PTX, no void* arithmetic. (The tool prints its pre-existing `SyntaxWarning`; the exit code is 0.)
- **`tools/check_non_linux.py`** → **rc 0**, 30 of 31 sources (the one skip is the pre-existing
  `core/mtp.cpp`, needing a llama.cpp checkout this host has not — the base port's same result).
- **Host syntax** (`g++ -std=c++20 -O0 -fsyntax-only` over the Metal-stub shim): `core/dflash2.cpp`
  (`-DSAGUARO_HAVE_DFLASH2=1`) **rc 0**; `generate.cpp` with and without `-DSAGUARO_HAVE_DFLASH2=1`
  **rc 0** (the no-DFLASH2 arm proves the Metal/SYCL shape keeps compiling — the new code is all inside
  the guard); `dflash2_parity.cpp`, `dflash2_small_bench.cpp`, `dflash2_gemm_bench.cpp` **rc 0** (the
  unchanged call sites still compile against the changed header).
- **The new headers are HIP-shape-agnostic**: `dflash2_vocab_band.hpp`, `suffix_copy.hpp` and
  `kernels/dflash2.hpp` each pass `g++ -fsyntax-only -D__HIPCC__` with no CUDA include path (**rc 0** ×3)
  — the base port's gate for its pure headers.
- **The two new unit tests build, and are registered**: direct `g++ -std=c++20 -Wall -Wextra -Werror`
  **rc 0** both; through the repo's CMake in a NEW directory (`scratch/port-df2-suffix/build-cmake`, a
  fresh no-GPU-backend configure `-DSAGUARO_BUILD_TESTS=ON`, rc 0): `--target suffix_copy_test
  dflash2_vocab_band_test` **rc 0**, and `ctest -N` lists both (`Test #40 suffix_copy_test`,
  `Test #104 dflash2_vocab_band_test`, 110 tests). **They were not run**: this run's rule names the two
  `tools/` test modules only ("run ONLY the test modules the plan names"), and the plan's off-card check
  list does not name them — their first run is the manager's or a follow-up's (§7.2). Every
  `SuffixDrafter` expectation in the ported test was checked by hand against this tree's implementation
  before the port (§6.9).
- **No GPU runs** (no CUDA/HIP test binaries, no engine, no `nvidia-smi` — there is no GPU and no ROCm /
  nvcc / hipcc on this host). The real CUDA (T4 sm_75, P40 sm_61 on CUDA 12.x) and HIP (gfx1201 via
  `tools/qfn/build_hip.sh`) builds, and `tools/hip_syntax_check.py` (needs a ROCm install), are the
  manager's (§7.1).

## 6. What differs from the source (the disclosed adaptations)

1. **One key, not three envs.** The plan: "switch off with one SAGUARO_* key". Upstream reads
   `STRATA_SUFFIX_DRAFT` (default ON), `STRATA_SUFFIX_GATE` (default 8, legacy `STRATA_DF2_LOOKUP_SKIP`
   fallback) and `STRATA_DF2_VOCAB` (numeric prefix, default 131072 on Qwen4). This tree's
   `SAGUARO_DF2_FASTDRAFT` (default OFF, `=1`) gates both mechanisms: the gate is the build default's 8
   (`kSuffixCopyGate`), the band's prefix the default's 131072 (`from_env_str(..., nullptr)`). The default
   OFF is the house rule for a new opt-in path (the base port's `SAGUARO_DF2_QWEN4`, the batch-slot
   reclaim) — upstream's default-ON is the manager's call after the A/B (§8.3).
2. **No shadow-skip / match-source machinery.** Upstream's `skip_draft_for_shadow_lookup` branches on the
   SuffixDrafter's `last_source()` (ShadowSam json/diff sources ≥ 3); this tree's SuffixDrafter has no
   sources (the C1 consensus/numeric port is on another branch, not this base). `skip_draft_for_copy_ahead`
   is upstream's `skip_draft_for_lookup` without the shadow branch, and `decide_deferred_suffix_window`
   takes no `source` / `shadow_min_match` parameters.
3. **`suffix_copy_ahead_from_str` / `suffix_copy_gate_from_str` / `Df2VocabBand::from_env` are not
   ported as env readers** — the engine reads the one master key (in `dflash2.cpp`'s `bind_raw` and
   `generate.cpp`'s loop setup) and calls the pure pieces; the from_str functions with no engine role were
   dropped rather than carried dead. `df2_fastdraft_from_str` (the master parse, the house idiom) replaces
   `suffix_copy_ahead_from_str` (upstream's defaults ON; ours OFF).
4. **`df2_logits_tail_sink_band` is NOT ported** — it serves the drafter's tree mode (`tree_verify_kernels.cu`),
   which this tree's `Dflash2Drafter` does not have (no `exec_tree_`, no `set_tree_mode`, no
   `tree_verify_kernels.cu`; the base port recorded the same structural fact from the #8319 side). The
   band's top-16 path (`df2_topk_band`) is complete without it.
5. **`observe_span` is kept** (pure, unit-tested) although the solo loop observes one anchor per round
   (`draft()`'s `observe_token`, as upstream's `draft_launch` does); a span is the serve-side phase's shape.
6. **Two loops collapse to one.** Upstream's (a) wires Strata's serve loop and CLI loop; this tree's
   DFlash2 is the solo CLI path only (`use_df2` exists in the solo loop; `--batch` / serve / a layer split
   refuse DFlash2 — the base port's §7 9276 finding). The skip and the resolution are wired in the solo
   loop; the serve-side wiring is the follow-up DFlash2 reaches serve (§8.5).
7. **The ring-coherence mechanism differs.** Strata's drafter carries `defer_rows` / `catch_up` for the
   skipped rows; this tree's ring holds only committed rows, so the deferred rows are absorbed by the
   existing `context()` call at the resolution (take_copy) or by the `draft()` that undoes the skip
   (!take_copy) — the same contiguity the upstream test's simulated ring pins (`suffix_copy_test`'s
   interleaved-round case).
8. **The greedy guard.** Upstream's `gated_proposal` (per-round stochastic flag) is this tree's
   `df2_greedy_run = sp.greedy || sp.temperature <= 0.0f` (the run's sampling state; the solo spec loop
   samples via `ver.set_sampling(sp)`): a sampled run is never skipped. The band is not run-type-guarded
   (upstream ships it so; a sampled run's band arm is distributionally exact, trajectory-different — §1).
9. **The ported tests' expectations were hand-checked against this tree's SuffixDrafter** (it is not
   byte-identical to Strata's: trigram index, WAYS=4, most-recent-first candidates, strict `>` ties, the
   burst re-lock): every case in upstream's `suffix_draft_test` (the gate threshold at 7 vs 8, the exact
   continuation, the duplicate-key 9-token tie winning the newer occurrence, the zero-match fallback, the
   near-end and tight max_k bounds, `propose_after` leaving the history untouched, the two consecutive
   copy-ahead rounds' 14-row contiguous ring, the diverged round's zero match, the policy's wider window
   honored to `cap_lookup`) traces to the same result on this implementation. The test's `decide` / `skip`
   calls take this tree's signatures (no source / shadow).
10. **The skip round does not run the PLE read-ahead** (the skip returns before `draft_next`'s prefetch
    block): a copy window's PLE rows are not prefetched. Upstream has no counterpart (their loop differs);
    if the A/B shows the copy windows' gather stall, prefetching `sbuf`'s rows is the follow-up (§8.4).
11. **The band's head gemm is two plain `native_mmvq` calls** (prefix + tail slices into one logits
    buffer); upstream's interleaved variant (`STRATA_DF2_HEAD_IL`) has no counterpart here (its base
    predates it — the base port's `record_block` calls `native_mmvq` directly). `head_row_bytes_` is
    computed under a `try/catch` (upstream unguarded): a head type the band cannot stride keeps the full
    head rather than throwing at bind.
12. **The `!take_copy` branch is effectively unreachable** under the single-key design (the skip fires only
    when the gate passes; the resolution re-checks the same gate on the same proposal → take_copy), kept
    for structural fidelity and for the one live case: `SAGUARO_BURST_EDIT`'s re-lock can flip
    `policy.burst_active()` between the skip check and the resolution (the policy's `observe` runs in
    between), changing the proposal so the gate fails — then the draft is made at the window's start, from
    the same taps, exactly as upstream's shadow-skip-off path does.

## 7. The manager's card batch (the exact tests — nothing here was run; the cards serve other work)

On the mortar (RX 9070 XT, gfx1201, HIP) and the mangonel (CUDA), inside this worktree, with the RadixArk
pack at `/opt/llm/models/Qwen4-35B-A3B-UD-Q4_K_XL/DFlash2` (the base port's §8 setup):

1. **build** — the full engine builds: CUDA T4 (sm_75) and P40 (sm_61, on CUDA 12.x), and the HIP gfx1201
   build via `tools/qfn/build_hip.sh` (the first real compile of `topk_part_band_kernel` / `df2_topk_band`
   and the changed `dflash2.cpp` / `generate.cpp`; §5's scans prove the names map, not that the build is
   green). `tools/hip_syntax_check.py --rocm ...` where a ROCm install exists.
2. **the two new unit tests' first run** — `ctest -R 'suffix_copy_test|dflash2_vocab_band_test'` (CPU
   only; built and registered here, not run per this run's rule): 1/1 each expected.
3. **the Qwen4 DFlash2 run** — `SAGUARO_DF2_QWEN4=1 SAGUARO_DF2_FASTDRAFT=1`, `--mtp` + `--draft dflash2
   --draft-model <pack>` + `--spec 6 --draft-cap 6`; the bind log's band line appears (131,348 of 248,320
   rows scored).
4. **greedy-output identity — the plan's bar** — solo: the switch-ON arm's greedy output must equal the
   switch-OFF arm's (and the `--draft`-off / MTP-only arm's) token for token. Any difference is a defect,
   not a tuning question. (Upstream: 512/512 bit-exact on their box.)
5. **the speed A/B (the plan's "solo + 2 chats, switch on/off, greedy compare")** — solo: switch on vs
   off, tok/s + the drafting-overhead line (`dflash2 ms/round` in the run's stats) + acceptance. Strata's
   figures to re-measure, not inherit: +11.7% spec decode, -21.2% drafting overhead, ~-47% head traffic.
   The **2-chat arm**: serve/batch with `SAGUARO_DF2_FASTDRAFT=1` set — DFlash2 is refused there, so the
   arm is the inertness regression (the output identical to the unset arm, no DFlash2 line, no new log).
6. **the copy-ahead skip's home workload** — an edit/JSON/refactor prompt (the repeated-structure text the
   gate fires on): the skip's +3-10% (upstream) and parity on novel prose; the run's `suffix drafts` line
   and the `dflash2` round count show the skipped rounds.
7. **the band's fallback** — a non-Latin / rare-token stretch: the mid-vocab rounds score the full head
   (the counter's +2/decay visible in acceptance holding), and the greedy identity still holds.
8. **the Flash-Next regression** — a Flash-Next DFlash2 card with the switch ON: the band is inactive
   (no band line; its vocabulary is not 248,320), the skip applies (it is pack-generic), and the OFF arm's
   bit-identity stands (the base port's §8.8, beside the new switch).
9. **VRAM** — the band adds no head copy (it scores slices of the resident head): the drafter's load-line
   MiB unchanged vs the switch off; upstream's -217 MiB was their static-vocab-file alternative, not a
   figure to expect here.

## 8. Open questions (for the manager / later phases)

1. **The gate of 8**: upstream's build default; whether our cards want a different copy-ahead threshold
   (a tunable `SAGUARO_DF2_*` gate env is the follow-up if the A/B says so).
2. **The band's coverage on our pack**: the 131,072 prefix + the 276-token tail `[248044, 248320)` are
   upstream's Qwen4-35B-A3B constants; this tree's Qwen4-35B-A3B is the same model family (vocab 248,320
   confirmed), but the fallback's fire rate on our prompts is the card measurement (§7.7).
3. **The default after grading**: if the A/B is bit-exact and faster on every class, should
   `SAGUARO_DF2_FASTDRAFT` default ON (upstream ships both mechanisms ON)? The house rule keeps it OFF
   until then.
4. **The skip's PLE prefetch gap** (§6.10): prefetching the copy window's rows is the micro-follow-up if
   the gather shows a stall.
5. **The serve-side phase**: when DFlash2 reaches `--batch` / serve (Strata's ring-log / deferred-context /
   batch-slot machinery, the base port's §9.6), the skip must be wired there too (upstream's second loop),
   and the band's `observe_span` becomes live.
6. **The two unit tests' first run** (§7.2) and the real-toolkit builds (§7.1) — this host has no nvcc /
   hipcc / ROCm.
7. **The `!take_copy` branch under `SAGUARO_BURST_EDIT`** (§6.12): an A/B with the burst switch on would
   exercise the undo path on a card; it is source-checked and unit-shaped but never run here.

## 9. Run-rule compliance

No GPU runs (no CUDA/HIP test binaries, no engine, no `nvidia-smi` load — there is no GPU and no ROCm /
nvcc / hipcc on this host). Nothing outside the worktree read, listed or written (relative paths only;
the `REPORT-up-strata-1211.md` was recovered from this repo's git history at `fb4fd6c113` into the
gitignored `scratch/`; the PR's diffs and the base `window_rule.hpp` were read with disclosed read-only
`gh` queries of the public repo — the house way, §0; the RadixArk pack under `/opt/llm/...` was not
opened). Temp files, the recovered report, the diffs and the host-syntax / CMake objects are under
`scratch/` (gitignored). Named-path commits (never `-A`), one per part, no Co-Authored-By / Claude-Session /
Assisted-by lines. The PLAN left uncommitted (the shared exclude names it); this REPORT force-added past
the shared `info/exclude` that names it (line 1101, the house way) per the run brief. `serve/qfn_engine.py`
untouched. No `cd` / `git stash` / `pkill -f` / `pgrep -f`; no sub-agents; one request at a time. Exactness
stated (§1, §4): with the switch OFF no output bit changes (the band is never built, the skip never fires,
the kernels are today's); with it ON both mechanisms are draft-side only and the verify window decides the
committed tokens — the on-card greedy-identity bar is §7.4.