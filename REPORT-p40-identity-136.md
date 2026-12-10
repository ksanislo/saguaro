# REPORT-p40-identity-136

The plan's work is done: a no-GPU, source-only analysis of why 1.3.6-rc1 (`0f8aac4cf1`) Qwen4 greedy
output on the Tesla P40 (sm_61, CUDA 12.0, UD-Q4_K_XL, `drv_qfn_p40 ab`, 3 fixed greedy prompts)
differs from 1.3.5 on prompts g2 and g3 (g1 matches), while this morning's `07edddee24` +
`SAGUARO_SM61_Q8IL=0` build MATCHED 1.3.5. No code, no engine, no build, no GPU of any kind; this
report is the only artifact. Headline finding: **no code change in the v1.3.5..rc1 range can change
the P40's default-path tokens** - rc1 with Q8IL off is code-identical to `07edddee24` with Q8IL off,
which matched 1.3.5 this morning - so today's mismatch must come from the run state that differed
between the two days (free RAM 24.7 -> 19.8 GiB; PLE row cache 10.73 GiB ram-mode -> 0.07 GiB
`--ple-io direct`; decode 67 -> 63 tok/s). Exactly two state-dependent output paths exist, one of
which (`SAGUARO_ROUTE_TAIL_SKIP`) changes answers by design and is present in BOTH versions; the
only in-range code on a per-token path that is mode-dependent is the PLE reader's direct-I/O path,
ported in `e1fbec2133` and NOT card-validated by this morning's (RAM-mode) match. §5 gives the
manager a decisive run order; §0-§4 are the evidence.

## 0. Scope and method

Per `PLAN-p40-identity-136.md`: read-only source analysis, no GPU commands, no engine runs, stay in
the worktree. Range established with git:

- v1.3.5 = tag `4e48ba2871`, a direct ancestor of rc1 `0f8aac4cf1` (`0f8aac4cf1c892425579543f98853ef3756d2d33`).
- `v1.3.5..0f8aac4cf1` = **729 commits, 406 files, 99 files under `engines/qfn`**.
- `07edddee24..0f8aac4cf1` under `engines/qfn` touches exactly **3 files**: `kernels/cuda/native_mmvq.cu`,
  `include/strata/kernels/native_mmvq.hpp`, `tests/mmvq_il_parity.cpp` - the `SAGUARO_SM61_Q8IL`
  default ON->OFF flip (`1204c62d5f`) plus comments (`485fc8be10`). rc1's CHANGELOG confirms: "It ships
  off on sm_61 for 1.3.6 (the p40-nonfinite-136 blocker)".

Method: `git diff`/`git log`/`git grep` per area the plan names (native_mmvq/Q8IL, dp4a/MMQ,
nv_defaults sm_61 table, attention/QSA, PLE reader + forward path, sampling, MTP verify, expert
cache/RAM tier, gemm/autotune, conversation cache, serve side), ancestry checks for every commit
named in the plan's facts, and file:line reads at `0f8aac4cf1` and `v1.3.5` to confirm what each
version actually executes. No tests were run (the plan names none; source analysis only).

## 1. The structural finding, and what it implies

Three verified facts frame everything:

1. **rc1 (Q8IL off) is code-identical to `07edddee24` (Q8IL off).** The only `engines/qfn` files
   changed between them are the Q8IL default flip and its comments. With `SAGUARO_SM61_Q8IL=0` the IL
   Q8_0 kernel is never launched, so the two builds compute the same thing.
2. **`07edddee24` + `SAGUARO_SM61_Q8IL=0` MATCHED 1.3.5 this morning** (Paul's fact).
3. **The runs happened in different RAM states**: this morning 24.7 GiB free, PLE row cache
   10.73 GiB (the locked table itself = ram mode); today 19.8 GiB free, PLE row cache 0.07 GiB,
   `--ple-io direct`, decode 63 vs 67 tok/s.

Consequence: for today's g2/g3 mismatch to be a CODE difference, the guilty code would have to be
(a) in the range, (b) behave differently under today's run state than under this morning's. The
enumeration below shows every in-range change is default-neutral on the P40; the only code that can
behave differently under a different state is the PLE reader's **direct-mode** path (mode selected by
free RAM / the `--ple-io` flag), and the only state-dependent answer-changing path that exists in
BOTH versions is `SAGUARO_ROUTE_TAIL_SKIP` gated on expert residency (§4).

Ancestry (all `git merge-base --is-ancestor` verified): `e3c77549ae` (Q8IL add), `24a0fb457c`
(int-136 base merge), `e1fbec2133` (PLE reader port), `4657095438` (ple-locked-double-count) are all
ancestors of `07edddee24` - i.e. **all of them were already present in the build that MATCHED 1.3.5
this morning** (in RAM mode). Whatever they do, they did it this morning too.

## 2. Enumeration: every in-range change that could alter sm_61 numerics

Area by area, per the plan's list. "Verdict" = can it explain Paul's g2/g3 diff on a default P40 run?

### 2.1 native_mmvq / Q8IL (`e3c77549ae`, `9ba927231c`, `1204c62d5f`, `485fc8be10`, `44ea0246d6`)

- What: batched int8 multi-row (IL) Q8_0 mat-vec for cc 6.1 (`IlQ8_0`, `__dp4a` against interleaved
  columns, 2..8 rows). Added default-ON in-range; flipped default-OFF in `1204c62d5f` because on by
  default it made the P40's logits **non-finite at every position** (p40-nonfinite-136 blocker); the
  manager's own bisect: `SAGUARO_SM61_Q8IL=0` -> bitwise 1.3.5.
- Could it change sm_61 numerics? **Yes - it did, when ON.** rc1 ships it OFF; Paul's `=0` run never
  launches the kernel.
- Switch: `SAGUARO_SM61_Q8IL` (rc1 default: off on sm_61).
- Verdict: **excluded** - by Paul's own `=0` fact and the default-off ship. Do not re-enable on the
  P40 until p40-nonfinite-136 is resolved.

### 2.2 dp4a / MMQ prefill (`9944a8562c` + fixes, `127bba4a36`, `68454b245a`)

- What: S4 dp4a MMQ prefill path (`kernels/cuda/dp4a_mmq.cu/.hpp`, `prefill/moe_mmq.cu` wiring) and
  the prefill FP16-route MMQ skip line in `prefill/prefill.cpp` + `prefill/gemm.cu`
  (`gemm_hgemm_sm60_all_devices()`).
- Could it change numerics? **Yes - "changes greedy tokens" (KL-bounded, not bitwise)** - but only
  with `SAGUARO_MMQ_DP4A=1` AND every CUDA card cc 6.x. The FP16-route skip line is gated on
  cc 6.0 exactly; the P40 is cc 6.1 and never fires it.
- Switch: `SAGUARO_MMQ_DP4A` (default off).
- Verdict: **excluded** unless the manager set it (open question Q6).

### 2.3 nv_defaults sm_61 table

- **Zero diff in range** (`nv_defaults.cpp`/`.hpp` untouched; `git diff --stat` empty). The sm_61
  (mj==6, mn==1) table at `0f8aac4cf1` holds exactly one entry, `SAGUARO_PATTN_SM60=1`, documented
  "bit for bit the decode path's ... so the tokens are the same". Same table, same apply logic, both
  versions.
- Verdict: **excluded**.

### 2.4 Attention / QSA (`qsa_select.cu`, `qsa.cu`, `native_qsa_indexer.cu`, `rope.cu`, `native_rope.cu`)

- What changed in range: the HFMA2 `block_scores_sm60` scorer and the sm60 exponent clamp (denormal
  rows), the P100 warp-dispatch fix (`1818aedea4`), `SAGUARO_IDX_FP16` fp16 key templating,
  `SAGUARO_ROPE_TABLE_LAZY` null-table rejection.
- P40 exposure: the sm60 scorer dispatch is gated `cc[dev] == 60` exactly (`qsa_select.cu:977`,
  `:2315`, `:2472`) - the P40 is 6.1 and never takes it; the P100 warp fix is cc 6.0; IDX_FP16 is
  opt-in and HIP-only (CUDA builds keep the f32 instantiation, the setter rejects it); ROPE_TABLE_LAZY
  is opt-in; `SAGUARO_BF16_TC` has no in-range diff. The default dispatch on a 6.1 card is unchanged.
- Verdict: **excluded**.

### 2.5 Sampling (`sampler.cu`/`sampler.hpp`, `SAGUARO_ARGMAX_ROWS_SM61`)

- **No in-range diff** to either file; the ARGMAX_ROWS_SM61 changes in range are docs-only. The
  switch is off by default and bitwise-identical by design when on.
- Verdict: **excluded**.

### 2.6 MTP verify (`verify.cpp`, `verify_kernels.cu/.hpp`, `mtp.cpp`, `mtp_head2.*`)

- What changed in range: the burst-b1/b2 restructure of the verify window (`xq_`/`sh_xq_`/`xil_` to
  T-column-contiguous storage, `mmvq_columns`/`fused_gr_read_rows` chunk helpers at `verify.cpp:1312`
  - for T <= 8 rows, one `native_mmvq` call, bitwise identical; the wide window (cap 64) is behind
  `SAGUARO_BURST_WIDE`, default 0); the loop adapter (`--loop-adapter`, opt-in); `SAGUARO_PCIE_BALANCE`
  (opt-in); `SAGUARO_MTP_HEAD2` (opt-in, documented "changes model tokens where two are close");
  resident-plan entries 128 -> 512 (integer arithmetic unchanged, `kResidentPlanEntries`); the
  nonfinite-buffer resize in `verify_kernels.cu` (burst-only storage). `coupled_draft.hpp`,
  `dflash2.cu`, `dmtp.cu`: **no in-range diff**. The P40 production config runs `--spec 3` -> verify
  windows of <= 4 rows, far under the T <= 8 bitwise-identical bound.
- Verdict: **excluded** with every burst/spec switch at its default (the review's byte-identical
  claim holds, and this morning's match already covered the default path).

### 2.7 PLE (reader `ngram/ple_reader.cpp`, `ngram.cpp`, forward path `core/layer.cpp`, `verify.cpp`)

The one area with a mode-dependent, per-token path. Full analysis in §3.

### 2.8 Expert cache CPU/GPU split + RAM tier (`expert_source.cpp/.hpp`, `cpu/expert.cpp`, `native_expert.cpp`, `pool.hpp`)

- What changed in range: `PcieModel` moved to `pcie_model.hpp` (logic identical); SSD expert page
  cache (`--ssd-expert-cache-mib`, `--ssd-expert-cache-headroom-mib`, `--drop-expert-pages` - new
  flags, default off); the mmap page-bound port (`5e2d8c8f2a`, file tier page tracking/release);
  multi-row counters (stats only); `pool.hpp` `kMaxSplitMulti` 96 -> 512 with on-demand growth
  (allocation only); `cpu/expert.cpp` burst chunking into groups of 8 (bitwise identical for n <= 8;
  MAXT 8 -> 64 is storage only). `clamp_resident_budget`/`expert_tier_want`: **no in-range diff**.
  `SAGUARO_RAM_PRESSURE` ladder (incl. stage 4 returning lent slots at runtime): present in BOTH
  versions, default on, no in-range diff.
- Verdict: no in-range code change on the token path; the tier's interaction with the run state is
  §4 (ranked #2).

### 2.9 serve/ (Python) and the rest

- `serve/qfn_engine.py` + `serve/models.py`: `re.ASCII` digit-parse fix (correctness - parses
  thousands-separated or locale-digit config values the old way would misread); `serve/server.py`:
  cancelled requests now `pause(keep=True)` instead of STOP (the conversation is parked and reusable
  on the next turn; `SAGUARO_CANCEL_STOP=1` reverts); conversation cache gained `loop_key` (default
  0, neutral). Only relevant if the driver cancels mid-generation between the fixed prompts - not the
  shape of a fixed greedy run.
- Build: `strata_kernels` now links the gpu-blas target (link order only); new CMake option
  `SAGUARO_GR_EXPF_GATES` (default OFF - ON would change gate numerics); test targets added.
- New but unwired: `basinkv` (not referenced by the engine at `0f8aac4cf1`).
- All other Basalt ports in range (draft costing, mmap page-bound, SSD page cache, draft-head2, MTP
  vram reserve) are opt-in or placement-only, reviewed neutral.

## 3. PLE: can `--ple-io` direct vs ram change tokens?

**Yes - it can, and it is the only in-range code on a per-token path that is mode-dependent. Ranked
#1.** The reasoning, in four steps:

1. **PLE rows are forward-pass inputs, not drafting trivia.** Per token the driver calls
   `ple_stage_token` (`core/layer.cpp:4257`) -> `ple_issue_token`/`ple_finish_token`
   (`:4238`/`:4246`): `table->collect` assembles the token's 16 PLE rows (NG_N_EMBD floats) into
   `emb_host`, which is uploaded to `emb_dev`; the verify window's layer-1 PLE block
   (`verify.cpp`, `l == 1 && pass == 0 && ple_on`) consumes them as key/value input to layer 1.
   Wrong row bytes -> perturbed layer-1 input -> shifted logits -> greedy argmax flips wherever the
   top two are close. That is exactly the observed shape: g1 matches, g2/g3 differ. (Prefill has its
   own PLE blocks; same rows, same exposure.)
2. **The mode selects different read code.** `PleTable::open` (`kernels/ngram.cpp:345`, `:361`):
   `PleIo::Direct` -> `PleReader` (DirectFile with O_DIRECT, page-slice planner, straddle coalescing,
   row cache); `PleIo::Mmap` (both `mmap` and `ram` = mmap + mlock) -> rows are read from the mapped
   table, the reader is never used (`prefetch_rows`/`collect` are Direct-gated, `ngram.cpp:432`).
3. **The reader's direct path changed in range.** `e1fbec2133` (the Basalt `ce7c648a` port) rewrote
   it: straddling rows planned as one slice per page touched with the second page coalesced, row
   cache single-lookup insert, straddling rows "cached on collect" in assembled form, `open()`
   size validation, I/O-worker wait/unwind on early termination. The assembly logic is host-side and
   was tested off-card with fault injection - but **hardware-dependent behaviour (real O_DIRECT short
   reads, drive/page geometry, worker timing) has not been exercised on a card since the port**.
4. **This morning's match never ran that code.** This morning's run was RAM mode (PLE row cache
   10.73 GiB = the locked table itself; the reader idle). Today's rc1 run was `--ple-io direct`
   (row cache 0.07 GiB). The ported direct path is therefore the only in-range code that is
   (a) changed, (b) on the per-token forward input path, (c) mode-dependent, and (d) not
   card-validated by the morning's match.

Honest counterweights: the docs claim mode-invariance ("it's about where rows are read from, not what
they are"); read *failures* abort the run loudly (`collect` returns false -> the engine fails, so
systematic corruption cannot pass silently - the risk is wrong-but-successful assembly, which logs
nothing); and a pure logic bug in the port would have failed the off-card tests. The residual risk is
precisely the hardware/timing-dependent residue. The decode drop 67 -> 63 tok/s corroborates that the
mode genuinely changed I/O behaviour on the per-token critical path, not just a label.

**Switch to turn it off: `--ple-io ram` (or `mmap`). Bisect commit: `e1fbec2133`** (revert the
`ple_reader.cpp` changes, or A/B the pre-port reader's direct path against the ported one).

## 4. RAM expert tier: can it change tokens?

**Not by placement - but it gates the one default-on, answer-changing path that exists in BOTH
versions. Ranked #2.**

- Expert selection is residency-invariant by design: the tier moves bytes (VRAM -> RAM -> SSD/file),
  it never chooses which expert computes a token. In-range tier code changes are stats/flags/allocation
  only (§2.8).
- But `SAGUARO_ROUTE_TAIL_SKIP` (`expert_source.cpp:5496-5508`, dispatch use at `:5604`) skips a
  missed expert that every token of a verify window routes at rank <= R - "neither copied nor
  computed" - and the code says so: "answers differ slightly from 0.1.41, KL ~0.003-0.006; =0 restores
  0.1.41's bytes" (`generate.cpp:13761-13764`). A KL of 0.003-0.006 is exactly the size of
  perturbation that flips close greedy argmaxes on some prompts and not others.
- Its firing is state-dependent and identical in both versions: the engine default is 0 (off);
  serve start-up sets 7 on CUDA builds only when the env is unset, experts are NOT all resident, the
  GPU-cache fraction is below 90% (`SAGUARO_TAIL_SKIP_MAX_CACHED`), batch == 0, no peer, and the pack
  is not NVFP4 (`generate.cpp:13767-13807`). So whether it is ON - and how many experts it actually
  skips at runtime - depends on the residency state at start, and the tier's auto size is computed
  from the RAM available at start (available minus headroom). Today's 19.8 GiB free vs this morning's
  24.7 GiB is precisely the kind of difference that changes tier size, miss counts, and possibly the
  default-ON gate itself. The RAM-pressure ladder (default on, both versions) adds runtime variance
  on top (stage 4 returns lent slots).
- One in-range change touches this state's *bookkeeping*: `4657095438` (ple-locked-double-count) -
  the host-RAM plan now counts a locked PLE table's bytes only when the table is NOT locked, which
  shifts the `--ple-io auto` decision arithmetic toward `ram` at a given free-RAM reading. It is a
  fix (rc2's double count could print false over-commit lines), it is in range, and it has no switch.
  Combined with the auto rule counting the tier's auto size, the 24.7 -> 19.8 GiB drop alone could
  flip auto's direct-vs-ram choice between the two days (the CHANGELOG's own gate note: on the
  31 GB P40 host, "a smaller tier keeps ram"; the 20 GiB-available test picks direct at arena size).

**Switch to turn it off: `SAGUARO_ROUTE_TAIL_SKIP=0` in BOTH arms.** Note: if the `drv_qfn_p40 ab`
harness invokes the engine directly rather than through `saguaro serve` start-up, the switch is
already 0 in both runs and this candidate is void (open question Q4) - the run logs settle it for
free.

## 5. Ranking, and the one-card run that confirms it

Ranked candidates for Paul's g2/g3 diff:

1. **PLE `--ple-io direct` (today) vs ram (this morning), exercising the ported direct-mode reader
   assembly (`e1fbec2133`).** Switch: `--ple-io ram`/`mmap`. Bisect: `e1fbec2133`.
2. **Expert-residency state x `SAGUARO_ROUTE_TAIL_SKIP`** (both versions; default-ON on serve
   start-up when experts are non-resident and < 90% GPU-cached; changes answers by design). Switch:
   `SAGUARO_ROUTE_TAIL_SKIP=0` in both arms. Not a code diff - a state amplifier.
3. **(low)** `SAGUARO_GEMM_AUTOTUNE` table-home move (`e6d7bdaa0c`) - only if the manager enabled
   autotune, and the P40's two autotune choices agree bit-for-bit by design; `serve/server.py`
   cancel -> pause(keep) - only if the driver cancels between prompts.

Run order for the manager (each step is one card run on `drv_qfn_p40 ab`, the 3 fixed greedy
prompts, comparing token hashes):

- **Step 0 - free, no card:** diff the two days' run logs for the start-up lines:
  `SAGUARO_ROUTE_TAIL_SKIP=... is ON (default)` vs `off by default`, the `--ple-io` decision line,
  the expert tier size / miss counters, and any PLE read warnings. If the TAIL_SKIP state or the PLE
  mode differs between the two days' logs, the mismatch is explained with no bisect at all.
- **Step 1 - the decisive run:** re-run **1.3.5 today**, with rc1's exact flags and today's RAM
  state (`--ple-io direct`, whatever the tier does at 19.8 GiB).
  - 1.3.5-today == rc1-today -> the mismatch was the cross-day state confound; there is no code
    difference to find (§2 already shows every in-range change is default-neutral on the P40). Then
    optionally A/B `--ple-io` within rc1 to see whether the mode itself moves tokens (it should not).
  - 1.3.5-today != rc1-today -> a real code difference exists despite the equivalence argument; go
    to step 2.
- **Step 2:** run **rc1 with `--ple-io ram`** today (if mlock fits at 19.8 GiB; else `mmap`).
  rc1-ram == 1.3.5 while rc1-direct != -> the reader's direct path is guilty; bisect `e1fbec2133`
  (revert `ple_reader.cpp` to the pre-port reader and re-run direct).
- **Step 3:** both arms with `SAGUARO_ROUTE_TAIL_SKIP=0`. Mismatch disappears -> candidate #2
  (residency x tail-skip), a state issue, not code.

## 6. Files changed

None. Source analysis only; this report is the sole artifact (committed with `git add -f` - the
shared exclude names `REPORT-*.md`, the house way). No scratch files were needed; every finding
above carries its commit hash and file:line.

## 7. Tests run

None. The plan names no test modules to run and forbids GPU use; everything above is git/source
evidence at `0f8aac4cf1` and `v1.3.5` (ranges, ancestry, diffs, and the code paths each version
executes). No build, no engine, no CUDA/HIP binary was touched.

## 8. Open questions (for the manager)

1. Was today's 1.3.5 reference hash produced this morning (RAM state), or was 1.3.5 re-run today?
   This decides whether step 1 is a re-run or a first.
2. Was today's `--ple-io direct` passed explicitly, or did `--ple-io auto` decide it? The auto
   decision counts free RAM and the tier's auto size, and `4657095438` (in range) changed that
   arithmetic - the 24.7 -> 19.8 GiB drop could flip auto's choice by itself.
3. Do the two days' start-up logs show different `SAGUARO_ROUTE_TAIL_SKIP` states, tier sizes, or
   miss counters? (Step 0 - free.)
4. Does the `drv_qfn_p40 ab` harness go through `saguaro serve` start-up (where the CUDA
   tail-skip default can set 7) or invoke the engine directly (default 0)? If the latter, candidate
   #2 is void.
5. Any PLE read failures or warnings in today's rc1 log? Failures abort loudly, so their absence is
   expected even if the reader is guilty - wrong-but-assembled rows log nothing.
6. Were `SAGUARO_GEMM_AUTOTUNE`, `SAGUARO_MMQ_DP4A`, `SAGUARO_BURST_WIDE`, or any other opt-in set
   in either run's environment?
7. Was this morning's 1.3.5 baseline the same binary and config as today's reference?

## 9. GPU tests left to the manager

- The runs in §5 (steps 1-3) - the only card work this plan requires.
- If `e1fbec2133` is confirmed: an on-card direct-mode A/B of the reader - run rc1
  `--ple-io direct` twice, once with a cold row cache and once warm, and compare token hashes; a
  cache-hit/miss divergence pinpoints the cached-on-collect / single-lookup-insert path.
- Optional, not required by this plan: `tools/card_tests/p40_sweep.sh`'s identity gate to re-verify
  the nv_defaults sm_61 table (unchanged in range); `q8il_rows_test` / `mmvq_il_parity` Q8_0 cases
  only if `SAGUARO_SM61_Q8IL=1` is ever re-enabled (not recommended - the p40-nonfinite-136 blocker
  stands: on by default it made the P40's logits non-finite at every position).