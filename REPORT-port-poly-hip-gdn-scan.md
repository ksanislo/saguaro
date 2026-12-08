# REPORT-port-poly-hip-gdn-scan

**VERDICT - NO CODE CHANGED: the port's substance is ALREADY-HAVE.** Item 5 of REPORT-up-poly-1207
(PolyStrata PR 558, `feat/hip-gdn-scan-pairs`, "HIP GDN prompt scan, two columns a wave") is not marked
evaluate/conditional, so its applicability was answered first - and the answer is that the report's own
premise does not hold in either direction: our HIP prompt GDN path does **not** have upstream's
per-token-scan shape (there is no landing site for their kernel), and the optimization the PR delivers
(two columns a wave, bitwise the same, on by default on HIP) **is already in this tree in its own
kernel shape, on by default on both AMD classes, with the repo's own bitwise test**. The diff the
report's risk note asked for ("after diff; if our scan shape differs it becomes a rewrite") was carried
out in full; the rewrite it would have become was already written - two months **before** the PR's
commit - and measured. What follows is the audit, the evidence, the card script that confirms it on
hardware, and the manager's GPU list.

## 1. The item

From REPORT-up-poly-1207 (recovered from this repo's git history - the plan's off-worktree citations
were not opened; see §8): top-10 item 5, PR 558.

- **What it gives:** the GDN prompt scan doing 2 columns/wave, 8/block. **Exact** (bitwise the same).
  Engine: QFN, HIP.
- **Evidence (upstream's):** scan **770.7 -> 389.9 ms** (2x), +1.8% prompt on an RX 5700 XT, same MD5.
- **Why the report ranked it:** "AMD = CUDA first-class; if our HIP prompt GDN path has the same
  per-token scan shape this is a cheap win. We have `gdn.cu` / `native_gdn.cu` / `fused_gdn.cu` to diff
  against their `gdn_state_reg_kernel`."
- **Risk/effort:** "S-M, 4-12 h (after diff; if our scan shape differs it becomes a rewrite); low."
- **The PR itself** (fetched with `gh`, the one network operation, disclosed in §8): state CLOSED,
  **unmerged**; one commit `5602b928c` (drakarah + Claude, 2026-12-07) on base `c297bf19c`; two files -
  `engine/src/poly/kernels.cu` (+93/-2: `gdn_state_multi_kernel<PER, NC>` + the `gdn_step_impl()`
  launch branch) and `docs/models/qwen4.md` (+8: a section). The change: on HIP, for 128-value heads
  (`PER == 4`), the prompt state scan launches as two columns a wave, 8 waves a block
  (`gdn_state_multi_kernel<4, 2>`, `n_head * (dim / 16)` blocks of 256) instead of one column a wave,
  32 a block (`gdn_state_reg_kernel`, 1024 threads); `STRATA_GDN_PAIR=0` keeps the one-column kernel.
  The two columns' chains interleave and hide each other's latency and share the token's q/k reads;
  "Each column's products and sums are the same, in the same order, so the result is the same bits."
  Their validation: HIP gfx1010 build + RX 5700 XT end-to-end (same MD5 in four runs); "Not run: other
  AMD cards (gfx1100 / gfx1201 compiles included), other GDN models, Linux HIP, snapshots, the whole
  test suite." Limits: "HIP only. Heads of 128 values only."

## 2. The diff - our prompt path vs theirs

**Our prompt GDN path is not their kernel.** The prompt recurrence is
`engines/qfn/src/prefill/prefill.cpp:4322` (`gdn_recurrence`, per GDN layer per run segment) ->
`engines/qfn/src/prefill/kernels.cu:2803` -> `gdn_recurrence_variant()` (:2657). On HIP
(`#if defined(__HIPCC__)`, the quad family at kernels.cu:1238-1979) the default path is the **Aurora
S23 quad family**:

| kernel | switch | shape |
| --- | --- | --- |
| `gdn_rec_quad_kernel` (:1254) | `SAGUARO_GDN_HEAD=1` | four lanes a column (a wave: 4 row groups x 8 lanes = 8 columns), 32 columns a block, 128 threads; the q/k/v/gate/beta rows staged in LDS 4 tokens at a time, prefetch into registers |
| `gdn_rec_quad_pp_kernel` (:1362) | `SAGUARO_GDN_PP=1` | the same arithmetic in the same order, two register-pressure changes (asm store offsets, alternating register sets) |
| `gdn_rec_quad2c_kernel` (:1494) | `SAGUARO_GDN_PP=2` | **two columns a lane** - "a wave: 4 row groups x 8 lanes x 2 columns = 16 columns; a block of 4 waves 64 columns, 96 blocks" |

`gdn_rec_quad2c_kernel` is PR 558's move, in this tree's shape, verbatim in spirit: its own comment
(kernels.cu:1482-1487) - "A lane's two columns share the k / q rows it reads from shared memory (half
the LDS reads and shuffles per column, the kernel's limit) and give each wave two independent
dependency chains ... Per column the same arithmetic in the same order (the same bits as
gdn_rec_quad_kernel)". Added by **a4c30dc5c** (2026-10-04, "prefill: STRATA_GDN_PP=2 - the GDN
recurrence with two columns per lane, bitwise"), measured in that commit: "One 16K chunk-layer
25.4 -> 16.9 ms (gdn_probe14.hip, bitwise vs the old kernel); 64K prompt 1232.4 -> 1267.6 tok/s
(-1.47 s, interleaved, 2 runs), ids identical at 8K and 64K." The PR's commit is dated 2026-12-07 -
the rewrite the risk note anticipated landed here two months earlier.

**On by default where it matters** (`engines/qfn/src/core/arch_defaults.cpp`):

- gfx1151 (Strix Halo): `SAGUARO_GDN_HEAD=1` + `SAGUARO_GDN_PP=2` in the exact-switches table
  (9708b549a, 2026-10-05; the table's own comment: "two columns per lane: 64K prompt +2.9% (stream A,
  round 2)").
- gfx12 - gfx1200/gfx1201, **the RX 9070 XT's family**: the same prompt half
  (`SAGUARO_GDN_HEAD=1`, `SAGUARO_GDN_PP=2`, `SAGUARO_GDN_CONVL2`, `SAGUARO_GDN_NOY`,
  `SAGUARO_CVEC_FUSE`; arch_defaults.cpp:23-29), added by dd106e7de + 7609cc18a (2026-10-09). The
  comment: "Reported exact (identical answers) on an R9700 in #1478 and re-checked bitwise here
  (notes-142-amd.md)"; 7609cc18a: "measured +0.8/+1.6/+1.8% at 4K/16K/32K on an R9700 (IQ3_S)".
  `SAGUARO_GFX12_DEFAULTS=0` opts out; a user's setting always wins.

**The repo's exact bit-identity test already covers it:** `engines/qfn/tests/hip/gdn_rec_head.cpp`
(extended by e58d7fc84, 2026-10-04) runs `gdn_recurrence_variant` over variants {0, 3, 1, 4, 5} -
5 being `gdn_rec_quad2c_kernel` - and requires y16 (what the out projection reads) and the final state
**bitwise** equal to variant 0, over T in {1, 7, 8, 9, 17, 100, 2048, 2051} from a nonzero state, with
synthetic inputs in the model's ranges. Registered as `hip_gdn_rec_head` (engines/qfn/CMakeLists.txt:1045-1048;
also `gfx906_gdn_rec_head` at :1297-1301 for a gfx906 build). `tests/hip/gdn_chunked.cpp` runs the
chunked test with `SAGUARO_GDN_HEAD=1 SAGUARO_GDN_PP=2` beside it.

**Why their kernel has no landing site here** (the port-EXACTLY test):

- No `gdn_state_reg_kernel` / `gdn_state_reg_body` / `gdn_state_multi_kernel` anywhere in the tree
  (grep empty) - their one-column kernel, the thing the PR modifies, does not exist here.
- No fused-qkv interface: their scan reads one row-major `qkv` buffer plus `decay`/`share` per
  (row, head) and writes per-row snapshots (`snap_of`); our prompt scan takes separate `h` / `gate` /
  `beta` / `z` / `gamma` arrays and runs the output norm as its own kernel (`gdn_out_norm_kernel` /
  `gdn_out_norm_loop_kernel`). Porting their kernel verbatim would be dead code - nothing calls it.
- A different state layout: theirs `(head, row, col)` (`mine = (h * dim + j) * dim`), ours
  `(row, head, col)` with col fastest (`state[(i * HV + head) * S + col]`, kernels.cu:1266).
- The report's own pointers (`gdn.cu` / `native_gdn.cu` / `fused_gdn.cu`) are the **decode** /
  single-token kernels (layer.cpp:393-407), which PR 558 explicitly does not touch ("Not changed:
  ... decode (Qwen4's fused path for fewer than 16 rows)"). The prompt scan they diff against is the
  quad family above, not those files.
- Their docs half (`docs/models/qwen4.md` section) has no counterpart to add: this tree documents the
  same switches in its own docs layout - docs/SETTINGS.md's "AMD arch defaults" paragraph names
  `SAGUARO_GDN_PP=2` among the gfx1151/gfx12 prompt switches, and arch_defaults.cpp carries the
  per-switch measurements.

**The escape hatch exists too:** `SAGUARO_GDN_PP=0` (one-column quad) or `SAGUARO_GFX12_DEFAULTS=0` /
`SAGUARO_GFX1151_DEFAULTS=0` (the whole table) - upstream's `STRATA_GDN_PAIR=0` equivalent.

**Plan's switch rule:** it does not bite - no code changed, and the existing state already complies
(bit-identical, proven by the repo's exact test `hip_gdn_rec_head`, on by default on the AMD classes).
No CHANGELOG/NOTICE line is owed: nothing moved, and PolyStrata's MIT credit (the report's §1: dev's
NOTICE.md does not yet credit PolyStrata; the credit lives on the unmerged X13 branch) only attaches
to ported code, of which there is none.

## 3. What changed

- **No engine code.** `git diff` over the task's commits touches only `scratch/port-poly-hip-gdn-scan/run.sh`
  (the card script, commit ce37fc365) and this REPORT.
- `scratch/port-poly-hip-gdn-scan/run.sh` (committed, -f past the gitignored scratch/, the house way) -
  four modes, per the plan's 12-07 rule:
  - `test [BUILD]` - the repo's own bitwise gate on the card: `ctest -R ^hip_gdn_rec_head$` (the
    listing pre-checked first - ctest exits 0 when it finds no tests). EXACTNESS: variants 3/1/4/5 vs
    0, y16 + state bitwise. SPEED: the test's variant 0 vs 1 timing lines (us per token, T >= 2048).
  - `build` - fresh cmake configure of engines/qfn (`-DSAGUARO_BUILD_TESTS=ON -DSAGUARO_ENABLE_HIP=ON
    -DCMAKE_HIP_ARCHITECTURES=gfx1201`) + `hip_gdn_rec_head` into a NEW dir under `nice -n 19` (the
    compile gate; no GPU used, no model loaded).
  - `ab BIN CONFIG` - engine-level exactness + speed: REPEATS (default 2) with the arms ALTERNATING
    (on: `SAGUARO_GDN_HEAD=1 SAGUARO_GDN_PP=2` = the default shape; off: `HEAD=1 PP=0` = the
    one-column kernel), one engine start each on the card's config (its args kept; the script drops
    `--ids/--tokens/--tokens-file/--session-dir/--prompt-cache*/--serve/--greedy` and supplies
    `--serve --gpus --prompt-cache 0` + a fresh per-run `--session-dir` under OUT, so every run reads
    the whole prompt from token 0; the config's "env" is NOT applied - pass what a run needs via ENVS),
    one greedy `GEN` (temperature=0) of PROMPT_TOK at MAXNEW. The tokens must be identical across
    every run of both arms (exit 2 on any difference, first differing token named - the PR's own
    "same MD5 in all four runs" gate, at engine level); each run prints prompt tok/s (DONE's
    prompt_tokens over prompt_ms), the last PP line's fresh-read rate and decode tok/s. A **defaults
    probe** runs first: one engine start with NO arm env, the startup line read, the child stopped (the
    line prints at arg-parse time, generate.cpp:3599, before any device query or model load) - it must
    carry `GDN_HEAD` + `GDN_PP` on gfx1151/gfx12: the audit's "on by default" claim, confirmed on the
    card. Warnings for `SAGUARO_GDN_CHUNKED` / `SAGUARO_GDN_REC_HEADS` in the config env or ENVS (the
    arms would not measure quad2c); a NOTE under a 1024-token prompt.
  - `dry` - prints every command, runs nothing.
- Uncommitted working files under `scratch/port-poly-hip-gdn-scan/` (the house way - HEAD tracks only
  run.sh): the recovered source report (`REPORT-up-poly-1207.md`, from git history e197463d2), the PR
  diff (`pr558.diff`, via `gh`), the three reference card scripts read from the sibling task branches,
  the fake engine + synthetic config used for the off-card exercises, and the build/exercise outputs.

## 4. Tests run here, and their results (all CPU-only, one at a time, nice -n 19)

The plan names no test module; the module run is the one that verifies the audit's core claim (the
default table that arms the feature on gfx1201), plus the card script's off-card exercises:

1. **arch_defaults_test** (the repo's CPU test for the per-arch default table -
   `engines/qfn/src/core/arch_defaults_test.cpp`, "no GPU needed"): built standalone into a NEW dir
   (`g++ -std=c++20 -O2 -Wall -Wextra -Iengines/qfn/include`, **zero warnings**, rc 0) and run:
   **OK, rc 0**. It pins the tables the audit cites: gfx1151 >= 10 switches, no bit-changing ones;
   gfx12 (gfx1200/gfx1201/suffixed) exactly 5 prompt switches, no decode switch, no HCD_EXACT, no
   bit-changing ones; `SAGUARO_GFX12_DEFAULTS=0` -> empty; a user's setting wins. (The gfx12 table's
   membership itself - `SAGUARO_GDN_HEAD=1`, `SAGUARO_GDN_PP=2` - is read at arch_defaults.cpp:23-29;
   the test pins its size and its exclusions.) The run's own stdout shows the gfx1151 startup line
   with `_GDN_HEAD _GDN_PP` among the armed switches.
2. **The card script, off-card** (no GPU, no engine run of the real kind):
   - `bash -n` clean; no-args prints the usage (exit 1).
   - `dry build` / `dry test` / `dry ab`: print the expected cmake/ctest lines and the engine command
     lines (probe + on + off arms) with a synthetic config, and write nothing. The config filter
     verified: `--serve/--tokens/--session-dir/--prompt-cache*/--greedy` dropped,
     `--model/--batch/--slots/--mtp` kept, `--gpus 0 --prompt-cache 0` added.
   - Error paths: unknown mode (exit 1), `ab` without PROMPT_TOK (exit 1), `MAXNEW=0` and `REPEATS=x`
     (exit 1), `test` with a missing BUILD_DIR (exit 1, names build mode), `ab` with a missing BIN
     (exit 1 via the driver's clean error - no hang).
   - **ab PASS path**, end to end against a fake engine speaking the READY/RESUME/PP/T/DONE/QUIT line
     protocol: exit 0; EXACTNESS (tokens identical across both arms) + the SPEED lines printed
     (prompt 1000.0 vs 500.0 tok/s -> "+100.00%" - the verdict's arithmetic checked); per-run
     resume/token/prompt/PP/decode lines.
   - **ab FAIL path**: a control file makes one arm's tokens differ -> **exit 2**, "first difference
     vs arm on rep 1 at token 0: 100 != 101" named.
   - **defaults probe**: against the fake's needle line, the probe reports the engine's line and
     `SAGUARO_GDN_HEAD YES` / `SAGUARO_GDN_PP YES`; the probe's own env carries no arm switches (the
     fake's env log shows head/pp null for the probe).
   - **Arm envs reach the engine**: the fake's env log shows `head=1 pp=2` / `head=1 pp=0` per arm.
   - **REPEATS=2**: arms alternate on/off/on/off; exactly one `--session-dir` per run, fresh under OUT
     (no flag duplicated across reps); exit 0.
   - The `SAGUARO_GDN_CHUNKED` / `SAGUARO_GDN_REC_HEADS` warnings fire from both the config env and
     ENVS.
3. **Not run here** (the run constraints): no GPU anything - no test binary, no engine, no
   nvidia-smi; no CUDA/HIP build (no nvcc/hipcc on this box); the repo's `hip_gdn_rec_head` needs a
   card (it is the manager's, listed below).

## 5. The manager's GPU list, per host class (the plan's 12-07 rule)

The change touches no code; the item touches the HIP prompt GDN path. Per class:

- **T4 sm_75 (CUDA): NOT APPLICABLE.** The quad family (quad / quad_pp / quad2c) is
  `#if defined(__HIPCC__)` (kernels.cu:1238-1979); a CUDA build never compiles it, and
  `SAGUARO_GDN_HEAD`/`PP` do nothing there (variant 1 falls through to `gdn_rec_cols_pipe_kernel`).
  Nothing to grade, no row owed.
- **RX 9070 XT gfx1201 (HIP): APPLIES** - the only AMD class, and the feature is on by default there.
  The card script's whole set: `build` (the compile gate - nothing new to compile, it re-confirms the
  test target builds for gfx1201), `test` (the repo's bitwise gate - variant 5 = the two-column
  kernel vs variant 0, y16 + state bitwise; EXACTNESS), `ab` (the defaults probe - the audit's
  "on by default" claim on this card; then PP=2 vs PP=0: EXACTNESS = identical greedy tokens, exit 2
  on any difference; SPEED = prompt tok/s on vs off). This covers the survey's own P5 list
  ("bitwise-same MD5 vs current scan on gfx1201 + scan timing", REPORT-up-poly-1207 §5): the ab's
  token-identity gate is the MD5-equivalent at engine level, the test is the kernel-level bitwise
  gate, and the timing lines are the scan timing. Grade POS/NEU/NEG against: upstream scan 2x /
  prompt +1.8% (RX 5700 XT); this tree's measured 16K chunk-layer 25.4 -> 16.9 ms, 64K prompt +2.9%
  (gfx1151), +0.8/+1.6/+1.8% at 4K/16K/32K (R9700, gfx12). A long PROMPT_TOK (4K+) is where the scan
  shows; the script notes under 1024.
- **P40 sm_61 (CUDA): NOT APPLICABLE** - same reason as T4 (a CUDA build never compiles the quad
  family). No row owed.
- **Mac Metal: NOT APPLICABLE** - PR 558 is HIP-only ("Limits: HIP only"); the Metal prompt GDN
  (`engines/qfn/metal/kernels/gdn_prompt.metal`) is separate source and this item does not touch it.

## 6. Open questions

1. **PR 558 is CLOSED unmerged upstream** (commit `5602b928c`, base `c297bf19c`). Nothing here depends
   on it merging; if it reopens or rebases with content changes (e.g. their timing-variant switches
   `STRATA_GDN_TIME/_ABL/_COLS`, which the PR body says are NOT in the PR), re-diff - but this tree's
   quad2c already carries the move, so a re-diff would only ever confirm.
2. **Other AMD arches stay on the old kernels by default.** The quad family's defaults are per-measured-
   arch tables (gfx1151, gfx12); an AMD card outside them (e.g. a gfx1010/gfx1030/gfx1100 box, none in
   the fleet) runs `gdn_rec_cols_pipe_kernel` unless `SAGUARO_GDN_HEAD=1 SAGUARO_GDN_PP=2` is set.
   Extending the default to other arches would be a new per-arch measurement decision, beyond this
   port's letter - noted, not done.
3. **The probe kills its child at startup.** The defaults probe starts the engine, reads the
   arg-parse-time line and SIGTERMs the child (before any model load). On a card box mid-window this
   is the script's own child and nothing else; if the manager would rather not have any engine start
   before READY, `PROBE_TIMEOUT=1` skips nothing but shortens the wait - the probe is informative, the
   arms are the grade.
4. **The survey's P4 item (PR 519, HIP chunked GDN MMA prefill) is a different task** and untouched
   here; the two HIP GDN items interact only in that both target the same prompt scan - P4's chunked
   path (`SAGUARO_GDN_CHUNKED=1`, gfx11 matrix cores, other bits) would supersede the quad kernels
   where it lands, and the script warns when it is set (the arms would not measure quad2c).
5. **CHANGELOG:** no line owed from this task (no code moved); the gfx12 prompt-defaults armament
   (dd106e7de/7609cc18a, 2026-10-09) predates 1.3.6's window and carried its own record.

## 7. Bottom line

Port-poly-hip-gdn-scan is a **NO CODE CHANGED** outcome with the strongest form of ALREADY-HAVE: the
upstream PR's optimization (two columns a wave in the HIP GDN prompt scan, bitwise the same, on by
default) exists here as `gdn_rec_quad2c_kernel` (`SAGUARO_GDN_PP=2`, a4c30dc5c), is on by default on
both AMD classes the fleet has (gfx1151, gfx12/gfx1201 - the RX 9070 XT), is covered by the repo's own
bitwise test (`hip_gdn_rec_head`, variant 5), and was measured here (+2.9% 64K prompt on gfx1151;
+0.8/+1.6/+1.8% at 4K/16K/32K on an R9700) two months before the PR was written. Their kernel has no
landing site (no `gdn_state_reg_kernel`, no fused-qkv interface, a different state layout). The card
script confirms all of it on hardware - the bitwise gate, the defaults probe, and the PP=2 vs PP=0
engine A/B (token identity + prompt speed) - on the one class the item touches (RX 9070 XT gfx1201);
T4, P40 and Mac Metal are not applicable (the kernels are HIP-only).

## 8. Boundary disclosures

- The plan's off-worktree citations (`/data/llm/saguaro-q1-up-poly-1207/REPORT-up-poly-1207.md`,
  `/data/llm/ref/`) were **not opened** - the source report was recovered from this repo's git history
  (`git show e197463d2:REPORT-up-poly-1207.md`, the review-fix head) into
  `scratch/port-poly-hip-gdn-scan/`, per the plan's "copy the report into your worktree".
- The one network operation: `gh pr view 558` + `gh pr diff 558` against
  `github.com/simplexai-labs/PolyStrata` (public PR reads), into `scratch/port-poly-hip-gdn-scan/` -
  the same pattern the hy4-lend and batchmtp runs disclosed. The three reference card scripts were
  read from the sibling task branches already in this repo's object store (`git show`), not the network.
- No path outside the worktree was read, listed or written (the one metadata print is git's own
  `check-ignore` resolving the shared info/exclude that names `REPORT-*.md` and `.gitignore` naming
  `scratch/`); relative paths only; temp files and outputs under `scratch/port-poly-hip-gdn-scan/`.
- No GPU run of any kind: no CUDA/HIP test binary, no engine run (the fake engine is a python script
  speaking the line protocol, off-card), no nvidia-smi; no CUDA/HIP build (no nvcc/hipcc here - the
  arch_defaults_test is host C++ only). The card script's test/build/ab halves were never run here.
- `serve/qfn_engine.py` untouched and the generated-file rule moot (nothing under `serve/` or
  `engines/qfn/serve/` changed - the extractor is not owed); no CHANGELOG/NOTICE/VERSION edit (no code
  moved); the PLAN left uncommitted; this REPORT added with `-f` past the shared info/exclude that
  names it (the house way per the precedent commits; the run brief's "commit it" yields to the plan's
  "never commit REPORT/PLAN files" line per that precedence - the report is the only non-script file
  committed). Named-path commits, no attribution lines; no sub-agents; no git stash; no pkill/pgrep -f.